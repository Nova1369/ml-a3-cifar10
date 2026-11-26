# ML Assignment 3: MLPs, CNNs, autoencoders, SVMs and clustering on CIFAR-10
# Swayam Sahu (M26MAC010)
#
# python assignment3.py              -> runs everything: split, q1a, q1a_test, q1b, q2, q2_test,
#                                       q3a, q3b, q3c, q4a, q4b, q4c, figures, tables
# python assignment3.py q2 q2_test   -> only these steps
#
# settings are in configs/*.yaml, training runs that already have a json in results/ are skipped
import argparse
import copy
import json
import math
import os
import random
import shutil
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, confusion_matrix, normalized_mutual_info_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from torchvision.datasets import CIFAR10

# lbfgs (Q3c) and libsvm (Q4a) sometimes stop at max_iter, fit_status is saved anyway
warnings.filterwarnings('ignore', category=ConvergenceWarning)

CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
STEPS = ['split', 'q1a', 'q1a_test', 'q1b', 'q2', 'q2_test', 'q3a', 'q3b', 'q3c',
         'q4a', 'q4b', 'q4c', 'figures', 'tables']
Q1A_MODELS = ['dense', 'local', 'rand']
Q2_CONDITIONS = ['clean', 'perm', 'patch', 'block']
# order of the 45 one-vs-one columns of sklearn's SVC: (0,1), (0,2), ..., (8,9)
CLASS_PAIRS = [(i, j) for i in range(10) for j in range(i + 1, 10)]


# =============================================================================
# Small helpers
# =============================================================================
def load_config():
    # common.yaml + the yaml of every question
    with open('configs/common.yaml') as f:
        config = yaml.safe_load(f)
    for question in ['q1', 'q2', 'q3', 'q4']:
        with open(f'configs/{question}.yaml') as f:
            config.update(yaml.safe_load(f))
    config['seed'] = int(''.join(ch for ch in config['roll_number'] if ch.isdigit()))
    config['split_file'] = f"splits/split_{config['seed']}.json"
    torch.set_num_threads(config['threads'])
    return config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)


def load_json(path):
    with open(path) as f:
        return json.load(f)


class Logger:
    # log('text') prints it and appends it to the log file
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path

    def __call__(self, message):
        print(message, flush=True)
        with open(self.path, 'a') as f:
            f.write(message + '\n')


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    if hasattr(model, 'local'):
        # masked MLPs: weights outside the mask are always 0, don't count them
        total += int(model.local.mask.sum()) - model.local.weight.numel()
    return total


# =============================================================================
# Data
# =============================================================================
def load_cifar(root):
    # torchvision checks the md5 and keeps the official order, so the split indices work anywhere
    train_set = CIFAR10(root, train=True, download=False)
    test_set = CIFAR10(root, train=False, download=False)
    # NHWC -> NCHW, still uint8
    x_train = torch.from_numpy(train_set.data).permute(0, 3, 1, 2).contiguous()
    x_test = torch.from_numpy(test_set.data).permute(0, 3, 1, 2).contiguous()
    return x_train, torch.tensor(train_set.targets), x_test, torch.tensor(test_set.targets)


class CifarData:
    # 45k train / 5k val / 10k test as uint8, mean and std are from the train part only
    def __init__(self, config):
        x_train_all, y_train_all, x_test, y_test = load_cifar(config['data_root'])
        split = load_json(config['split_file'])
        train_idx, val_idx = np.array(split['train_idx']), np.array(split['val_idx'])
        self.images = {'train': x_train_all[train_idx], 'val': x_train_all[val_idx], 'test': x_test}
        self.labels = {'train': y_train_all[train_idx], 'val': y_train_all[val_idx], 'test': y_test}
        self.cifar_index = {'train': train_idx, 'val': val_idx, 'test': np.arange(len(y_test))}
        self.mean = torch.tensor(split['mean']).view(1, 3, 1, 1)
        self.std = torch.tensor(split['std']).view(1, 3, 1, 1)

    def normalise(self, images_01):
        return (images_01 - self.mean) / self.std

    def get(self, part, normalise=True):
        # float images (normalised, or in [0, 1]) and labels
        images = self.images[part].float() / 255.
        return (self.normalise(images) if normalise else images), self.labels[part]


def balanced_subset(labels, per_class, seed):
    # per_class random images of every class
    rng = np.random.RandomState(seed)
    chosen = [rng.choice(np.where(labels == c)[0], per_class, replace=False) for c in range(10)]
    return np.sort(np.concatenate(chosen))


# =============================================================================
# Pixel shuffles for Q2 (they only move pixels around, RGB of a pixel stays together)
# =============================================================================
def permute_pixels(images, permutation):
    # same permutation of the 1024 positions for every image
    return images.flatten(2)[:, :, permutation].view_as(images)


def split_into_blocks(images, block):
    # (B, C, H, W) -> (B, n_blocks, C, block, block), blocks in row order
    B, C, H, W = images.shape
    n = H // block
    return images.view(B, C, n, block, n, block).permute(0, 2, 4, 1, 3, 5).reshape(B, n * n, C, block, block)


def join_blocks(blocks, size):
    # back to (B, C, H, W)
    B, N, C, block, _ = blocks.shape
    n = size // block
    return blocks.view(B, n, n, C, block, block).permute(0, 3, 1, 4, 2, 5).reshape(B, C, size, size)


def shuffle_patches(images, generator, patch=8):
    # patch x patch tiles in a random order, different for every image
    tiles = split_into_blocks(images, patch)
    order = torch.rand(tiles.shape[:2], generator=generator).argsort(1)
    tiles = tiles[torch.arange(len(images))[:, None], order]
    return join_blocks(tiles, images.shape[-1])


def shuffle_inside_blocks(images, generator, block=4):
    # blocks stay in place, the pixels inside every block get shuffled
    blocks = split_into_blocks(images, block)
    B, N, C = blocks.shape[:3]
    pixels = blocks.reshape(B, N, C, block * block)
    order = torch.rand(B, N, block * block, generator=generator).argsort(2)
    # same order for the 3 colour channels
    pixels = pixels.gather(3, order[:, :, None, :].expand(-1, -1, C, -1))
    return join_blocks(pixels.view(B, N, C, block, block), images.shape[-1])


# =============================================================================
# Models
# =============================================================================
class MLP(nn.Module):
    def __init__(self, hidden=(512, 512), in_features=3072, n_classes=10):
        super().__init__()
        layers = []
        for width in hidden:
            layers += [nn.Linear(in_features, width), nn.BatchNorm1d(width), nn.ReLU()]
            in_features = width
        layers.append(nn.Linear(in_features, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


def local_mask(window=5, units_per_pixel=3, channels=3, size=32):
    # 0/1 mask (units*1024 x 3*1024): a unit at pixel p sees pixel q only if q is in the window around p
    rows, cols = torch.meshgrid(torch.arange(size), torch.arange(size), indexing='ij')
    position = torch.stack([rows.flatten(), cols.flatten()], 1)
    # near[p, q] = 1 if q is at most window//2 rows and columns away from p (cut at the border)
    near = ((position[:, None] - position[None]).abs().amax(-1) <= window // 2).float()
    n_pixels = size * size
    # rows = (unit, pixel), columns = (channel, pixel), same order as x.flatten(1)
    return near[None, :, None, :].expand(units_per_pixel, n_pixels, channels, n_pixels).reshape(
        units_per_pixel * n_pixels, channels * n_pixels)


class MaskedLinear(nn.Module):
    # linear layer with a fixed 0/1 mask on the weights
    def __init__(self, mask):
        super().__init__()
        self.register_buffer('mask', mask)
        bound = mask.sum(1, keepdim=True).rsqrt()  # same init as nn.Linear, but with the real fan-in
        self.weight = nn.Parameter((torch.rand_like(mask) * 2 - 1) * bound * mask)
        self.bias = nn.Parameter((torch.rand(mask.shape[0]) * 2 - 1) * bound[:, 0])

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)


class LocalMLP(nn.Module):
    # first layer locally connected (like a 5x5 conv but no weight sharing), then 3072 -> 512 -> 10.
    # shuffle_seed permutes the pixel positions of the mask once -> rand-sparse, same #weights
    def __init__(self, units_per_pixel=3, window=5, hidden=512, n_classes=10, shuffle_seed=None):
        super().__init__()
        mask = local_mask(window, units_per_pixel)
        if shuffle_seed is not None:
            generator = torch.Generator().manual_seed(shuffle_seed)
            permutation = torch.randperm(1024, generator=generator)
            mask = mask.view(-1, 3, 1024)[:, :, permutation].reshape(mask.shape)
        self.local = MaskedLinear(mask)
        width = mask.shape[0]
        self.rest = nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(),
                                  nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                                  nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.rest(self.local(x.flatten(1)))


class CNN(nn.Module):
    # 3 x (conv-BN-ReLU-maxpool) + 2 fc layers, fc_width=849 just to match the MLP's #params
    def __init__(self, channels=(32, 64, 128), fc_width=849, n_classes=10):
        super().__init__()
        layers, in_channels = [], 3
        for out_channels in channels:
            layers += [nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels),
                       nn.ReLU(), nn.MaxPool2d(2)]
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(in_channels * 16, fc_width), nn.BatchNorm1d(fc_width),
                                  nn.ReLU(), nn.Linear(fc_width, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def conv_bn_relu(in_channels, out_channels, stride=1, transpose=False):
    if transpose:
        conv = nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1)
    else:
        conv = nn.Conv2d(in_channels, out_channels, 3, stride, 1)
    return [conv, nn.BatchNorm2d(out_channels), nn.ReLU()]


class ConvAE(nn.Module):
    # images in [0, 1], no skip connections. code = code_channels x 4 x 4, the 3 AEs only differ in that
    def __init__(self, code_channels):
        super().__init__()
        self.encoder = nn.Sequential(
            *conv_bn_relu(3, 32, 2),              # 16x16
            *conv_bn_relu(32, 64, 2),             # 8x8
            *conv_bn_relu(64, 64),
            *conv_bn_relu(64, 128, 2),            # 4x4
            nn.Conv2d(128, code_channels, 1))     # the code, no activation
        self.decoder = nn.Sequential(
            nn.Conv2d(code_channels, 128, 1), nn.ReLU(),
            *conv_bn_relu(128, 64, transpose=True),   # 8x8
            *conv_bn_relu(64, 64),
            *conv_bn_relu(64, 32, transpose=True),    # 16x16
            *conv_bn_relu(32, 32),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())   # 32x32

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        return self.encoder(x).flatten(1)


# =============================================================================
# Training and evaluation
# =============================================================================
@torch.no_grad()
def predict(model, images, batch_size=1000):
    model.eval()
    return torch.cat([model(images[i:i + batch_size]) for i in range(0, len(images), batch_size)])


def evaluate(model, images, labels):
    logits = predict(model, images)
    accuracy = (logits.argmax(1) == labels).float().mean().item()
    return accuracy, F.cross_entropy(logits, labels).item()


def lr_at_step(step, total_steps, warmup_steps, base_lr):
    # linear warmup, then cosine down to 0
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))


def train_model(model, x_train, y_train, x_val, y_val, train_cfg, lr, seed, log, run_name,
                batch_transform=None, x_curve=None, y_curve=None):
    # recipe R for all classifiers of Q1(a) and Q2. batch_transform = patch/block shuffle in Q2,
    # x_curve/y_curve = fixed 5k train images for the train curve. keeps the best val epoch
    generator = torch.Generator().manual_seed(seed)  # batch order + the shuffles
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=train_cfg['weight_decay'])
    n_train, batch_size = len(x_train), train_cfg['batch_size']
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = train_cfg['epochs'] * steps_per_epoch
    warmup_steps = train_cfg['warmup_epochs'] * steps_per_epoch
    history, best, step = [], {'val_acc': -1}, 0
    for epoch in range(1, train_cfg['epochs'] + 1):
        start_time = time.time()
        model.train()
        order = torch.randperm(n_train, generator=generator)
        running_loss = 0.
        for i in range(0, n_train, batch_size):
            batch_idx = order[i:i + batch_size]
            x_batch, y_batch = x_train[batch_idx], y_train[batch_idx]
            if batch_transform is not None:
                x_batch = batch_transform(x_batch, generator)
            for group in optimizer.param_groups:
                group['lr'] = lr_at_step(step, total_steps, warmup_steps, lr)
            loss = F.cross_entropy(model(x_batch), y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            running_loss += loss.item() * len(batch_idx)
        train_acc, train_loss = evaluate(model, x_curve, y_curve)
        val_acc, val_loss = evaluate(model, x_val, y_val)
        epoch_stats = dict(epoch=epoch, run_loss=running_loss / n_train, train_acc=train_acc, train_loss=train_loss,
                           val_acc=val_acc, val_loss=val_loss, sec=time.time() - start_time)
        history.append(epoch_stats)
        log(f'[{run_name}] ep {epoch:2d} loss {epoch_stats["run_loss"]:.3f} | train {train_acc:.4f} | '
            f'val {val_acc:.4f} ({val_loss:.3f}) | {epoch_stats["sec"]:.0f}s')
        if val_acc > best['val_acc']:
            best = {'val_acc': val_acc, 'epoch': epoch, 'state': copy.deepcopy(model.state_dict())}
    return history, best


def calibration_stats(logits, labels, n_bins=15):
    # acc, NLL, ECE with 15 bins, and some confidence numbers
    probs = logits.softmax(1)
    confidence, pred = probs.max(1)
    correct = (pred == labels).float()
    edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.float().mean() * (confidence[in_bin].mean() - correct[in_bin].mean()).abs()
    wrong = correct == 0
    return dict(acc=correct.mean().item(), nll=F.cross_entropy(logits, labels).item(), ece=float(ece),
                conf_mean=confidence.mean().item(), conf_correct=confidence[~wrong].mean().item(),
                conf_wrong=confidence[wrong].mean().item(),
                wrong_over_90=(wrong & (confidence > 0.9)).float().mean().item())


# =============================================================================
# Split
# =============================================================================
def make_split(config):
    seed = config['seed']
    x_all, y_all, _, _ = load_cifar(config['data_root'])
    labels = y_all.numpy()
    train_idx, val_idx = train_test_split(np.arange(len(labels)), test_size=config['n_val'], stratify=labels,
                                          random_state=seed)
    train_idx, val_idx = np.sort(train_idx), np.sort(val_idx)

    # mean/std per channel, train part only
    train_images = x_all[train_idx].float() / 255.
    mean = train_images.mean(dim=(0, 2, 3)).tolist()
    std = train_images.std(dim=(0, 2, 3)).tolist()

    save_json({'roll_number': config['roll_number'], 'seed': seed, 'method': 'sklearn train_test_split, stratify=labels',
               'n_train': len(train_idx), 'n_val': len(val_idx), 'mean': mean, 'std': std,
               'train_idx': train_idx.tolist(), 'val_idx': val_idx.tolist()}, config['split_file'])
    print('seed', seed, '->', config['split_file'])
    print('train per class', np.bincount(labels[train_idx]).tolist())
    print('val per class  ', np.bincount(labels[val_idx]).tolist())
    print('mean', np.round(mean, 4), 'std', np.round(std, 4))


# =============================================================================
# Q1(a): is the MLP bad because it has no locality prior?
# =============================================================================
# dense = 3072-512-512-10, local = first layer only sees 5x5 windows (no weight sharing),
# rand = like local but each unit gets 25 random pixels (same #params, no locality)
def q1a_mlps(config, test=False):
    train_cfg = config['classifier']
    base_seed = config['seed']
    seeds = [base_seed + s for s in config['q1a']['seeds']]
    log = Logger('logs/q1a.log')
    os.makedirs('checkpoints/q1a', exist_ok=True)

    data = CifarData(config)
    x_train, y_train = data.get('train')
    x_val, y_val = data.get('val')
    # fixed 5k train images for the train curve
    curve_idx = torch.randperm(len(x_train),
                               generator=torch.Generator().manual_seed(base_seed))[:train_cfg['train_eval_size']]

    def build_model(name):
        if name == 'dense':
            return MLP()
        if name == 'local':
            return LocalMLP()
        return LocalMLP(shuffle_seed=base_seed + 1)  # rand, same wiring for all seeds

    def train_run(name, lr, seed):
        # skipped if the run is already done
        run_name = f'{name}_lr{lr}_s{seed}'
        result_file = f'results/q1a/{run_name}.json'
        if os.path.exists(result_file):
            return load_json(result_file)
        set_seed(seed)
        model = build_model(name)
        log(f'--- {run_name}: {count_params(model):,} params')
        history, best = train_model(model, x_train, y_train, x_val, y_val, train_cfg, lr, seed, log, run_name,
                                    x_curve=x_train[curve_idx], y_curve=y_train[curve_idx])
        torch.save(best['state'], f'checkpoints/q1a/{run_name}.pt')
        result = dict(name=name, lr=lr, seed=seed, params=count_params(model), best_epoch=best['epoch'],
                      best_val=best['val_acc'], hist=history)
        save_json(result, result_file)
        return result

    def pick_lr(name):
        # best val accuracy with the first seed
        runs = [train_run(name, lr, seeds[0]) for lr in train_cfg['lr_grid']]
        return max(runs, key=lambda run: run['best_val'])['lr']

    if not test:
        for name in Q1A_MODELS:
            lr = pick_lr(name)
            log(f'{name}: picked lr={lr} on val')
            for seed in seeds[1:]:
                train_run(name, lr, seed)
        return

    # test: everything is trained already, train_run only reads the jsons
    x_test, y_test = data.get('test')
    summary = {}
    for name in Q1A_MODELS:
        lr = pick_lr(name)
        rows = []
        for seed in seeds:
            run = train_run(name, lr, seed)
            model = build_model(name)
            model.load_state_dict(torch.load(f'checkpoints/q1a/{name}_lr{lr}_s{seed}.pt'))
            test_acc, _ = evaluate(model, x_test, y_test)
            kept_epoch = run['hist'][run['best_epoch'] - 1]
            rows.append(dict(seed=seed, best_epoch=run['best_epoch'], train_acc=kept_epoch['train_acc'],
                             val_acc=kept_epoch['val_acc'], test_acc=test_acc))
        mean_std = {key: [float(np.mean([row[key] for row in rows])), float(np.std([row[key] for row in rows]))]
                    for key in ['train_acc', 'val_acc', 'test_acc']}
        val_per_lr = {str(grid_lr): train_run(name, grid_lr, seeds[0])['best_val'] for grid_lr in train_cfg['lr_grid']}
        summary[name] = dict(lr=lr, params=run['params'], lr_sweep_val=val_per_lr, runs=rows, mean_std=mean_std)
        log(f"{name:6s} lr={lr} params={run['params']:,} | train {mean_std['train_acc'][0]:.4f} | "
            f"val {mean_std['val_acc'][0]:.4f}+-{mean_std['val_acc'][1]:.4f} | "
            f"test {mean_std['test_acc'][0]:.4f}+-{mean_std['test_acc'][1]:.4f}")
    save_json(summary, 'results/q1a/summary.json')


# =============================================================================
# Q1(b): does the MLP learn something useful before it memorises?
# =============================================================================
# dense MLP from Q1(a) on 10k train images with 40% wrong labels (and 0% / 100% to compare),
# no weight decay and a constant lr so it can memorise all of them
def corrupt_labels(labels, rate, rng):
    # rate 1.0 = all labels random, like Zhang et al.
    if rate >= 1.0:
        return torch.from_numpy(rng.randint(0, 10, len(labels)))
    labels = labels.clone()
    idx = np.sort(rng.choice(len(labels), int(round(rate * len(labels))), replace=False))
    shift = rng.randint(1, 10, len(idx))  # to one of the other 9 classes
    labels[idx] = (labels[idx] + torch.from_numpy(shift)) % 10
    return labels


def fraction(hits):
    # None if empty (no wrong labels at noise 0)
    return hits.float().mean().item() if len(hits) else None


def q1b_memorisation(config):
    q1b_cfg = config['q1b']
    base_seed = config['seed']
    log = Logger('logs/q1b.log')
    os.makedirs('results/q1b', exist_ok=True)

    data = CifarData(config)
    x_train, y_train = data.get('train')
    x_val, y_val = data.get('val')
    subset_idx = balanced_subset(y_train.numpy(), q1b_cfg['subset'] // 10, base_seed)
    x_subset, y_true = x_train[subset_idx], y_train[subset_idx]

    for rate in q1b_cfg['noise_rates']:
        result_file = f'results/q1b/noise{rate}.json'
        if os.path.exists(result_file):
            continue
        y_given = corrupt_labels(y_true, rate, np.random.RandomState(base_seed + 7))
        is_wrong = y_given != y_true  # at rate 1.0 ~10% are right by chance
        is_clean = ~is_wrong
        log(f'--- noise {rate}: {int(is_wrong.sum())} / {len(y_given)} labels wrong')

        set_seed(base_seed)
        model = MLP()
        optimizer = torch.optim.Adam(model.parameters(), lr=q1b_cfg['lr'])
        generator = torch.Generator().manual_seed(base_seed)
        history, fitted = [], []
        for epoch in range(0, q1b_cfg['epochs'] + 1):
            if epoch > 0:  # epoch 0 = untrained
                model.train()
                order = torch.randperm(len(x_subset), generator=generator)
                for i in range(0, len(x_subset), q1b_cfg['batch_size']):
                    batch_idx = order[i:i + q1b_cfg['batch_size']]
                    loss = F.cross_entropy(model(x_subset[batch_idx]), y_given[batch_idx])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            # fit_noisy = wrong labels memorised, true_noisy = mislabelled images predicted as their real class
            pred = predict(model, x_subset).argmax(1)
            val_pred = predict(model, x_val).argmax(1)
            epoch_stats = dict(epoch=epoch, fit_all=fraction(pred == y_given),
                               fit_clean=fraction(pred[is_clean] == y_given[is_clean]),
                               fit_noisy=fraction(pred[is_wrong] == y_given[is_wrong]),
                               true_noisy=fraction(pred[is_wrong] == y_true[is_wrong]),
                               val_acc=fraction(val_pred == y_val))
            history.append(epoch_stats)
            fitted.append((pred == y_given).numpy())
            if epoch % 5 == 0:
                log(f'[noise {rate}] ep {epoch:3d} fit {epoch_stats["fit_all"]:.3f} clean {epoch_stats["fit_clean"]} '
                    f'noisy {epoch_stats["fit_noisy"]} true_on_noisy {epoch_stats["true_noisy"]} | '
                    f'val {epoch_stats["val_acc"]:.4f}')

        # first epoch after which each image stays fitted (-1 if not fitted at the end)
        fitted = np.array(fitted)  # (epochs + 1) x images
        first_learned = np.full(len(y_given), -1)
        for i in range(len(y_given)):
            if fitted[-1, i]:
                not_fitted_epochs = np.where(~fitted[:, i])[0]
                first_learned[i] = not_fitted_epochs[-1] + 1 if len(not_fitted_epochs) else 0
        np.savez_compressed(f'results/q1b/noise{rate}_examples.npz', first_learned=first_learned,
                            is_wrong=is_wrong.numpy())
        save_json(dict(rate=rate, n=len(y_given), n_wrong=int(is_wrong.sum()), hist=history), result_file)


# =============================================================================
# Q2: CNN vs MLP with the same number of parameters
# =============================================================================
# fairness criterion and expectations are in configs/q2.yaml. conditions (same change for train/val/test):
# clean, perm = (b) one fixed pixel permutation, patch = (c) 8x8 patches shuffled, block = (c) pixels
# shuffled inside 4x4 blocks. patch/block: new order per image, redrawn every batch for train
def q2_cnn_vs_mlp(config, test=False):
    train_cfg, q2_cfg = config['classifier'], config['q2']
    base_seed = config['seed']
    log = Logger('logs/q2.log')
    os.makedirs('checkpoints/q2', exist_ok=True)

    data = CifarData(config)
    images = {part: data.get(part)[0] for part in ['train', 'val', 'test']}
    labels = data.labels
    # same 5k train images as Q1(a) for the train curve
    curve_idx = torch.randperm(len(labels['train']),
                               generator=torch.Generator().manual_seed(base_seed))[:train_cfg['train_eval_size']]
    pixel_permutation = torch.randperm(1024, generator=torch.Generator().manual_seed(base_seed + 2))  # for (b)

    def apply_condition(condition, batch, generator):
        if condition == 'clean':
            return batch
        if condition == 'perm':
            return permute_pixels(batch, pixel_permutation)
        if condition == 'patch':
            return shuffle_patches(batch, generator, q2_cfg['patch'])
        if condition == 'block':
            return shuffle_inside_blocks(batch, generator, q2_cfg['block'])

    def fixed_images(condition, part):
        # val/test (or curve) images shuffled once with a fixed seed
        seed = {'val': base_seed + 11, 'test': base_seed + 12, 'curve': base_seed + 13}[part]
        part_images = images['train'][curve_idx] if part == 'curve' else images[part]
        return apply_condition(condition, part_images, torch.Generator().manual_seed(seed))

    def build_model(kind):
        return CNN() if kind == 'cnn' else MLP()

    def seeds_for(kind, condition):
        # extra seeds only for clean and perm
        offsets = q2_cfg[f'{kind}_seeds'] if condition in ('clean', 'perm') else [0]
        return [base_seed + s for s in offsets]

    def train_run(kind, condition, lr, seed):
        run_name = f'{kind}_{condition}_lr{lr}_s{seed}'
        result_file = f'results/q2/{run_name}.json'
        if os.path.exists(result_file):
            return load_json(result_file)
        if kind == 'mlp' and condition == 'clean':
            # same as the dense MLP runs of Q1(a), just copy them
            source = f'results/q1a/dense_lr{lr}_s{seed}.json'
            result = load_json(source)
            result['reused_from'] = source
            save_json(result, result_file)
            shutil.copy(f'checkpoints/q1a/dense_lr{lr}_s{seed}.pt', f'checkpoints/q2/{run_name}.pt')
            return result
        set_seed(seed)
        model = build_model(kind)
        # perm: permute once. patch/block: reshuffle every batch
        x_train = permute_pixels(images['train'], pixel_permutation) if condition == 'perm' else images['train']
        if condition in ('patch', 'block'):
            batch_transform = lambda batch, generator: apply_condition(condition, batch, generator)
        else:
            batch_transform = None
        log(f'--- {run_name}: {count_params(model):,} params')
        history, best = train_model(model, x_train, labels['train'], fixed_images(condition, 'val'), labels['val'],
                                    train_cfg, lr, seed, log, run_name, batch_transform=batch_transform,
                                    x_curve=fixed_images(condition, 'curve'), y_curve=labels['train'][curve_idx])
        torch.save(best['state'], f'checkpoints/q2/{run_name}.pt')
        result = dict(model=kind, cond=condition, lr=lr, seed=seed, params=count_params(model),
                      best_epoch=best['epoch'], best_val=best['val_acc'], hist=history)
        save_json(result, result_file)
        return result

    def chosen_lr(kind):
        # picked on clean val (for the MLP this is the Q1(a) sweep)
        runs = [train_run(kind, 'clean', lr, base_seed) for lr in train_cfg['lr_grid']]
        return max(runs, key=lambda run: run['best_val'])['lr']

    if not test:
        for kind in ['cnn', 'mlp']:
            lr = chosen_lr(kind)
            log(f'{kind}: lr {lr} (picked on clean val)')
            for condition in Q2_CONDITIONS:
                for seed in seeds_for(kind, condition):
                    train_run(kind, condition, lr, seed)
        return

    # ---- test results ----
    def load_trained(kind, condition, lr, seed):
        model = build_model(kind)
        model.load_state_dict(torch.load(f'checkpoints/q2/{kind}_{condition}_lr{lr}_s{seed}.pt'))
        return model

    def test_metrics(model, test_images):
        logits = predict(model, test_images)
        stats = calibration_stats(logits, labels['test'])
        pred = logits.argmax(1)
        stats['per_class'] = [(pred[labels['test'] == k] == k).float().mean().item() for k in range(10)]
        stats['pred_hist'] = np.bincount(pred.numpy(), minlength=10).tolist()  # predictions per class
        return stats

    # multiply-adds per image, only conv and fc layers
    # cnn: 3x3 convs 3->32 at 32x32, 32->64 at 16x16, 64->128 at 8x8, then fc 2048->849->10
    multiply_adds = {'cnn': 32 * 32 * 32 * (3 * 9) + 16 * 16 * 64 * (32 * 9) + 8 * 8 * 128 * (64 * 9) + 2048 * 849 + 849 * 10,
                     'mlp': 3072 * 512 + 512 * 512 + 512 * 10}

    summary = {'models': {}, 'runs': {}, 'cross': {}}
    for kind in ['cnn', 'mlp']:
        lr = chosen_lr(kind)
        summary['models'][kind] = dict(params=count_params(build_model(kind)), macs=multiply_adds[kind], lr=lr)
        for condition in Q2_CONDITIONS:
            test_images = fixed_images(condition, 'test')
            seed_results = []
            for seed in seeds_for(kind, condition):
                run = train_run(kind, condition, lr, seed)  # just loads the json
                stats = test_metrics(load_trained(kind, condition, lr, seed), test_images)
                stats.update(seed=seed, val_acc=run['best_val'], best_epoch=run['best_epoch'],
                             train_acc=run['hist'][run['best_epoch'] - 1]['train_acc'])
                seed_results.append(stats)
            test_accs = [s['acc'] for s in seed_results]
            summary['runs'][f'{kind}_{condition}'] = dict(seeds=seed_results, acc_mean=float(np.mean(test_accs)),
                                                          acc_std=float(np.std(test_accs)), n_seeds=len(test_accs))
            first = seed_results[0]
            log(f'{kind:3s} {condition:5s} test {np.mean(test_accs):.4f} +- {np.std(test_accs):.4f} (n={len(test_accs)}) '
                f'| val {first["val_acc"]:.4f} | nll {first["nll"]:.3f} ece {first["ece"]:.3f} '
                f'conf ok/wrong {first["conf_correct"]:.3f}/{first["conf_wrong"]:.3f}')

        # clean model on the shuffled test images, no retraining
        clean_model = load_trained(kind, 'clean', lr, seeds_for(kind, 'clean')[0])
        for condition in Q2_CONDITIONS[1:]:
            stats = test_metrics(clean_model, fixed_images(condition, 'test'))
            summary['cross'][f'{kind}_clean_on_{condition}'] = stats
            log(f'{kind:3s} trained clean, tested {condition:5s}: acc {stats["acc"]:.4f} '
                f'conf {stats["conf_mean"]:.3f} ece {stats["ece"]:.3f}')

    save_json(summary, 'results/q2/summary.json')


# =============================================================================
# Q3: autoencoders
# =============================================================================
def add_noise(images, sigma, generator):
    return (images + sigma * torch.randn(images.shape, generator=generator)).clamp(0, 1)


def noisy_copy(images, part, sigma, base_seed):
    # fixed seed, so the noisy val/test images are always the same
    seed = base_seed + (20 if part == 'val' else 21) + 100 * round(sigma * 100)
    return add_noise(images, sigma, torch.Generator().manual_seed(seed))


@torch.no_grad()
def reconstruction_mse(autoencoder, inputs, targets, batch_size=1000):
    autoencoder.eval()
    squared_error = sum(F.mse_loss(autoencoder(inputs[i:i + batch_size]), targets[i:i + batch_size], reduction='sum').item()
                        for i in range(0, len(inputs), batch_size))
    return squared_error / targets.numel()


def psnr(mse):
    return 10 * math.log10(1 / mse)


def train_autoencoder(name, code_channels, images_01, ae_cfg, base_seed, log, sigma=0.0):
    # Adam + cosine, MSE loss. sigma > 0 -> denoising AE (noisy in, clean target). keeps the best val epoch
    result_file = f'results/q3/{name}.json'
    if os.path.exists(result_file):
        return load_json(result_file)
    set_seed(base_seed)
    autoencoder = ConvAE(code_channels)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=ae_cfg['lr'])
    n_train, batch_size = len(images_01['train']), ae_cfg['batch_size']
    total_steps = ae_cfg['epochs'] * math.ceil(n_train / batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * step / total_steps)))
    generator = torch.Generator().manual_seed(base_seed)
    val_inputs = images_01['val'] if sigma == 0 else noisy_copy(images_01['val'], 'val', sigma, base_seed)
    log(f'--- {name}: code {code_channels}x4x4 = {16 * code_channels} dims, {count_params(autoencoder):,} params, '
        f'train noise {sigma}')
    history, best_mse, best_state, best_epoch = [], 1e9, None, 0
    for epoch in range(1, ae_cfg['epochs'] + 1):
        autoencoder.train()
        order = torch.randperm(n_train, generator=generator)
        running_mse = 0.
        for i in range(0, n_train, batch_size):
            clean_batch = images_01['train'][order[i:i + batch_size]]
            inputs = clean_batch if sigma == 0 else add_noise(clean_batch, sigma, generator)  # new noise every batch
            loss = F.mse_loss(autoencoder(inputs), clean_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_mse += loss.item() * len(clean_batch)
        epoch_stats = dict(epoch=epoch, train_mse=running_mse / n_train,
                           val_mse=reconstruction_mse(autoencoder, val_inputs, images_01['val']))
        history.append(epoch_stats)
        log(f'[{name}] ep {epoch:2d} train {epoch_stats["train_mse"]:.5f} | val {epoch_stats["val_mse"]:.5f} '
            f'({psnr(epoch_stats["val_mse"]):.2f} dB)')
        if epoch in ae_cfg['snapshot_epochs']:  # for Q3(c)
            torch.save(autoencoder.state_dict(), f'checkpoints/q3/{name}_ep{epoch}.pt')
        if epoch_stats['val_mse'] < best_mse:
            best_mse, best_epoch = epoch_stats['val_mse'], epoch
            best_state = {key: value.clone() for key, value in autoencoder.state_dict().items()}
    torch.save(best_state, f'checkpoints/q3/{name}.pt')
    result = dict(name=name, code_ch=code_channels, code_dim=16 * code_channels, params=count_params(autoencoder),
                  train_sigma=sigma, best_epoch=best_epoch, val_mse=best_mse, val_psnr=psnr(best_mse), hist=history)
    save_json(result, result_file)
    return result


def load_autoencoder(name, code_channels):
    autoencoder = ConvAE(code_channels)
    autoencoder.load_state_dict(torch.load(f'checkpoints/q3/{name}.pt'))
    return autoencoder.eval()


def images_in_01(config):
    # the autoencoders work on [0, 1] images
    data = CifarData(config)
    return data, {part: data.get(part, normalise=False)[0] for part in ['train', 'val', 'test']}


def q3a_autoencoders(config):
    # (a) 3 AEs, only the bottleneck differs (4/16/64 channels at 4x4). also the DAE for (b)
    ae_cfg, base_seed = config['q3'], config['seed']
    log = Logger('logs/q3.log')
    os.makedirs('checkpoints/q3', exist_ok=True)
    data, images_01 = images_in_01(config)

    autoencoders = [train_autoencoder(f'ae{c}', c, images_01, ae_cfg, base_seed, log) for c in ae_cfg['code_channels']]

    # only reconstruction counts here -> lowest val MSE
    picked = min(autoencoders, key=lambda result: result['val_mse'])
    test_mse = reconstruction_mse(load_autoencoder(picked['name'], picked['code_ch']), images_01['test'], images_01['test'])
    table = [dict(name=r['name'], code_dim=r['code_dim'], params=r['params'], val_mse=r['val_mse'],
                  val_psnr=r['val_psnr'], best_epoch=r['best_epoch'], final_train_mse=r['hist'][-1]['train_mse'])
             for r in autoencoders]
    save_json(dict(selected=picked['name'], code_ch=picked['code_ch'], test_mse=test_mse, test_psnr=psnr(test_mse),
                   table=table), 'results/q3/selection.json')
    for row in table:
        log(f"{row['name']:5s} {row['code_dim']:5d} dims {row['params']:,} params | val mse {row['val_mse']:.5f} "
            f"({row['val_psnr']:.2f} dB) | train mse {row['final_train_mse']:.5f}")
    log(f"picked {picked['name']} on val; test mse {test_mse:.5f} ({psnr(test_mse):.2f} dB)")

    train_autoencoder('dae', picked['code_ch'], images_01, ae_cfg, base_seed, log, sigma=ae_cfg['noise_sigma'])


def q3b_denoising(config):
    # (b) the clean CNN from Q2 (not retrained) on noisy images, AE(noisy) and DAE(noisy),
    # and both AEs on clean images to see what the reconstruction alone costs
    ae_cfg, base_seed = config['q3'], config['seed']
    log = Logger('logs/q3.log')
    data, images_01 = images_in_01(config)

    lr = load_json('results/q2/summary.json')['models']['cnn']['lr']
    classifier = CNN()
    classifier.load_state_dict(torch.load(f'checkpoints/q2/cnn_clean_lr{lr}_s{base_seed}.pt'))

    selection = load_json('results/q3/selection.json')
    autoencoder = load_autoencoder(selection['selected'], selection['code_ch'])
    denoiser = load_autoencoder('dae', selection['code_ch'])
    y_test = data.labels['test']
    clean = images_01['test']

    def score(images):
        stats = calibration_stats(predict(classifier, data.normalise(images)), y_test)
        mse = ((images - clean) ** 2).mean().item()
        stats['psnr'] = psnr(mse) if mse > 0 else None  # clean vs clean has no psnr
        return stats

    def per_class_accuracy(images):
        pred = predict(classifier, data.normalise(images)).argmax(1)
        return [(pred[y_test == c] == c).float().mean().item() for c in range(10)]

    results = {'cnn_lr': lr, 'ae': selection['selected'], 'train_sigma': ae_cfg['noise_sigma'], 'levels': {}}
    results['clean'] = score(clean)
    results['ae_on_clean'] = score(predict(autoencoder, clean))
    results['dae_on_clean'] = score(predict(denoiser, clean))
    log(f"CNN clean {results['clean']['acc']:.4f} | AE(clean) {results['ae_on_clean']['acc']:.4f} "
        f"({results['ae_on_clean']['psnr']:.2f} dB) | DAE(clean) {results['dae_on_clean']['acc']:.4f}")

    for sigma in ae_cfg['eval_sigmas']:
        noisy = noisy_copy(images_01['test'], 'test', sigma, base_seed)
        ae_output, dae_output = predict(autoencoder, noisy), predict(denoiser, noisy)
        level = {'noisy': score(noisy), 'ae_on_noisy': score(ae_output), 'dae_on_noisy': score(dae_output)}
        acc_clean, acc_noisy, acc_dae = results['clean']['acc'], level['noisy']['acc'], level['dae_on_noisy']['acc']
        level['recovered_fraction'] = (acc_dae - acc_noisy) / (acc_clean - acc_noisy)  # share of the lost accuracy back
        results['levels'][str(sigma)] = level
        log(f"sigma {sigma}: noisy {acc_noisy:.4f} ({level['noisy']['psnr']:.2f} dB) | AE {level['ae_on_noisy']['acc']:.4f} "
            f"({level['ae_on_noisy']['psnr']:.2f} dB) | DAE {acc_dae:.4f} ({level['dae_on_noisy']['psnr']:.2f} dB) "
            f"| recovered {level['recovered_fraction']:.2f}")
        if sigma == ae_cfg['noise_sigma']:
            # per class acc at the training noise level + example images for the figure
            level['per_class_noisy'], level['per_class_dae'] = per_class_accuracy(noisy), per_class_accuracy(dae_output)
            np.savez_compressed('results/q3/denoise_examples.npz', clean=clean[:8].numpy(), noisy=noisy[:8].numpy(),
                                ae=ae_output[:8].numpy(), dae=dae_output[:8].numpy())

    save_json(results, 'results/q3/denoise.json')


@torch.no_grad()
def encode_images(model, images, batch_size=1000):
    model.eval()
    return torch.cat([model.encode(images[i:i + batch_size]) for i in range(0, len(images), batch_size)]).numpy()


def standardise(features):
    # with the train mean/std
    mean, std = features['train'].mean(0), features['train'].std(0) + 1e-6
    return {part: ((values - mean) / std).astype(np.float32) for part, values in features.items()}


def linear_probe(features, labels, C_values):
    # logistic regression, C picked on val
    best_C, best_model, val_by_C = None, None, {}
    for C in C_values:
        model = LogisticRegression(C=C, max_iter=300).fit(features['train'], labels['train'])
        val_by_C[str(C)] = model.score(features['val'], labels['val'])
        if best_C is None or val_by_C[str(C)] > val_by_C[str(best_C)]:
            best_C, best_model = C, model
    return dict(C=best_C, val=val_by_C[str(best_C)], test=best_model.score(features['test'], labels['test']),
                val_by_C=val_by_C)


def knn_probe(features, labels, k_values, batch_size=500):
    # euclidean kNN with majority vote, k picked on val
    train_codes = torch.from_numpy(features['train'])
    train_labels = torch.from_numpy(labels['train'])
    train_sq_norms = (train_codes ** 2).sum(1)
    k_max = max(k_values)

    def nearest(queries):
        # |q - t|^2 = |q|^2 - 2 q.t + |t|^2 and |q|^2 doesn't change the order, so it is left out
        queries = torch.from_numpy(queries)
        neighbours = []
        for i in range(0, len(queries), batch_size):
            distances = train_sq_norms[None] - 2 * queries[i:i + batch_size] @ train_codes.T
            neighbours.append(distances.topk(k_max, largest=False).indices)
        return torch.cat(neighbours)

    def vote(neighbours, k):
        # most common label among the k nearest, ties go to the smaller class id
        return F.one_hot(train_labels[neighbours[:, :k]], 10).sum(1).argmax(1).numpy()

    val_neighbours, test_neighbours = nearest(features['val']), nearest(features['test'])
    val_acc = {k: (vote(val_neighbours, k) == labels['val']).mean() for k in k_values}
    best_k = max(val_acc, key=val_acc.get)
    return dict(k=best_k, val=float(val_acc[best_k]), test=float((vote(test_neighbours, best_k) == labels['test']).mean()))


def q3c_probes(config):
    # (c) class information in the frozen codes vs reconstruction. baselines: random encoder and raw
    # pixels. the AE snapshots (epochs 1, 2, 5, 10, 20) are probed on val only
    ae_cfg, base_seed = config['q3'], config['seed']
    log = Logger('logs/q3.log')
    data, images_01 = images_in_01(config)
    labels = {part: data.labels[part].numpy() for part in ['train', 'val', 'test']}

    def codes_of(model):
        return standardise({part: encode_images(model, images_01[part]) for part in ['train', 'val', 'test']})

    def probe_trained(name, code_channels):
        autoencoder = load_autoencoder(name, code_channels)
        codes = codes_of(autoencoder)
        mse = reconstruction_mse(autoencoder, images_01['test'], images_01['test'])
        return dict(name=name, dims=16 * code_channels, test_mse=mse, test_psnr=psnr(mse),
                    linear=linear_probe(codes, labels, ae_cfg['probe_C']), knn=knn_probe(codes, labels, ae_cfg['knn_k']))

    def probe_random_encoder():
        # untrained ae64 encoder, but with BN stats from the train images like the trained ones
        set_seed(base_seed + 99)
        random_ae = ConvAE(64)
        for module in random_ae.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.reset_running_stats()
                module.momentum = None  # cumulative average
        random_ae.train()
        with torch.no_grad():
            for i in range(0, len(images_01['train']), 500):
                random_ae.encoder(images_01['train'][i:i + 500])
        codes = codes_of(random_ae)
        return dict(name='random_enc', dims=1024, test_mse=None, test_psnr=None,
                    linear=linear_probe(codes, labels, ae_cfg['probe_C']), knn=knn_probe(codes, labels, ae_cfg['knn_k']))

    def probe_pixels():
        pixels = standardise({part: images_01[part].flatten(1).numpy() for part in ['train', 'val', 'test']})
        # only the 2 smallest C, larger ones are too slow on 3072 dims
        return dict(name='pixels', dims=3072, test_mse=0.0, test_psnr=None,
                    linear=linear_probe(pixels, labels, ae_cfg['probe_C'][:2]), knn=knn_probe(pixels, labels, ae_cfg['knn_k']))

    def probe_snapshot(name, code_channels, epoch, C):
        # same C as for the final AE
        autoencoder = ConvAE(code_channels)
        autoencoder.load_state_dict(torch.load(f'checkpoints/q3/{name}_ep{epoch}.pt'))
        codes = standardise({part: encode_images(autoencoder, images_01[part]) for part in ['train', 'val']})
        model = LogisticRegression(C=C, max_iter=300).fit(codes['train'], labels['train'])
        val_mse = load_json(f'results/q3/{name}.json')['hist'][epoch - 1]['val_mse']
        return dict(name=name, epoch=epoch, val_mse=val_mse, val_psnr=psnr(val_mse),
                    val_linear=model.score(codes['val'], labels['val']))

    selection = load_json('results/q3/selection.json')
    final = [probe_trained(f'ae{c}', c) for c in ae_cfg['code_channels']]
    final += [probe_trained('dae', selection['code_ch']), probe_random_encoder(), probe_pixels()]
    for row in final:
        psnr_text = f"{row['test_psnr']:.2f}" if row['test_psnr'] else '-'
        log(f"{row['name']:10s} {row['dims']:4d}d | test psnr {psnr_text} | linear {row['linear']['test']:.4f} "
            f"(C={row['linear']['C']}) | knn {row['knn']['test']:.4f} (k={row['knn']['k']})")

    chosen_C = {row['name']: row['linear']['C'] for row in final}
    snapshots = []
    for c in ae_cfg['code_channels']:
        name = f'ae{c}'
        for epoch in ae_cfg['snapshot_epochs']:
            snapshot = probe_snapshot(name, c, epoch, chosen_C[name])
            snapshots.append(snapshot)
            log(f'{name} ep {epoch:2d}: val psnr {snapshot["val_psnr"]:.2f} | val linear probe {snapshot["val_linear"]:.4f}')

    save_json({'final': final, 'snapshots': snapshots}, 'results/q3/probe.json')


# =============================================================================
# Q4 (bonus): SVMs and clustering on one fixed representation
# =============================================================================
# representation and 10k train subset were fixed in configs/q4.yaml before fitting anything
def best_q3_encoder():
    # trained encoder with the best val linear probe in Q3(c)
    final = load_json('results/q3/probe.json')['final']
    trained = [row for row in final if row['name'] in ('ae4', 'ae16', 'ae64', 'dae')]
    return max(trained, key=lambda row: row['linear']['val'])['name']


def load_q4_features(config):
    # frozen codes, standardised with the stats of the 10k train subset (also saved in splits/)
    base_seed, per_class = config['seed'], config['q4']['subset_per_class']
    encoder_name = best_q3_encoder()
    encoder = ConvAE(load_json(f'results/q3/{encoder_name}.json')['code_ch'])
    encoder.load_state_dict(torch.load(f'checkpoints/q3/{encoder_name}.pt'))
    encoder.eval()
    data = CifarData(config)
    codes = {}
    with torch.no_grad():
        for part in ['train', 'val', 'test']:
            images = data.get(part, normalise=False)[0]
            codes[part] = torch.cat([encoder.encode(images[i:i + 1000]) for i in range(0, len(images), 1000)]).numpy()

    y_train = data.labels['train'].numpy()
    subset_idx = balanced_subset(y_train, per_class, base_seed + 31)
    save_json({'seed': base_seed + 31, 'per_class': per_class, 'note': 'positions inside the 45k train split',
               'subset': subset_idx.tolist()}, f'splits/q4_subset_{base_seed}.json')
    mean, std = codes['train'][subset_idx].mean(0), codes['train'][subset_idx].std(0) + 1e-6
    return dict(encoder=encoder_name,
                x_train=(codes['train'][subset_idx] - mean) / std, y_train=y_train[subset_idx],
                train_cifar_idx=data.cifar_index['train'][subset_idx],  # for the figure
                x_val=(codes['val'] - mean) / std, y_val=data.labels['val'].numpy(),
                x_test=(codes['test'] - mean) / std, y_test=data.labels['test'].numpy(),
                test_cifar_idx=data.cifar_index['test'])


def make_svm(kernel, C, q4_cfg):
    # gamma='scale' = 1 / (dims * var), ovo keeps the 45 pair scores for (b) and (c)
    return SVC(kernel=kernel, C=C, gamma='scale', degree=q4_cfg['poly_degree'], coef0=1.0,
               cache_size=2000, max_iter=q4_cfg['max_iter'], decision_function_shape='ovo')


def q4a_svm_sweep(config):
    # (a) every kernel and C, best on val, then test once
    q4_cfg = config['q4']
    log = Logger('logs/q4.log')
    features = load_q4_features(config)
    log(f"representation {features['encoder']}: train subset {features['x_train'].shape}, "
        f"val {features['x_val'].shape}, test {features['x_test'].shape}")

    sweep = []
    for kernel in q4_cfg['kernels']:
        for C in q4_cfg['C']:
            svm = make_svm(kernel, C, q4_cfg)
            start_time = time.time()
            svm.fit(features['x_train'], features['y_train'])
            result = dict(kernel=kernel, C=C, fit_sec=time.time() - start_time, fit_status=int(svm.fit_status_),
                          train_acc=svm.score(features['x_train'], features['y_train']),
                          val_acc=svm.score(features['x_val'], features['y_val']),
                          sv_frac=float(svm.n_support_.sum() / len(features['y_train'])),
                          # SVs with alpha = C in any of the 45 pair problems (inside margin or misclassified)
                          bounded_frac=float((np.abs(svm.dual_coef_) >= C * (1 - 1e-6)).any(0).mean()))
            sweep.append(result)
            log(f"{kernel:6s} C={C:<6} train {result['train_acc']:.4f} val {result['val_acc']:.4f} "
                f"SV {result['sv_frac']:.3f} (bounded {result['bounded_frac']:.2f}) {result['fit_sec']:.0f}s "
                f"status {result['fit_status']}")

    best = max(sweep, key=lambda r: (r['val_acc'], -r['C']))  # ties -> smaller C
    log(f"picked {best['kernel']} C={best['C']} on val ({best['val_acc']:.4f})")
    svm = make_svm(best['kernel'], best['C'], q4_cfg).fit(features['x_train'], features['y_train'])
    test_pred = svm.predict(features['x_test'])
    confusion = confusion_matrix(features['y_test'], test_pred, labels=list(range(10)))  # rows = true class
    result = dict(best, representation=features['encoder'], dims=int(features['x_train'].shape[1]),
                  test_acc=float((test_pred == features['y_test']).mean()),
                  gamma=float(svm._gamma),  # actual gamma value, q4b needs it
                  confusion=confusion.tolist(), sweep=sweep)
    save_json(result, 'results/q4/svm_selected.json')
    # test scores of the 45 pair classifiers (CLASS_PAIRS order)
    np.save('results/q4/svm_test_scores.npy', svm.decision_function(features['x_test']))
    log(f"test accuracy {result['test_acc']:.4f}")


def class_mean_and_radius(points):
    # mean and rms distance to it
    mean = points.mean(0)
    return mean, np.sqrt(((points - mean) ** 2).sum(1).mean())


def q4b_hard_pairs(config):
    # (b) most confused pairs. SVC is one-vs-one, so the (i, j) part is a binary SVM on i and j. I refit it
    # (same kernel, C, gamma) to get its SVs and alphas and check the scores match the big model
    q4_cfg = config['q4']
    log = Logger('logs/q4.log')
    features = load_q4_features(config)
    svm_info = load_json('results/q4/svm_selected.json')
    ovo_scores = np.load('results/q4/svm_test_scores.npy')

    # test confusions per pair, both directions
    confusion = np.array(svm_info['confusion'])
    confusions = {(i, j): int(confusion[i, j] + confusion[j, i]) for i, j in CLASS_PAIRS}
    ranked = sorted(CLASS_PAIRS, key=lambda pair: (confusions[pair], pair), reverse=True)
    hard_pairs = ranked[:q4_cfg['n_pairs']]
    easy_pair = ranked[-1]  # least confused, for comparison

    def analyse_pair(i, j, keep_images=True):
        in_train = np.isin(features['y_train'], [i, j])
        in_test = np.isin(features['y_test'], [i, j])
        # 1 = class i, so f > 0 means i
        x_pair, y_pair = features['x_train'][in_train], (features['y_train'][in_train] == i).astype(int)
        x_pair_test, y_pair_test = features['x_test'][in_test], (features['y_test'][in_test] == i).astype(int)
        svm = SVC(kernel=svm_info['kernel'], C=svm_info['C'], gamma=svm_info['gamma'], degree=q4_cfg['poly_degree'],
                  coef0=1.0, cache_size=2000, max_iter=q4_cfg['max_iter']).fit(x_pair, y_pair)
        train_scores, test_scores = svm.decision_function(x_pair), svm.decision_function(x_pair_test)
        is_error = (test_scores > 0).astype(int) != y_pair_test
        at_bound = np.abs(svm.dual_coef_[0]) >= svm_info['C'] * (1 - 1e-6)  # alpha = C
        mean_i, radius_i = class_mean_and_radius(features['x_train'][features['y_train'] == i])
        mean_j, radius_j = class_mean_and_radius(features['x_train'][features['y_train'] == j])
        # is the nearest training image (from these two classes) of the same class?
        sq_dist = (x_pair_test ** 2).sum(1)[:, None] + (x_pair ** 2).sum(1)[None] - 2 * x_pair_test @ x_pair.T
        nn_same_class = (y_pair[sq_dist.argmin(1)] == y_pair_test).mean()
        report = dict(pair=[CLASSES[i], CLASSES[j]], confusions=confusions[(i, j)],
                      max_abs_diff_vs_ovo=float(np.abs(test_scores - ovo_scores[in_test, CLASS_PAIRS.index((i, j))]).max()),
                      sv_frac=float(len(svm.support_) / in_train.sum()), bounded_frac_of_sv=float(at_bound.mean()),
                      train_acc=float(((train_scores > 0).astype(int) == y_pair).mean()),
                      test_acc=float(1 - is_error.mean()), err_inside_margin=float((np.abs(test_scores[is_error]) < 1).mean()),
                      separation=float(np.linalg.norm(mean_i - mean_j) / ((radius_i + radius_j) / 2)),
                      nn_same_class=float(nn_same_class))
        if keep_images:
            # for the figure: SVs and test images closest to the boundary
            per_class = q4_cfg['show_per_pair'] // 2
            sv_scores, sv_labels = train_scores[svm.support_], y_pair[svm.support_]
            sv_cifar_idx = features['train_cifar_idx'][in_train][svm.support_]
            report['sv_show'] = []
            for cls in (1, 0):
                members = np.where(sv_labels == cls)[0]
                for p in members[np.argsort(np.abs(sv_scores[members]))[:per_class]]:
                    report['sv_show'].append(dict(cifar_train_idx=int(sv_cifar_idx[p]), label=CLASSES[i if cls else j],
                                                  f=float(sv_scores[p]), bounded=bool(at_bound[p])))
            test_cifar_idx = features['test_cifar_idx'][in_test]
            report['test_show'] = [dict(cifar_test_idx=int(test_cifar_idx[p]), label=CLASSES[i if y_pair_test[p] else j],
                                        f=float(test_scores[p]), pred=CLASSES[i if test_scores[p] > 0 else j])
                                   for p in np.argsort(np.abs(test_scores))[:q4_cfg['show_per_pair']]]
        return report

    result = {'hard': [analyse_pair(i, j) for i, j in hard_pairs], 'easy': analyse_pair(*easy_pair, keep_images=False)}
    for report in result['hard'] + [result['easy']]:
        log(f"{report['pair'][0]:>10s}-{report['pair'][1]:<10s} conf {report['confusions']:3d} | "
            f"pair test acc {report['test_acc']:.3f} | SV {report['sv_frac']:.2f} bounded {report['bounded_frac_of_sv']:.2f} "
            f"| errors in margin {report['err_inside_margin']:.2f} | sep {report['separation']:.3f} "
            f"nn-same {report['nn_same_class']:.3f} | ovo diff {report['max_abs_diff_vs_ovo']:.1e}")
    save_json(result, 'results/q4/pairs.json')


def make_clusterer(method, k, seed):
    if method == 'kmeans':
        return KMeans(k, n_init=10, random_state=seed)
    return GaussianMixture(k, covariance_type='diag', n_init=3, max_iter=300, random_state=seed)


def q4c_clustering(config):
    # (c) k-means / GMM on the same features, labels only for scoring. method and k by val ARI
    q4_cfg, base_seed = config['q4'], config['seed']
    log = Logger('logs/q4.log')
    features = load_q4_features(config)

    sweep = []
    for method in q4_cfg['cluster_methods']:
        for k in q4_cfg['cluster_k']:
            val_clusters = make_clusterer(method, k, base_seed).fit(features['x_train']).predict(features['x_val'])
            result = dict(method=method, k=k, val_ari=adjusted_rand_score(features['y_val'], val_clusters),
                          val_nmi=normalized_mutual_info_score(features['y_val'], val_clusters),
                          val_silhouette=float(silhouette_score(features['x_val'], val_clusters, sample_size=3000,
                                                                random_state=base_seed)))
            sweep.append(result)
            log(f"{method:6s} k={k:2d} val ARI {result['val_ari']:.4f} NMI {result['val_nmi']:.4f} "
                f"silhouette {result['val_silhouette']:.3f}")

    best = max(sweep, key=lambda r: r['val_ari'])
    log(f"picked {best['method']} k={best['k']} on val ARI")
    test_clusters = make_clusterer(best['method'], best['k'], base_seed).fit(features['x_train']).predict(features['x_test'])
    y_test = features['y_test']
    contingency = np.zeros((best['k'], 10), int)  # clusters x classes
    np.add.at(contingency, (test_clusters, y_test), 1)

    # every pair: pairwise SVM accuracy vs how well the clusters separate the two classes
    ovo_scores = np.load('results/q4/svm_test_scores.npy')
    cluster_given_class = contingency.T / contingency.sum(0)[:, None]  # P(cluster | class), 10 x K
    pairs = []
    for column, (i, j) in enumerate(CLASS_PAIRS):
        in_pair = np.isin(y_test, [i, j])
        svm_acc = float(((ovo_scores[in_pair, column] > 0) == (y_test[in_pair] == i)).mean())
        tv = float(0.5 * np.abs(cluster_given_class[i] - cluster_given_class[j]).sum())  # 0 = same clusters, 1 = no overlap
        pairs.append(dict(pair=f'{CLASSES[i]}-{CLASSES[j]}', svm_pair_acc=svm_acc, cluster_tv=tv,
                          disagreement=(2 * svm_acc - 1) - tv,
                          pair_ari=float(adjusted_rand_score(y_test[in_pair], test_clusters[in_pair]))))
    pairs.sort(key=lambda r: -r['disagreement'])  # biggest disagreement first

    result = dict(selected=best, sweep=sweep, test_ari=adjusted_rand_score(y_test, test_clusters),
                  test_nmi=normalized_mutual_info_score(y_test, test_clusters), contingency=contingency.tolist(),
                  pairs=pairs)
    save_json(result, 'results/q4/cluster_selected.json')
    log(f"test ARI {result['test_ari']:.4f} NMI {result['test_nmi']:.4f}")
    for row in result['pairs'][:5]:
        log(f"  {row['pair']:20s} SVM pair acc {row['svm_pair_acc']:.3f} vs cluster TV {row['cluster_tv']:.3f}")


# =============================================================================
# Figures for the report
# =============================================================================
BLUE, ORANGE, GREEN, RED = 'tab:blue', 'tab:orange', 'tab:green', 'tab:red'
BLACK, DARK_GREY, LIGHT_GREY = 'black', 'dimgray', '0.88'
COLUMN_WIDTH, PAGE_WIDTH = 3.3, 6.9  # inches (cvpr template)


def save_figure(fig, name):
    fig.savefig(f'figures/{name}.pdf')
    fig.savefig(f'figures/{name}.png', dpi=200)
    plt.close(fig)
    print('wrote', name)


def hide_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def figure_q1a():
    summary = load_json('results/q1a/summary.json')
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.55), sharex=True)
    names = {'dense': 'Dense MLP', 'local': 'Local MLP', 'rand': 'Rand-sparse MLP'}
    for (key, label), colour in zip(names.items(), [BLUE, ORANGE, GREEN]):
        lr = summary[key]['lr']
        histories = [load_json(f"results/q1a/{key}_lr{lr}_s{run['seed']}.json")['hist'] for run in summary[key]['runs']]
        epochs = np.arange(1, len(histories[0]) + 1)
        for ax, metric in zip(axes, ['train_acc', 'val_acc']):
            values = np.array([[row[metric] for row in history] for history in histories])
            ax.fill_between(epochs, values.min(0), values.max(0), color=colour, alpha=0.12, lw=0)
            ax.plot(epochs, values.mean(0), color=colour, label=label)
    axes[0].set_title('train accuracy (fixed 5k subset)')
    axes[1].set_title('validation accuracy')
    for ax in axes:
        ax.set_xlabel('epoch')
    axes[0].set_ylim(0.3, 1.0)
    axes[1].set_ylim(0.26, 0.67)
    axes[1].legend(loc='lower right', handlelength=1.2, fontsize=5.8)
    fig.tight_layout(w_pad=0.8)
    save_figure(fig, 'q1a_curves')


def figure_q1b():
    noisy40 = load_json('results/q1b/noise0.4.json')['hist']
    random_labels = load_json('results/q1b/noise1.0.json')['hist']
    clean_labels = load_json('results/q1b/noise0.0.json')['hist']
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_WIDTH, 2.15), gridspec_kw={'width_ratios': [1.35, 1, 1]})
    epochs = np.array([row['epoch'] for row in noisy40])
    ax = axes[0]
    for key, label, colour in [('fit_clean', 'correct labels fitted', BLUE), ('fit_noisy', 'wrong labels fitted', ORANGE),
                               ('true_noisy', 'true class of mislabelled', GREEN), ('val_acc', 'val accuracy', RED)]:
        ax.plot(epochs[1:], [row[key] for row in noisy40][1:], color=colour, label=label)
    peak = max(noisy40, key=lambda row: row['val_acc'])
    ax.axvline(peak['epoch'], color=DARK_GREY, lw=0.6)
    ax.text(peak['epoch'], 1.04, f"val peak (ep {peak['epoch']})", color=DARK_GREY, fontsize=5.6, ha='center')
    ax.set_xscale('log')
    ax.set_xlabel('epoch (log)')
    ax.set_ylabel('fraction of examples')
    ax.set_ylim(-0.02, 1.1)
    ax.set_title('(a) 40% wrong labels: training-set behaviour', pad=9)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.46), ncol=2, handlelength=1.2, fontsize=5.6, columnspacing=1.0)

    ax = axes[1]
    examples = np.load('results/q1b/noise0.4_examples.npz')
    first_learned, is_wrong = examples['first_learned'], examples['is_wrong']
    epoch_grid = np.arange(0, len(noisy40))
    for mask, label, colour in [(~is_wrong, 'correctly labelled', BLUE), (is_wrong, 'mislabelled', ORANGE)]:
        first = first_learned[mask]
        ax.plot(epoch_grid[1:], [(first[(first >= 0)] <= e).sum() / len(first) for e in epoch_grid[1:]],
                color=colour, label=label)
    ax.set_xscale('log')
    ax.set_xlabel('epoch (log)')
    ax.set_ylabel('fraction learned for good')
    ax.set_title('(b) when each example is fitted (40%)', pad=9)
    ax.legend(loc='upper left', handlelength=1.2)

    ax = axes[2]
    epochs_random = [row['epoch'] for row in random_labels]
    ax.plot(epochs_random, [row['fit_all'] for row in random_labels], color=ORANGE, label='fit, random labels')
    ax.plot(epochs_random, [row['val_acc'] for row in random_labels], color=ORANGE, ls=(0, (1.5, 1.5)),
            label='val, random labels')
    ax.plot(epochs_random, [row['fit_all'] for row in clean_labels], color=BLUE, label='fit, clean labels')
    ax.plot(epochs_random, [row['val_acc'] for row in clean_labels], color=BLUE, ls=(0, (1.5, 1.5)), label='val, clean labels')
    ax.set_xlabel('epoch')
    ax.set_title('(c) capacity check', pad=9)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.46), ncol=2, handlelength=1.4, fontsize=5.6, columnspacing=1.0)
    fig.tight_layout(w_pad=0.6)
    save_figure(fig, 'q1b_memorisation')


def figure_q2():
    summary = load_json('results/q2/summary.json')
    names = ['clean', 'pixel perm.\n(b)', 'patch shuffle\n(c) local kept', 'in-block shuffle\n(c) layout kept']
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 1.8), gridspec_kw={'width_ratios': [1.25, 1]})
    ax = axes[0]
    x = np.arange(4)
    bar_width = 0.34
    for k, (kind, label, colour) in enumerate([('cnn', 'CNN', BLUE), ('mlp', 'MLP', ORANGE)]):
        accuracies = [summary['runs'][f'{kind}_{c}']['acc_mean'] for c in Q2_CONDITIONS]
        ax.bar(x + (k - 0.5) * bar_width, accuracies, bar_width * 0.92, color=colour, label=f'{label}')
        for x_pos, acc in zip(x + (k - 0.5) * bar_width, accuracies):
            ax.text(x_pos, acc + 0.012, f'{100 * acc:.1f}', ha='center', fontsize=5.6, color=BLACK)
        clean_model_acc = [None] + [summary['cross'][f'{kind}_clean_on_{c}']['acc'] for c in Q2_CONDITIONS[1:]]
        ax.scatter(x[1:] + (k - 0.5) * bar_width, clean_model_acc[1:], s=16, marker='D', color='white', edgecolor=BLACK,
                   lw=0.8, zorder=3, label='same model trained on clean images (no retraining)' if k == 0 else None)
    ax.set_xticks(x, names)
    ax.set_ylabel('test accuracy')
    ax.set_ylim(0, 0.9)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=5.6, ncol=3, handlelength=1.0,
              columnspacing=1.0)
    ax.set_title('(a) test accuracy (bars: trained and tested on the condition)', pad=14)

    ax = axes[1]
    per_class = {c: summary['runs'][f'cnn_{c}']['seeds'][0]['per_class'] for c in ['clean', 'patch', 'block']}
    order = np.argsort(per_class['clean'])
    rows = np.arange(10)
    for c, colour, label in [('clean', DARK_GREY, 'clean'), ('patch', GREEN, 'patch shuffle'),
                             ('block', RED, 'in-block shuffle')]:
        ax.scatter(np.array(per_class[c])[order], rows, s=13, color=colour if c != 'clean' else 'white',
                   edgecolor=colour if c != 'clean' else BLACK, lw=0.9, zorder=3, label=label)
    for row, cls in enumerate(order):
        values = [per_class['patch'][cls], per_class['block'][cls], per_class['clean'][cls]]
        ax.plot([min(values), max(values)], [row, row], color=LIGHT_GREY, lw=1.2, zorder=1)
    ax.set_yticks(rows, [CLASSES[cls] for cls in order])
    ax.set_xlabel('CNN test accuracy per class')
    ax.set_xlim(right=1.06)
    ax.set_title('(b) which classes need what (CNN)')
    ax.legend(loc='lower right', fontsize=5.6, handletextpad=0.2)
    fig.tight_layout(w_pad=1.0)
    save_figure(fig, 'q2_conditions')


def figure_q3_reconstructions():
    # 8 test images: originals, the 3 AEs, and the noisy ones at sigma 0.2
    examples = np.load('results/q3/denoise_examples.npz')
    originals = torch.from_numpy(examples['clean'])
    rows = [('original', examples['clean'])]
    for code_channels in [4, 16, 64]:
        autoencoder = ConvAE(code_channels)
        autoencoder.load_state_dict(torch.load(f'checkpoints/q3/ae{code_channels}.pt'))
        rows.append((f'AE {16 * code_channels}-d', predict(autoencoder, originals).numpy()))
    selection = load_json('results/q3/selection.json')
    rows += [('noisy, σ=0.2', examples['noisy']), (f"AE {16 * selection['code_ch']}-d (noisy)", examples['ae']),
             ('DAE (noisy)', examples['dae'])]
    n_images = 8
    fig, axes = plt.subplots(len(rows), n_images, figsize=(COLUMN_WIDTH, COLUMN_WIDTH * len(rows) / n_images * 1.02))
    for r, (label, images) in enumerate(rows):
        for c in range(n_images):
            ax = axes[r, c]
            ax.imshow(np.clip(images[c].transpose(1, 2, 0), 0, 1), interpolation='nearest')
            hide_axes(ax)
        axes[r, 0].set_ylabel(label, rotation=0, ha='right', va='center', fontsize=5.8, labelpad=2)
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    save_figure(fig, 'q3_recon')


def figure_q3_probes():
    probe = load_json('results/q3/probe.json')
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 1.95))
    snapshots = probe['snapshots']
    for name, colour, label in [('ae4', BLUE, 'AE 64-d'), ('ae16', ORANGE, 'AE 256-d'), ('ae64', GREEN, 'AE 1024-d')]:
        points = sorted([s for s in snapshots if s['name'] == name], key=lambda s: s['epoch'])
        ax.plot([s['val_psnr'] for s in points], [s['val_linear'] for s in points], color=colour, lw=1.1, label=label,
                marker='o', ms=3.5, mec='white', mew=0.6)
        for s in points:
            if s['epoch'] in (1, 20):
                ax.annotate(f"ep {s['epoch']}", (s['val_psnr'], s['val_linear']), fontsize=5.4, color=DARK_GREY,
                            xytext=(3, -8 if s['epoch'] == 1 else 3), textcoords='offset points')
    # the baselines have no PSNR, so just dashed lines
    final = {row['name']: row for row in probe['final']}
    left_edge = min(s['val_psnr'] for s in snapshots)
    for key, label in [('random_enc', 'random encoder, 1024-d'), ('pixels', 'raw pixels')]:
        ax.axhline(final[key]['linear']['val'], color=DARK_GREY, lw=0.7, ls=(0, (2, 2)))
        ax.text(left_edge, final[key]['linear']['val'] + 0.002, label, fontsize=5.6, color=DARK_GREY, va='bottom')
    ax.set_xlabel('validation reconstruction PSNR (dB)')
    ax.set_ylabel('val linear-probe accuracy')
    ax.legend(loc='lower right', handlelength=1.2)
    fig.tight_layout()
    save_figure(fig, 'q3_probe_vs_recon')


def figure_q4_sweep():
    svm_info = load_json('results/q4/svm_selected.json')
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 1.6), sharex=True)
    for kernel, colour in zip(['linear', 'poly', 'rbf'], [BLUE, ORANGE, GREEN]):
        rows = sorted([r for r in svm_info['sweep'] if r['kernel'] == kernel], key=lambda r: r['C'])
        C_values = [r['C'] for r in rows]
        axes[0].plot(C_values, [r['val_acc'] for r in rows], color=colour, marker='o', ms=3.5, mec='white', mew=0.6,
                     label=kernel)
        axes[0].plot(C_values, [r['train_acc'] for r in rows], color=colour, lw=0.9, ls=(0, (1.5, 1.5)))
        axes[1].plot(C_values, [r['sv_frac'] for r in rows], color=colour, marker='o', ms=3.5, mec='white', mew=0.6,
                     label=kernel)
    axes[0].set_title('accuracy: val (solid), train (dotted)', fontsize=6.6)
    axes[1].set_title('support-vector fraction', fontsize=6.6)
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xlabel('C')
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc='lower left', handlelength=1.2)
    fig.tight_layout(w_pad=0.8)
    save_figure(fig, 'q4_sweep')


def figure_q4_pairs(config):
    x_train_all, _, x_test, _ = load_cifar(config['data_root'])
    hard_pairs = load_json('results/q4/pairs.json')['hard']
    n_shown = len(hard_pairs[0]['sv_show']) + len(hard_pairs[0]['test_show'])
    fig, axes = plt.subplots(len(hard_pairs), n_shown + 1, figsize=(PAGE_WIDTH, 1.05 * len(hard_pairs)),
                             gridspec_kw={'width_ratios': [1] * (n_shown // 2) + [0.18] + [1] * (n_shown // 2)})
    for r, pair in enumerate(hard_pairs):
        items = [(x_train_all[sv['cifar_train_idx']], f"{sv['label']}\n{sv['f']:+.2f}{' [C]' if sv['bounded'] else ''}")
                 for sv in pair['sv_show']] + [None] + \
                [(x_test[t['cifar_test_idx']], f"{t['label']}\n{t['f']:+.2f}" + ('' if t['pred'] == t['label'] else ' ✗'))
                 for t in pair['test_show']]
        for c, item in enumerate(items):
            ax = axes[r, c]
            hide_axes(ax)
            if item is None:  # gap between SVs and test images
                continue
            image, caption = item
            ax.imshow(image.permute(1, 2, 0).numpy(), interpolation='nearest')
            ax.set_xlabel(caption, fontsize=5.4, labelpad=1.5, color=BLACK)
        axes[r, 0].set_ylabel(f"{pair['pair'][0]} (+)\nvs {pair['pair'][1]} (−)", fontsize=6, rotation=0, ha='right',
                              va='center', labelpad=4)
    axes[0, 1].set_title('training support vectors closest to the boundary', fontsize=6.5, loc='left')
    axes[0, n_shown // 2 + 2].set_title('test images closest to the boundary (✗ = misclassified)', fontsize=6.5, loc='left')
    fig.subplots_adjust(wspace=0.08, hspace=0.62)
    save_figure(fig, 'q4_pairs')


def figure_q4_clusters():
    clustering = load_json('results/q4/cluster_selected.json')
    contingency = np.array(clustering['contingency'])  # K x 10
    share = contingency / contingency.sum(0, keepdims=True)  # P(cluster | class)
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.05), gridspec_kw={'width_ratios': [1.25, 1]})
    ax = axes[0]
    # clusters grouped by their main class
    order = np.argsort(contingency.argmax(1) * 100 - contingency.max(1) / contingency.sum(1))
    image = ax.imshow(share[order].T, aspect='auto', cmap='Blues', vmin=0, vmax=max(0.5, share.max()))
    # the counts of the contingency table in the cells
    for column, cluster in enumerate(order):
        for cls in range(10):
            ax.text(column, cls, contingency[cluster, cls], ha='center', va='center', fontsize=4.3,
                    color='white' if share[cluster, cls] > 0.3 else BLACK)
    ax.set_yticks(range(10), CLASSES)
    ax.set_xticks(range(len(order)), [str(o) for o in order], fontsize=5)
    ax.set_xlabel('test cluster id (grouped by dominant class)')
    ax.grid(False)
    colour_bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01)
    colour_bar.set_label('P(cluster | class)', fontsize=6)
    colour_bar.outline.set_visible(False)
    ax.set_title(f"(a) {clustering['selected']['method']} k={clustering['selected']['k']}: "
                 f"test ARI {clustering['test_ari']:.3f}, NMI {clustering['test_nmi']:.3f}")
    ax = axes[1]
    pairs = clustering['pairs']
    ax.scatter([p['cluster_tv'] for p in pairs], [p['svm_pair_acc'] for p in pairs], s=12, color=BLUE,
               edgecolor='white', lw=0.6)
    for p in pairs[:3]:
        ax.scatter(p['cluster_tv'], p['svm_pair_acc'], s=16, color=ORANGE, edgecolor='white', lw=0.6, zorder=3)
        ax.annotate(p['pair'], (p['cluster_tv'], p['svm_pair_acc']), fontsize=5.6, color=BLACK,
                    xytext=(4, -2), textcoords='offset points')
    ax.set_xlabel('clustering separation of the pair (TV distance)')
    ax.set_ylabel('SVM pairwise test accuracy')
    ax.set_title('(b) all 45 class pairs')
    fig.tight_layout(w_pad=1.0)
    save_figure(fig, 'q4_cluster')


def make_figures(config):
    plt.rcParams.update({
        'font.size': 7, 'axes.titlesize': 7.5, 'legend.fontsize': 6.3, 'xtick.labelsize': 6.3,
        'ytick.labelsize': 6.3, 'axes.grid': True, 'grid.color': LIGHT_GREY, 'grid.linewidth': 0.5,
        'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
        'lines.linewidth': 1.4, 'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'figure.dpi': 200})
    os.makedirs('figures', exist_ok=True)
    figure_q1a()
    figure_q1b()
    figure_q2()
    figure_q3_reconstructions()
    figure_q3_probes()
    figure_q4_sweep()
    figure_q4_pairs(config)
    figure_q4_clusters()


# =============================================================================
# Tables for the report (+ prints the other numbers I use in the text)
# =============================================================================
def pct(x):
    # 0.1234 -> '12.3'
    return f'{100 * x:.1f}'


def pct_pm(mean, std):
    return f'{pct(mean)}$\\pm${pct(std)}'


def bold(text, on=True):
    return f'\\textbf{{{text}}}' if on else text


def write_table(name, lines):
    with open(f'report/tables/{name}.tex', 'w') as f:
        f.write('\n'.join(lines) + '\n')


def first_epoch_reaching(history, key, level):
    for row in history:
        if row[key] >= level:
            return row['epoch']
    return None


def tables_q1():
    summary = load_json('results/q1a/summary.json')
    names = {'dense': 'Dense MLP', 'local': 'Local MLP', 'rand': 'Rand-sparse MLP'}
    first_layer = {'dense': 'dense $3072{\\to}512$', 'local': '$5{\\times}5{\\times}3$ window, 3/pixel',
                   'rand': '25 random pixels, 3/pixel'}
    rows = []
    for key in Q1A_MODELS:
        model, stats = summary[key], summary[key]['mean_std']
        sweep = '/'.join(pct(v) for v in model['lr_sweep_val'].values())  # val acc for each lr
        rows.append(f"{names[key]} & {first_layer[key]} & {model['params'] / 1e6:.3f}M & {sweep} & {model['lr']:g} & "
                    f"{pct_pm(*stats['train_acc'])} & {pct_pm(*stats['val_acc'])} & {pct_pm(*stats['test_acc'])} \\\\")
    write_table('q1a', [r'\begin{tabular}{@{}llrcccccc@{}}', r'\toprule',
                        r'Model & first layer & params & val @ LR $\{.5,1,2\}{\times}10^{-3}$ & LR & train & val & test \\',
                        r'\midrule', *rows, r'\bottomrule', r'\end{tabular}'])

    history = load_json('results/q1b/noise0.4.json')['hist']  # history[e] = epoch e
    peak = max(history, key=lambda row: row['val_acc'])
    half = first_epoch_reaching(history, 'fit_noisy', 0.5)
    ninety = first_epoch_reaching(history, 'fit_noisy', 0.9)
    epochs = {1, 2, 3, 8, 10, 20, 50, len(history) - 1, peak['epoch'], half, ninety}
    rows = []
    for e in sorted(e for e in epochs if e is not None and e < len(history)):
        row = history[e]
        star = r'$^\star$' if e == peak['epoch'] else ''
        rows.append(f"{e}{star} & {pct(row['fit_clean'])} & {pct(row['fit_noisy'])} & {pct(row['true_noisy'])} & "
                    f"{pct(row['val_acc'])} \\\\")
    write_table('q1b', [r'\begin{tabular}{@{}rcccc@{}}', r'\toprule',
                        r'epoch & fit correct & fit wrong & true class of & val \\',
                        r' & labels & labels & mislabelled & acc. \\', r'\midrule', *rows, r'\bottomrule',
                        r'\end{tabular}'])

    max_gap = max(abs(history[e]['true_noisy'] - history[e]['val_acc']) for e in range(1, peak['epoch'] + 1))
    examples = np.load('results/q1b/noise0.4_examples.npz')
    first_learned, is_wrong = examples['first_learned'], examples['is_wrong']

    def learned_by_peak(mask):
        # fitted for good by the val peak
        return ((first_learned[mask] >= 0) & (first_learned[mask] <= peak['epoch'])).mean()

    random_labels = load_json('results/q1b/noise1.0.json')['hist']
    print(f"Q1b: val peak ep {peak['epoch']} ({pct(peak['val_acc'])}), wrong labels 50% at ep {half}, 90% at ep {ninety}, "
          f"true-vs-val max diff up to the peak {pct(max_gap)}")
    print(f"Q1b: fitted for good by the peak: clean {pct(learned_by_peak(~is_wrong))} vs wrong "
          f"{pct(learned_by_peak(is_wrong))}, random labels 90% fit at ep {first_epoch_reaching(random_labels, 'fit_all', 0.9)}")


def tables_q2():
    summary = load_json('results/q2/summary.json')
    runs, cross = summary['runs'], summary['cross']
    rows = []
    for kind, name in [('cnn', 'CNN'), ('mlp', 'MLP')]:
        cells = []
        for c in Q2_CONDITIONS:
            run = runs[f'{kind}_{c}']
            # mean +- std if more than one seed
            cells.append(pct_pm(run['acc_mean'], run['acc_std']) if run['n_seeds'] > 1 else pct(run['acc_mean']))
        rows.append(f"{name} & " + ' & '.join(cells) + r' \\')
    for kind, name in [('cnn', 'CNN'), ('mlp', 'MLP')]:
        cells = ['--'] + [pct(cross[f'{kind}_clean_on_{c}']['acc']) for c in Q2_CONDITIONS[1:]]
        rows.append(f"{name}$_\\text{{clean}}$ & " + ' & '.join(cells) + r' \\')
    write_table('q2acc', [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
                          r'test (\%) & clean & perm. & patch & in-block \\', r'\midrule',
                          *rows[:2], r'\midrule', r'\multicolumn{5}{@{}l}{\emph{trained on clean, tested on condition:}} \\',
                          *rows[2:], r'\bottomrule', r'\end{tabular}'])

    entries = [('CNN', 'clean', runs['cnn_clean']['seeds'][0]), ('CNN', 'patch', runs['cnn_patch']['seeds'][0]),
               ('CNN', 'in-block', runs['cnn_block']['seeds'][0]),
               ('CNN$_\\text{clean}$', 'on patch', cross['cnn_clean_on_patch']),
               ('CNN$_\\text{clean}$', 'on in-block', cross['cnn_clean_on_block']),
               ('MLP', 'clean', runs['mlp_clean']['seeds'][0]), ('MLP', 'patch', runs['mlp_patch']['seeds'][0])]
    rows = [f"{name} & {condition} & {pct(stats['acc'])} & {stats['nll']:.2f} & {pct(stats['ece'])} & "
            f"{pct(stats['conf_correct'])} & {pct(stats['conf_wrong'])} & {pct(stats['wrong_over_90'])} \\\\"
            for name, condition, stats in entries]
    write_table('q2conf', [r'\begin{tabular}{@{}llcccccc@{}}', r'\toprule',
                           r'model & test cond. & acc & NLL & ECE & conf$_\checkmark$ & conf$_\times$ & err$_{>.9}$ \\',
                           r'\midrule', *rows, r'\bottomrule', r'\end{tabular}'])

    macs = {kind: summary['models'][kind]['macs'] for kind in ['cnn', 'mlp']}
    print(f"Q2: macs cnn {macs['cnn']:,} mlp {macs['mlp']:,} ratio {macs['cnn'] / macs['mlp']:.1f}")
    for key in ['mlp_clean', 'mlp_perm']:
        print(f"Q2: {key} val mean over seeds {pct(np.mean([s['val_acc'] for s in runs[key]['seeds']]))}")
    for c in Q2_CONDITIONS:
        cnn, mlp = runs[f'cnn_{c}']['acc_mean'], runs[f'mlp_{c}']['acc_mean']
        print(f"Q2: {c:5s} cnn-mlp {100 * (cnn - mlp):+.1f}, cnn cost {100 * (runs['cnn_clean']['acc_mean'] - cnn):.1f}, "
              f"mlp cost {100 * (runs['mlp_clean']['acc_mean'] - mlp):.1f}")
    clean, patch, block = (runs[f'cnn_{c}']['seeds'][0]['per_class'] for c in ['clean', 'patch', 'block'])
    print('Q2: per-class drop patch', {CLASSES[k]: pct(clean[k] - patch[k]) for k in range(10)})
    print('Q2: per-class drop block', {CLASSES[k]: pct(clean[k] - block[k]) for k in range(10)})
    for c in ['perm', 'patch']:
        predicted = cross[f'cnn_clean_on_{c}']['pred_hist']
        print(f"Q2: clean cnn on {c}: most predicted {CLASSES[int(np.argmax(predicted))]} "
              f"{pct(max(predicted) / sum(predicted))}%")


def tables_q3():
    selection = load_json('results/q3/selection.json')
    rows = []
    for ae in selection['table']:
        star = r'$^\star$' if ae['name'] == selection['selected'] else ''
        rows.append(f"AE-{ae['code_dim']}{star} & {ae['code_dim']} ({100 * ae['code_dim'] / 3072:.0f}\\%) & "
                    f"{ae['params']:,} & {1000 * ae['final_train_mse']:.2f} & {1000 * ae['val_mse']:.2f} & "
                    f"{ae['val_psnr']:.2f} \\\\")
    write_table('q3a', [r'\begin{tabular}{@{}lccccc@{}}', r'\toprule',
                        r'model & code dims & params & train & val & val PSNR \\',
                        r' & (\% of input) & & MSE$\times10^3$ & MSE$\times10^3$ & (dB) \\', r'\midrule', *rows,
                        r'\bottomrule', r'\end{tabular}'])
    print(f"Q3a: picked {selection['selected']}, test mse {1000 * selection['test_mse']:.2f}e-3 "
          f"({selection['test_psnr']:.2f} dB)")

    denoise = load_json('results/q3/denoise.json')
    rows = []
    for sigma, level in denoise['levels'].items():
        star = r'$^\star$' if float(sigma) == denoise['train_sigma'] else ''
        rows.append(f"{sigma}{star} & {pct(level['noisy']['acc'])} ({level['noisy']['psnr']:.1f}) & "
                    f"{pct(level['ae_on_noisy']['acc'])} ({level['ae_on_noisy']['psnr']:.1f}) & "
                    f"{pct(level['dae_on_noisy']['acc'])} ({level['dae_on_noisy']['psnr']:.1f}) & "
                    f"{level['recovered_fraction']:.2f} \\\\")
    write_table('q3b', [r'\begin{tabular}{@{}ccccc@{}}', r'\toprule',
                        r'$\sigma$ & noisy & clean-AE(noisy) & DAE(noisy) & recovered \\', r'\midrule', *rows,
                        r'\midrule',
                        f"0 & {pct(denoise['clean']['acc'])} & {pct(denoise['ae_on_clean']['acc'])} "
                        f"({denoise['ae_on_clean']['psnr']:.1f}) & {pct(denoise['dae_on_clean']['acc'])} "
                        f"({denoise['dae_on_clean']['psnr']:.1f}) & -- \\\\",
                        r'\bottomrule', r'\end{tabular}'])
    level = denoise['levels'][str(denoise['train_sigma'])]
    print('Q3b: per class noisy', [pct(v) for v in level['per_class_noisy']], 'dae', [pct(v) for v in level['per_class_dae']])
    print(f"Q3b: noisy conf {level['noisy']['conf_mean']:.2f} ece {level['noisy']['ece']:.2f}, "
          f"dae ece {level['dae_on_noisy']['ece']:.2f}")

    probe = load_json('results/q3/probe.json')
    names = {'ae4': 'AE-64', 'ae16': 'AE-256', 'ae64': 'AE-1024', 'dae': 'DAE-' + str(16 * selection['code_ch']),
             'random_enc': 'random enc.', 'pixels': 'raw pixels'}
    rows = []
    for row in probe['final']:
        if row['name'] == 'pixels':
            psnr_text = '$\\infty$'  # pixels reconstruct themselves
        elif row['test_psnr'] is None:
            psnr_text = '--'  # random encoder has no decoder
        else:
            psnr_text = f"{row['test_psnr']:.2f}"
        rows.append(f"{names[row['name']]} & {row['dims']} & {psnr_text} & {pct(row['linear']['val'])} & "
                    f"{pct(row['linear']['test'])} & {pct(row['knn']['test'])} \\\\")
    write_table('q3c', [r'\begin{tabular}{@{}lccccc@{}}', r'\toprule',
                        r'code & dims & PSNR & lin.~val & lin.~test & $k$NN test \\', r'\midrule',
                        *rows, r'\bottomrule', r'\end{tabular}'])
    snapshots = probe['snapshots']
    rho = spearmanr([s['val_psnr'] for s in snapshots], [s['val_linear'] for s in snapshots]).statistic
    print(f"Q3c: spearman psnr vs probe, all snapshots {rho:.2f}")
    for name in ['ae4', 'ae16', 'ae64']:
        own = [s for s in snapshots if s['name'] == name]
        rho = spearmanr([s['val_psnr'] for s in own], [s['val_linear'] for s in own]).statistic
        print(f"Q3c: spearman within {name} {rho:.2f}")


def tables_q4():
    svm_info = load_json('results/q4/svm_selected.json')
    rows = []
    for run in svm_info['sweep']:
        chosen = run['kernel'] == svm_info['kernel'] and run['C'] == svm_info['C']  # bold
        dagger = '' if run['fit_status'] == 0 else r'$^\dagger$'  # stopped at max_iter
        rows.append(f"{bold(run['kernel'], chosen)} & {run['C']:g} & {pct(run['train_acc'])} & "
                    f"{bold(pct(run['val_acc']), chosen)} & {pct(run['sv_frac'])} & {pct(run['bounded_frac'])} & "
                    f"{run['fit_sec']:.0f}{dagger} \\\\")
    write_table('q4a', [r'\begin{tabular}{@{}lcccccr@{}}', r'\toprule',
                        r'kernel & $C$ & train & val & SV \% & at bound & fit (s) \\', r'\midrule', *rows,
                        r'\bottomrule', r'\end{tabular}'])
    print(f"Q4a: {svm_info['representation']} ({svm_info['dims']}d), picked {svm_info['kernel']} C={svm_info['C']} "
          f"gamma={svm_info['gamma']:.2g}, val {pct(svm_info['val_acc'])} test {pct(svm_info['test_acc'])}")

    pair_results = load_json('results/q4/pairs.json')
    short_name = {'automobile': 'auto', 'airplane': 'plane'}
    pairs = pair_results['hard'] + [pair_results['easy']]  # easy pair last, with a dagger
    rows = []
    for k, pair in enumerate(pairs):
        name = '--'.join(short_name.get(c, c) for c in pair['pair'])
        if k == len(pairs) - 1:
            name += '$^\\dagger$'
        rows.append(f"{name} & {pair['confusions']} & {pct(pair['test_acc'])} & {pct(pair['sv_frac'])} & "
                    f"{pct(pair['bounded_frac_of_sv'])} & {pct(pair['err_inside_margin'])} & {pair['separation']:.2f} & "
                    f"{pct(pair['nn_same_class'])} \\\\")
    write_table('q4b', [r'\begin{tabular}{@{}lccccccc@{}}', r'\toprule',
                        r'pair & conf. & pair acc & SV \% & $\alpha{=}C$ & err in & sep. & NN \\',
                        r' & (test) & (test) & (train) & \% of SV & margin & ratio & same \\', r'\midrule', *rows,
                        r'\bottomrule', r'\end{tabular}'])
    for pair in pair_results['hard']:
        print(f"Q4b: {pair['pair']} pair train acc {pct(pair['train_acc'])}, "
              f"max diff to ovo scores {pair['max_abs_diff_vs_ovo']:.0e}")

    clustering = load_json('results/q4/cluster_selected.json')
    rows = []
    for run in sorted(clustering['sweep'], key=lambda r: (r['method'], r['k'])):
        chosen = run['method'] == clustering['selected']['method'] and run['k'] == clustering['selected']['k']
        rows.append(f"{bold(run['method'], chosen)} & {run['k']} & {bold(format(run['val_ari'], '.3f'), chosen)} & "
                    f"{run['val_nmi']:.3f} & {run['val_silhouette']:.3f} \\\\")
    write_table('q4c', [r'\begin{tabular}{@{}lcccc@{}}', r'\toprule',
                        r'method & $k$ & val ARI & val NMI & val silh. \\', r'\midrule', *rows, r'\bottomrule',
                        r'\end{tabular}'])
    print(f"Q4c: test ARI {clustering['test_ari']:.3f} NMI {clustering['test_nmi']:.3f}")
    for pair in clustering['pairs'][:3]:
        print(f"Q4c: {pair['pair']} svm {pct(pair['svm_pair_acc'])} tv {pair['cluster_tv']:.2f} "
              f"pair ari {pair['pair_ari']:.3f}")
    rho = spearmanr([p['svm_pair_acc'] for p in clustering['pairs']], [p['cluster_tv'] for p in clustering['pairs']]).statistic
    hardest = min(clustering['pairs'], key=lambda p: p['svm_pair_acc'])
    most_separated = max(clustering['pairs'], key=lambda p: p['cluster_tv'])
    print(f"Q4c: spearman over pairs {rho:.2f}; hardest for svm {hardest['pair']} ({pct(hardest['svm_pair_acc'])}, tv "
          f"{hardest['cluster_tv']:.2f}); best separated by clusters {most_separated['pair']} "
          f"({pct(most_separated['svm_pair_acc'])}, tv {most_separated['cluster_tv']:.2f})")


def make_tables():
    os.makedirs('report/tables', exist_ok=True)
    tables_q1()
    tables_q2()
    tables_q3()
    tables_q4()


# =============================================================================
def run_step(step, config):
    if step == 'split':
        make_split(config)
    elif step == 'q1a':
        q1a_mlps(config)
    elif step == 'q1a_test':
        q1a_mlps(config, test=True)
    elif step == 'q1b':
        q1b_memorisation(config)
    elif step == 'q2':
        q2_cnn_vs_mlp(config)
    elif step == 'q2_test':
        q2_cnn_vs_mlp(config, test=True)
    elif step == 'q3a':
        q3a_autoencoders(config)
    elif step == 'q3b':
        q3b_denoising(config)
    elif step == 'q3c':
        q3c_probes(config)
    elif step == 'q4a':
        q4a_svm_sweep(config)
    elif step == 'q4b':
        q4b_hard_pairs(config)
    elif step == 'q4c':
        q4c_clustering(config)
    elif step == 'figures':
        make_figures(config)
    elif step == 'tables':
        make_tables()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('steps', nargs='*', help='steps to run (default: all): ' + ' '.join(STEPS))
    args = parser.parse_args()
    for step in args.steps:
        if step not in STEPS:
            parser.error(f'unknown step {step}')
    config = load_config()
    # always in this order, Q3 needs the Q2 CNN and Q4 needs the Q3 encoders
    for step in STEPS:
        if args.steps and step not in args.steps:
            continue
        print(f'\n===== {step} =====', flush=True)
        run_step(step, config)


if __name__ == '__main__':
    main()
