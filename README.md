# ML Assignment 3: MLPs, CNNs, autoencoders, SVMs and clustering on CIFAR-10

Swayam Sahu, M26MAC010. The split seed is 26010 (digits of the roll number).

## Setup

```bash
conda env create -f environment.yml
conda activate ml-a3
# or: pip install -r requirements.txt
```

The python version of CIFAR-10 has to be in `data/cifar-10-batches-py/`:

```bash
mkdir -p data && cd data
curl -L -O https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar xzf cifar-10-python.tar.gz && cd ..
```

torchvision checks the md5 of the batches, so the indices in the split file point to the same images
on every machine.

## Running

All the code is in `assignment3.py`:

```bash
python assignment3.py               # everything, in order
python assignment3.py q2 q2_test    # only some steps
cd report && latexmk -pdf main.tex
```

The steps are `split`, `q1a`, `q1a_test`, `q1b`, `q2`, `q2_test`, `q3a`, `q3b`, `q3c`, `q4a`, `q4b`, `q4c`,
`figures` and `tables`. They always run in this order, because Q3 needs the Q2 CNN and Q4 needs the Q3
encoders. The `*_test` steps are the only ones that use the test set in Q1 and Q2.

Settings are in `configs/`. Training runs that already have a json in `results/` are skipped, so it can
just be started again if it stops.

I ran everything on a MacBook Pro (Apple Silicon, CPU only) with one thread (`threads: 1` in
`configs/common.yaml`). The full run took about 3 hours. With a different number of threads or on other
hardware the numbers can be slightly different because of floating point.

## Files

- `assignment3.py`: all the code (data, models, training, the four questions, figures and tables)
- `configs/`: settings. `q1.yaml` and `q2.yaml` also contain the Q2 fairness criterion and what I expected
  before running the experiments
- `splits/`: the 45k/5k split and the 10k subset used in Q4
- `results/`: json per run with the full history, and summary files
- `logs/`: training logs, and `full_run.log` with everything the final run printed
- `checkpoints/` is not in the repo (too big), the code creates it again

## Code

Every question has its own section in `assignment3.py`. All classifiers in Q1(a) and Q2 are trained with
`train_model()`, which keeps the best val epoch, and the autoencoders with `train_autoencoder()`. Q4 uses
the DAE codes from `load_q4_features()`. The test set is only used for the final numbers (`q1a_test`,
`q2_test`, and in Q3/Q4 after everything was picked on val).

## Results (test set)

- Q1(a): dense MLP 56.7, local MLP 65.3, random sparse MLP 58.8 (3 seeds each)
- Q1(b): with 40% wrong labels, val accuracy is best at epoch 5 (39.7), then the wrong labels get
  memorised (90% by epoch 21) and val goes down to 29.2
- Q2: CNN 80.2 vs MLP 56.7. Pixel permutation: CNN 51.8, MLP 56.6. Patch shuffle: 63.3 vs 38.2.
  In-block shuffle: 72.1 vs 58.4
- Q3: val PSNR 21.1 / 25.7 / 26.5 dB for codes of size 64 / 256 / 1024. At sigma 0.2 the CNN goes from
  20.2 (noisy) to 54.7 with the DAE
- Q4: RBF SVM (C=10) on the DAE code 53.4. k-means with k=10: ARI 0.060, NMI 0.112

## Reused parts

| what | from | used in |
|---|---|---|
| split, normalisation, training settings | setup | everything |
| dense MLP and its runs | Q1(a) | Q1(b), Q2 |
| CNN trained on clean images | Q2(a) | Q3(b) |
| AE chosen on val (AE-1024) | Q3(a) | Q3(b), Q3(c) |
| DAE code | Q3(c) | Q4 |

## Notes

- The best lr for the CNN is the largest value in the grid. I kept the same grid for both models.
- The linear SVMs with C >= 1 stop at the libsvm iteration limit (`fit_status = 1`), this is marked
  in the report.
