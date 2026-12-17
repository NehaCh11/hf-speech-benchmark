# How Well Does Voice-Based Heart Failure Assessment Work Under Data Scarcity?

Code for the Voice_HF experiment reported in "How Well Does Voice-Based Heart
Failure Assessment Work Under Data Scarcity? Benchmarking Deep and Classical
Models, Acoustic Feature Sets and Augmentation", Speech Communication
(submitted), 2026.

The study asks whether paired admission and discharge voice recordings from
heart failure patients can be told apart from openSMILE acoustic features, and
compares three sequence architectures against classical baselines on a
speaker-independent protocol. The short answer is that at 108 patients the
leading classical and deep models cannot be separated, and that no feature-level
augmentation method helps consistently.

Two choices in the protocol are worth stating up front, because they are why
these estimates may be more conservative than some reported on similar data:

- **Splits are grouped by patient.** Each patient contributes an admission and a
  discharge recording. Any split that is not grouped can put one in training
  and the other in test.
- **Early stopping uses an inner split of the training patients**, never the
  outer test fold. Stopping on the fold you then report selects a checkpoint
  using the data the result is measured on.

## What is here

| Script | Produces |
| --- | --- |
| `run_benchmark.py` | Table 2 (classification, DeLong tests, BH q-values), Table A.1 (feature sets across six architectures), and the pooled out-of-fold predictions |
| `run_augmentation.py` | Table 3 (eight augmentation settings across eleven architectures) |
| `make_figures.py` | Figures 2 to 4 (ROC curves, confusion matrices, per-fold metrics) |

The `voicehf/` package holds the shared pieces: data loading, the architectures,
the cross-validation engine, the classical baselines, the augmenters, and the
statistical tests.

In Table A.1 the Difference column is computed before rounding, so a row can
read 0.001 away from subtracting the two columns as they are printed. CNN, at
0.590 and 0.544, shows +0.047.

## Setup

```bash
git clone https://github.com/NehaCh11/hf-speech-benchmark.git
cd hf-speech-benchmark
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then get the data. Voice_HF is not redistributed here. Download it from
[panyue1998/Voice_HF](https://github.com/panyue1998/Voice_HF) and put the
openSMILE feature tables in `data/`, as described in
[`data/README.md`](data/README.md). Check it loaded with:

```bash
python -m voicehf.data
```

which should print 216 rows from 108 patients for both feature sets.

## Reproducing the paper

```bash
# Table 2, Table A.1, and the out-of-fold predictions
python run_benchmark.py

# Figures 2 to 4 (needs run_benchmark.py first)
python make_figures.py

# Table 3
python run_augmentation.py
```

Results are written to `results/`, figures to `results/figures/`.

Both drivers take `--smoke` to run 12 epochs instead of 150, which is useful for
checking the setup end to end in a few minutes. Smoke results are not the
paper's numbers.

`run_augmentation.py` is the long one: eleven architectures, eight settings, two
feature sets, five folds. It appends to `results/augmentation_all.csv` as it
goes and skips cells already present, so it can be interrupted and restarted.
Pass `--architectures BiLSTM Transformer Hybrid` for just the three named rows
of Table 3.

### Runtimes

Measured on four CPU cores, no GPU:

| Script | Time |
| --- | --- |
| `run_benchmark.py` | 7 minutes |
| `make_figures.py` | under a minute |
| `run_augmentation.py --architectures BiLSTM Transformer Hybrid` | 50 minutes |
| `run_augmentation.py` (all eleven) | 3 hours 40 minutes |

The cost is uneven. FT-Transformer alone is about a third of the full sweep and
AutoInt another seventh, while SNN finishes all sixteen of its cells in under
four minutes. Augmented settings cost roughly twice their no-augmentation
counterpart, because `expand_factor = 2.0` doubles the training split. The
diffusion model is fitted once per fold and reused across architectures, which
costs about two minutes on whichever architecture runs first.

## Protocol

| | |
| --- | --- |
| Outer CV | `GroupKFold(5)`, grouped by patient id |
| Inner split | `GroupShuffleSplit`, 20% of training patients, for early stopping |
| Features | eGeMAPSv02 (88, used raw), ComParE_2016 (6373, PCA to 128 inside each fold) |
| Preprocessing | `StandardScaler` and PCA fit on the inner training patients only |
| Optimiser | Adam, weight decay 1e-4, gradient clipping at 1.0 |
| Schedule | up to 150 epochs, `ReduceLROnPlateau(patience=7, factor=0.5)`, early stopping patience 15, best state restored |
| Batch size | 16 |
| Seed | 42 |
| Threshold | 0.5 for accuracy, F1, precision and recall |

Dropped from the design matrix: `id`, `sex` and `age`.

`voicehf.crossval.assert_speaker_independent` is called by both drivers before
any training and raises if a patient appears on both sides of any fold.

### A note on the class balance

Because each patient contributes exactly one admission and one discharge
recording, and splits are grouped by patient, every training fold is balanced by
construction. Balancing-only augmentation is therefore a no-op here and adds no
synthetic rows at all. This is why the augmentation experiment uses
`expand_factor = 2.0`, which grows an already balanced split, rather than asking
the augmenter only to even out the classes.

### Reproducibility

Deep model results are seeded per fold, immediately before the model is built,
rather than once at import. Seeding only at import makes weight initialisation
depend on how many random draws earlier models in the same process happened to
consume, so results then shift when the set of models being run changes. With
per-fold seeding, running one architecture on its own gives the same numbers as
running it inside the full sweep.

Exact reproduction needs the pinned versions in `requirements.txt`. scikit-learn
and PyTorch both change random streams between releases.

#### The SMOTE column of Table 3 does not reproduce exactly

Every other cell of Table 3 reproduces to within 0.001 on a later re-run. The
SMOTE cells do not, and can move by up to about 0.02 each.

The cause is not randomness in the augmenter, which is seeded like the rest.
Reducing ComParE_2016 with PCA involves a randomized SVD whose floating-point
reduction order depends on how many BLAS threads are available, so the reduced
features differ in their last bits between runs. Every augmenter except
SMOTE is a smooth elementwise transform, where a last-bit change stays a
last-bit change. SMOTE instead makes a discrete choice: it interpolates towards
a nearest neighbour. A last-bit change can flip which neighbour is nearest,
which produces genuinely different synthetic rows and a visibly different
score.

Values published in the paper against a later re-run:

| Row | Published | Re-run |
| --- | --- | --- |
| BiLSTM | 0.601 | 0.586 |
| Transformer | 0.631 | 0.620 |
| Mean of 11 architectures | 0.609 | 0.600 |

The conclusions are unchanged. On the re-run the largest mean change against no
augmentation is +0.006 rather than +0.010, and no method improves AUC
consistently across architectures, which is what the paper reports. Only the
ranking within a set of differences this small is affected. Pinning
`OMP_NUM_THREADS` keeps repeated runs in one environment consistent with each
other, but will not recover the values from an environment that differed.

## Citation

```bibtex
@article{chaudhary2026hfbenchmark,
  title   = {How Well Does Voice-Based Heart Failure Assessment Work Under
             Data Scarcity? Benchmarking Deep and Classical Models, Acoustic
             Feature Sets and Augmentation},
  author  = {Chaudhary, Neha and Iqbal, Uzair and Azzuhri, Saaidal Razalli
             and Tieng, Francis Yew Fu and Ishtiaq, Uzair},
  journal = {Speech Communication},
  note    = {Submitted},
  year    = {2026}
}
```

Voice_HF should be cited separately, following the instructions in
[its repository](https://github.com/panyue1998/Voice_HF).

## License

MIT, see [LICENSE](LICENSE). The license covers this code only, not the Voice_HF
corpus, which has its own terms.
