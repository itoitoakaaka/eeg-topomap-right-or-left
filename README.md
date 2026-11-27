# EEG motor-imagery decoding and topography

**Research question:** How does the amount of training data influence within-participant decoding of left- versus right-hand motor imagery from EEG spectral features?

This methodological demonstration uses actual public EEG recordings, not synthetic signals or data from my doctoral experiments.

## Data and methods

- [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/), participant S007, runs 4, 8 and 12.
- 45 epochs (23 left-hand, 22 right-hand); 0–4 s after cue onset, 64 EEG channels.
- Preprocessing: 1–40 Hz filtering; Welch PSD, 256-sample FFT, 128-sample overlap; mean 8–30 Hz channel-wise log power.
- Decoder: logistic regression with standardization fitted on training data only.
- Learning curve: 40 stratified 75/25 train/test splits; class-stratified subsets of each training pool; the test set is held fixed across training sizes within each split.

## Results

![Within-subject EEG learning curve](results/s007_learning_curve.svg)

[Recorded numerical results (CSV)](results/s007_learning_curve.csv)

| Evaluation | Mean accuracy |
|---|---:|
| Stratified 5-fold trial-level CV | 75.6% |
| Leave-one-run-out CV | 71.1% |

The supplied public EDF files were analyzed twice with the same evaluation settings; the numerical results agreed. The learning curve ranges from 60.6% at 8 training epochs to 78.5% at 33. Error bars are standard deviations across the 40 splits, not confidence intervals. The 50% line is a reference for balanced binary classification.

## Reproduction

```bash
python -m pip install "mne>=1.6" numpy pandas matplotlib scikit-learn
python reproduce_s007.py --output output
```

To use local EDF files instead of downloading:

```bash
python reproduce_s007.py --data-dir /path/to/edf --output output
```

Expected files: `s007_learning_curve.csv`, `s007_learning_curve.png`, and `s007_topomap.png`. The script reproduces the analysis settings of the recorded results; exact numeric reproducibility across software versions is not guaranteed. The older `left_or_right.py` and `topomap.py` are separate minimal examples with different preprocessing settings. The previously committed `topomap_result.png` was an empty plot and should not be used as a result.

## Limitations

This is a single-participant exploratory analysis. Repeated trial splits may share observations and runs, and do not establish generalization to unseen participants. The run-held-out evaluation is still within the same participant. The descriptive scalp maps do not establish statistically significant condition differences or cortical sources. No universal scaling law, clinical inference, or superiority of the decoder is claimed.

Data attribution: Schalk et al., EEG Motor Movement/Imagery Dataset, PhysioNet. Consult the original dataset page for its citation and license.
