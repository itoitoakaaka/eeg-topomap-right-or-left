# eeg-topomap-right-or-left

Reproducible EEG motor-imagery analysis using the PhysioNet EEG Motor Movement/Imagery Dataset, MNE-Python, and scikit-learn.

## What this project demonstrates

- EEG preprocessing with MNE-Python
- Epoch extraction for imagined left/right fist movements
- 8-30 Hz sensorimotor-rhythm feature extraction
- Leakage-safe classification with a scikit-learn `Pipeline`
- 5-fold stratified cross-validation
- EEG topographic visualization for the two imagery conditions

## Scripts

### `left_or_right.py`
Loads imagined left/right fist runs (4, 8, 12), computes per-epoch 8-30 Hz band-power features, and evaluates a logistic-regression classifier with stratified cross-validation.

### `topomap.py`
Computes mean 8-30 Hz power for the T1 and T2 motor-imagery conditions and saves two comparable scalp topographies.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python left_or_right.py
python topomap.py
```

The scripts download the public PhysioNet EEGBCI dataset automatically through MNE.

## Output

- Console output: cross-validated classification accuracy and chance level
- `topomap_result.png`: condition-specific sensorimotor-rhythm topographies

## Notes

This repository is intended as a compact demonstration of an EEG analysis workflow rather than a claim of state-of-the-art decoding performance.
