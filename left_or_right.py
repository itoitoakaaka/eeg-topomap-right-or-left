"""Classify left- vs right-hand motor imagery from PhysioNet EEGBCI data.

This is a compact, reproducible demonstration using MNE-Python and scikit-learn.
Features are band-power estimates (8-30 Hz) computed per epoch and channel.
"""

import numpy as np
import mne
from mne.datasets import eegbci
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SUBJECT = 7
RUNS = [4, 8, 12]  # imagined left/right fist movements
FMIN, FMAX = 8.0, 30.0


def load_epochs(subject=SUBJECT, runs=RUNS):
    files = eegbci.load_data(subject, runs)
    raws = [mne.io.read_raw_edf(path, preload=True, verbose=False) for path in files]
    raw = mne.concatenate_raws(raws)

    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="ignore")
    raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)

    events, event_dict = mne.events_from_annotations(raw, verbose=False)
    wanted = {label: event_dict[label] for label in ("T1", "T2") if label in event_dict}
    if len(wanted) != 2:
        raise RuntimeError(f"Expected T1/T2 annotations, found: {event_dict}")

    epochs = mne.Epochs(
        raw,
        events,
        event_id=wanted,
        tmin=0.0,
        tmax=4.0,
        baseline=None,
        preload=True,
        picks="eeg",
        reject_by_annotation=True,
        verbose=False,
    )
    return epochs


def make_features(epochs):
    spectrum = epochs.compute_psd(
        method="welch",
        fmin=FMIN,
        fmax=FMAX,
        n_fft=256,
        verbose=False,
    )
    psd = spectrum.get_data()  # epochs x channels x frequencies
    x = np.log10(psd.mean(axis=-1) + np.finfo(float).eps)

    event_codes = epochs.events[:, -1]
    t1_code = epochs.event_id["T1"]
    y = (event_codes != t1_code).astype(int)  # T1=0, T2=1
    return x, y


def main():
    epochs = load_epochs()
    x, y = make_features(epochs)

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy")

    print(f"Epochs: {len(y)}")
    print(f"Features: {x.shape[1]} channels")
    print(f"5-fold CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
    print(f"Chance level: {max(np.mean(y == 0), np.mean(y == 1)):.3f}")


if __name__ == "__main__":
    main()
