"""Reproduce the S007 within-subject EEG decoding example from public EDF files."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RUNS = (4, 8, 12)

def load_epochs(data_dir=None):
    files = ([Path(data_dir) / f"S007R{r:02d}.edf" for r in RUNS]
             if data_dir is not None else mne.datasets.eegbci.load_data(7, list(RUNS)))
    batches, groups = [], []
    for run, filename in zip(RUNS, files):
        raw = mne.io.read_raw_edf(filename, preload=True, verbose="ERROR")
        mne.datasets.eegbci.standardize(raw)
        raw.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="ignore")
        raw.filter(1., 40., verbose="ERROR")
        events, event_dict = mne.events_from_annotations(raw, verbose="ERROR")
        epochs = mne.Epochs(raw, events, event_id={k: event_dict[k] for k in ("T1", "T2")},
                            tmin=0, tmax=4, baseline=None, preload=True, picks="eeg",
                            reject_by_annotation=True, verbose="ERROR")
        batches.append(epochs)
        groups.extend([run] * len(epochs))
    epochs = mne.concatenate_epochs(batches, verbose="ERROR")
    y = (epochs.events[:, -1] == epochs.event_id["T2"]).astype(int)
    psd = epochs.compute_psd(method="welch", fmin=8, fmax=30, n_fft=256,
                             n_overlap=128, verbose="ERROR").get_data()
    x = 10 * np.log10(psd.mean(axis=-1) + np.finfo(float).eps)
    return epochs, x, y, np.asarray(groups)

def model():
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=3000, solver="liblinear"))])

def learning_curve(x, y):
    splits = StratifiedShuffleSplit(n_splits=40, test_size=.25, random_state=42)
    records = []
    for rep, (pool, test) in enumerate(splits.split(x, y)):
        for frac in (.25, .4, .55, .7, .85, 1.):
            n = max(4, int(round(len(pool) * frac)))
            rng = np.random.default_rng(24680 + rep * 100 + int(frac * 100))
            selected = []
            for cls in (0, 1):
                ix = pool[y[pool] == cls]
                take = min(len(ix), max(2, int(round(n * len(ix) / len(pool)))))
                selected.extend(rng.choice(ix, size=take, replace=False))
            selected = np.array(selected)
            fitted = model().fit(x[selected], y[selected])
            records.append(dict(repeat=rep, train_fraction=frac, n_train=len(selected),
                                accuracy=accuracy_score(y[test], fitted.predict(x[test]))))
    return pd.DataFrame(records).groupby("train_fraction").agg(
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        n_train=("n_train", "mean")).reset_index()

def save_topomap(epochs, x, y, out):
    left, right = x[y == 0].mean(axis=0), x[y == 1].mean(axis=0)
    diff = right - left
    lo, hi = np.percentile(np.r_[left, right], [3, 97])
    lim = max(.5, np.max(np.abs(diff)))
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, values, title in zip(axes, (left, right, diff),
                                 ("Left-hand imagery", "Right-hand imagery", "Right minus left")):
        vlim = (lo, hi) if ax is not axes[2] else (-lim, lim)
        im, _ = mne.viz.plot_topomap(values, epochs.info, axes=ax, show=False,
                                    cmap="viridis" if ax is not axes[2] else "RdBu_r",
                                    vlim=vlim, contours=0, sensors=False)
        ax.set_title(title)
        if ax is axes[1]:
            fig.colorbar(im, ax=list(axes[:2]), orientation="horizontal", shrink=.65,
                         label="Mean log band power (dB)")
        if ax is axes[2]:
            fig.colorbar(im, ax=ax, orientation="horizontal", shrink=.8, label="Difference (dB)")
    fig.suptitle("PhysioNet S007 | 8–30 Hz | Descriptive within-subject maps")
    fig.savefig(out / "s007_topomap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory with S007R04/08/12.edf; otherwise download via MNE")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    epochs, x, y, groups = load_epochs(args.data_dir)
    curve = learning_curve(x, y)
    curve.to_csv(args.output / "s007_learning_curve.csv", index=False)
    for name, splitter in (("5-fold trial CV", StratifiedKFold(5, shuffle=True, random_state=42)),
                           ("Leave-one-run-out", LeaveOneGroupOut())):
        scores = [accuracy_score(y[te], model().fit(x[tr], y[tr]).predict(x[te]))
                  for tr, te in splitter.split(x, y, groups)]
        print(name, scores, "Mean:", np.mean(scores))
    print("Epochs:", len(y), "Class counts:", np.bincount(y))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.errorbar(curve.n_train, curve.accuracy_mean, yerr=curve.accuracy_sd, fmt="o-",
                capsize=3, label="Mean ± SD")
    ax.axhline(.5, linestyle="--", color="gray", label="50% reference")
    ax.set(xlabel="Number of training epochs", ylabel="Classification accuracy", ylim=(0, 1),
           title="Motor-imagery EEG decoding | S007")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.output / "s007_learning_curve.png", dpi=200)
    plt.close(fig)
    save_topomap(epochs, x, y, args.output)

if __name__ == "__main__":
    main()
