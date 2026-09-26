"""Visualize sensorimotor-rhythm topographies for left/right motor imagery."""

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci


SUBJECT = 7
RUNS = [4, 8, 12]
FMIN, FMAX = 8.0, 30.0


def load_epochs():
    files = eegbci.load_data(SUBJECT, RUNS)
    raws = [mne.io.read_raw_edf(path, preload=True, verbose=False) for path in files]
    raw = mne.concatenate_raws(raws)

    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="ignore")
    raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)

    events, event_dict = mne.events_from_annotations(raw, verbose=False)
    wanted = {label: event_dict[label] for label in ("T1", "T2") if label in event_dict}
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


def condition_power(epochs, condition):
    spectrum = epochs[condition].compute_psd(
        method="welch",
        fmin=FMIN,
        fmax=FMAX,
        n_fft=256,
        verbose=False,
    )
    psd = spectrum.get_data()  # epochs x channels x frequencies
    return 10.0 * np.log10(psd.mean(axis=(0, 2)) + np.finfo(float).eps)


def main():
    epochs = load_epochs()
    powers = {
        "T1": condition_power(epochs, "T1"),
        "T2": condition_power(epochs, "T2"),
    }

    all_values = np.concatenate(list(powers.values()))
    vlim = (float(np.min(all_values)), float(np.max(all_values)))

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, condition in zip(axes, ("T1", "T2")):
        image, _ = mne.viz.plot_topomap(
            powers[condition],
            epochs.info,
            axes=ax,
            show=False,
            vlim=vlim,
            cmap="RdBu_r",
        )
        ax.set_title(f"{condition} motor imagery (8-30 Hz)")

    fig.colorbar(image, ax=axes, shrink=0.75, label="Band power (dB)")
    fig.suptitle("PhysioNet EEGBCI: sensorimotor-rhythm topographies")
    fig.subplots_adjust(wspace=0.25, top=0.80, right=0.88)
    fig.savefig("topomap_result.png", dpi=200, bbox_inches="tight")
    print("Saved topomap_result.png")


if __name__ == "__main__":
    main()
