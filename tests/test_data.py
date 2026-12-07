import numpy as np
import pytest

from neurodx.agents.data_agent import DataAgent
from neurodx.config import CHBMIT_CHANNELS, PreprocessConfig
from neurodx.data.chbmit import parse_summary
from neurodx.data.recording import EEGRecording, load_npz, normalize_channel_name, save_npz
from neurodx.features import PER_CHANNEL, extract_features

SUMMARY = """
File Name: chb01_03.edf
File Start Time: 13:43:04
Number of Seizures in File: 1
Seizure Start Time: 2996 seconds
Seizure End Time: 3036 seconds

File Name: chb01_04.edf
Number of Seizures in File: 0

File Name: chb06_01.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 1724 seconds
Seizure 1 End Time: 1738 seconds
Seizure 2 Start Time: 7461 seconds
Seizure 2 End Time: 7476 seconds
"""


def test_parse_summary_handles_both_formats():
    out = parse_summary(SUMMARY)
    assert out["chb01_03.edf"] == [(2996.0, 3036.0)]
    assert out["chb01_04.edf"] == []
    assert out["chb06_01.edf"] == [(1724.0, 1738.0), (7461.0, 7476.0)]


@pytest.mark.parametrize("raw,expected", [
    ("EEG Fp1-F7", "FP1-F7"), ("T8-P8-0", "T8-P8"), (" cz-pz ", "CZ-PZ")])
def test_normalize_channel_name(raw, expected):
    assert normalize_channel_name(raw) == expected


def test_segments_shape_and_labels(recording):
    seg = DataAgent().run(recording)
    cfg = PreprocessConfig()
    assert seg.X.shape[1:] == (len(CHBMIT_CHANNELS), int(cfg.window_sec * cfg.target_sfreq))
    assert seg.y.sum() > 0 and seg.good.all()
    on, off = recording.seizures[0]
    pos_starts = seg.starts[seg.y == 1]
    assert pos_starts.min() >= on - cfg.window_sec and pos_starts.max() <= off
    # seizure windows are clearly larger in amplitude after normalisation
    assert np.abs(seg.X[seg.y == 1]).mean() > 2 * np.abs(seg.X[seg.y == 0]).mean()


def test_filter_removes_line_noise_and_drift():
    sf, n = 256.0, 256 * 30
    t = np.arange(n) / sf
    x = np.vstack([50 * np.sin(2 * np.pi * 60 * t) + 100 * np.sin(2 * np.pi * 0.1 * t)
                   + np.sin(2 * np.pi * 10 * t)] * 2)
    y = DataAgent().filter(x, sf)
    mid = y[:, 1000:-1000]
    assert mid.std() < 1.5  # only the 10 Hz component (std ~0.7) survives


def test_missing_channels_zero_filled_and_resampled():
    rng = np.random.default_rng(0)
    names = CHBMIT_CHANNELS[:10]
    rec = EEGRecording(rng.standard_normal((10, 512 * 20)) * 20, 512.0, names)
    seg = DataAgent().run(rec)
    assert seg.missing_channels == CHBMIT_CHANNELS[10:]
    assert seg.sfreq == 256.0 and seg.X.shape[2] == 1024
    assert np.allclose(seg.X[:, 10:], 0)


def test_unrecognised_montage_raises():
    rec = EEGRecording(np.zeros((2, 256 * 10)), 256.0, ["A1", "A2"])
    with pytest.raises(ValueError, match="None of the expected channels"):
        DataAgent().run(rec)


def test_npz_roundtrip(tmp_path, recording):
    p = save_npz(recording, tmp_path / "r.npz")
    back = load_npz(p)
    assert back.ch_names == recording.ch_names
    assert back.seizures == recording.seizures
    np.testing.assert_allclose(back.data, recording.data)


def test_features_shape(dataset):
    F = extract_features(dataset.X[:5], 256.0)
    assert F.shape == (5, len(CHBMIT_CHANNELS) * len(PER_CHANNEL))
    assert np.isfinite(F).all()


def test_phase_labels():
    starts = np.arange(0, 100, 2.0)
    ictal = DataAgent.label(starts, 4.0, [(60.0, 70.0)])
    phase = DataAgent.phase_labels(starts, 4.0, [(60.0, 70.0)], preictal_sec=20.0, ictal=ictal)
    assert set(phase[(starts + 4 <= 60) & (starts + 4 > 40)]) == {1}
    assert set(phase[ictal == 1]) == {2}
    assert phase[0] == 0 and phase[-1] == 0


def test_lazy_edf_and_bad_file_skipped(tmp_path):
    pytest.importorskip("edfio")
    import mne

    from neurodx.data.chbmit import load_chbmit
    from neurodx.data.synthetic import make_synthetic_recording

    pdir = tmp_path / "chb99"
    pdir.mkdir()
    rec = make_synthetic_recording(duration_sec=60, n_seizures=0, seed=1)
    raw = mne.io.RawArray(rec.data.astype(float) * 1e-6, mne.create_info(rec.ch_names, 256.0, "eeg"),
                          verbose="ERROR")
    mne.export.export_raw(pdir / "chb99_01.edf", raw, overwrite=True, verbose="ERROR")
    (pdir / "chb99_02.edf").write_text("<Error>NoSuchKey</Error>")          # failed download
    (pdir / "chb99-summary.txt").write_text(
        "File Name: chb99_01.edf\nNumber of Seizures in File: 1\nSeizure Start Time: 10 seconds\n"
        "Seizure End Time: 20 seconds\n\nFile Name: chb99_02.edf\nNumber of Seizures in File: 0\n")
    [lazy] = list(load_chbmit(tmp_path, lazy=True))                         # bad file skipped
    assert lazy.seizures == [(10.0, 20.0)] and lazy.duration == pytest.approx(60, abs=1)
    assert lazy.meta["patient_id"] == "chb99" and lazy.ch_names[0] == "FP1-F7"
    seg = DataAgent().run(lazy)                                             # reads from disk on demand
    assert seg.y.sum() > 0
