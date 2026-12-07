"""In-memory EEG recording + file loaders (EDF via MNE, NPZ)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class EEGRecording:
    """Multichannel EEG in microvolts, shape (n_channels, n_samples)."""

    data: np.ndarray
    sfreq: float
    ch_names: List[str]
    seizures: List[Tuple[float, float]] = field(default_factory=list)  # (start_s, end_s)
    recording_id: str = "recording"
    meta: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.data = np.asarray(self.data, dtype=np.float32)
        if self.data.ndim != 2:
            raise ValueError(f"EEG data must be 2-D (channels, samples); got {self.data.shape}")
        if len(self.ch_names) != self.data.shape[0]:
            raise ValueError(
                f"{len(self.ch_names)} channel names for {self.data.shape[0]} channels"
            )
        if self.sfreq <= 0:
            raise ValueError("sfreq must be positive")

    @property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @property
    def duration(self) -> float:
        return self.data.shape[1] / self.sfreq


def normalize_channel_name(name: str) -> str:
    """'EEG Fp1-F7' / 'T8-P8-0' -> 'FP1-F7' / 'T8-P8'."""
    n = name.upper().strip()
    n = re.sub(r"^EEG\s+", "", n)
    n = re.sub(r"-\d+$", "", n)  # MNE de-duplication suffix
    n = n.replace(" ", "")
    return n


def load_edf(path: Path, seizures: Optional[Sequence[Tuple[float, float]]] = None) -> EEGRecording:
    import mne

    raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
    data = raw.get_data() * 1e6  # V -> µV
    names = [normalize_channel_name(c) for c in raw.ch_names]
    return EEGRecording(
        data=data,
        sfreq=float(raw.info["sfreq"]),
        ch_names=names,
        seizures=list(seizures or []),
        recording_id=Path(path).stem,
        meta={"source": "edf", "path": str(path)},
    )


class LazyEDFRecording:
    """EDF recording whose samples are read from disk only when `.data` is used
    (and not kept). Lets benchmarks iterate over many hour-long files without
    holding them all in memory. Same attributes as EEGRecording."""

    def __init__(self, path: Path, seizures: Optional[Sequence[Tuple[float, float]]] = None,
                 meta: Optional[Dict] = None):
        import mne

        self.path = Path(path)
        info = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
        self.sfreq = float(info.info["sfreq"])
        self.ch_names = [normalize_channel_name(c) for c in info.ch_names]
        self.n_samples = int(info.n_times)
        self.seizures = list(seizures or [])
        self.recording_id = self.path.stem
        self.meta = {"source": "edf", "path": str(path), **(meta or {})}

    @property
    def data(self) -> np.ndarray:
        import mne
        raw = mne.io.read_raw_edf(str(self.path), preload=True, verbose="ERROR")
        return (raw.get_data() * 1e6).astype(np.float32)

    @property
    def duration(self) -> float:
        return self.n_samples / self.sfreq

    @property
    def n_channels(self) -> int:
        return len(self.ch_names)


def load_npz(path: Path) -> EEGRecording:
    """NPZ with keys: data (ch, samples, µV), sfreq, ch_names, optional seizures (k, 2)."""
    z = np.load(path, allow_pickle=False)
    seizures = [tuple(map(float, s)) for s in z["seizures"]] if "seizures" in z else []
    return EEGRecording(
        data=z["data"],
        sfreq=float(z["sfreq"]),
        ch_names=[normalize_channel_name(str(c)) for c in z["ch_names"]],
        seizures=seizures,
        recording_id=Path(path).stem,
        meta={"source": "npz", "path": str(path)},
    )


def save_npz(rec: EEGRecording, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        data=rec.data,
        sfreq=rec.sfreq,
        ch_names=np.array(rec.ch_names),
        seizures=np.array(rec.seizures, dtype=float).reshape(-1, 2),
    )
    return path


def load_recording(path) -> EEGRecording:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".edf":
        return load_edf(path)
    if suffix == ".npz":
        return load_npz(path)
    raise ValueError(f"Unsupported EEG file type '{suffix}'. Use .edf or .npz")
