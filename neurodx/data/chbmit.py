"""CHB-MIT Scalp EEG Database loader.

Download (~43 GB) from PhysioNet: https://physionet.org/content/chbmit/1.0.0/
    wget -r -N -c -np https://physionet.org/files/chbmit/1.0.0/ -P data/
or a single patient, e.g. chb01 (~1 GB):
    wget -r -N -c -np https://physionet.org/files/chbmit/1.0.0/chb01/ -P data/

Layout expected: <root>/chbXX/chbXX-summary.txt and <root>/chbXX/chbXX_YY.edf
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .recording import EEGRecording, LazyEDFRecording, load_edf

log = logging.getLogger("neurodx.data")

_FILE_RE = re.compile(r"File Name:\s*(\S+\.edf)", re.I)
_START_RE = re.compile(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+(?:\.\d+)?)\s*seconds", re.I)
_END_RE = re.compile(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+(?:\.\d+)?)\s*seconds", re.I)


def parse_summary(text: str) -> Dict[str, List[Tuple[float, float]]]:
    """Map edf file name -> list of (start_s, end_s) seizures."""
    out: Dict[str, List[Tuple[float, float]]] = {}
    current: Optional[str] = None
    starts: List[float] = []
    for line in text.splitlines():
        m = _FILE_RE.search(line)
        if m:
            current = m.group(1)
            out[current] = []
            starts = []
            continue
        if current is None:
            continue
        m = _START_RE.search(line)
        if m:
            starts.append(float(m.group(1)))
            continue
        m = _END_RE.search(line)
        if m and starts:
            out[current].append((starts.pop(0), float(m.group(1))))
    return out


def find_patient_dirs(root: Path) -> List[Path]:
    return sorted(p for p in Path(root).glob("**/chb[0-9][0-9]*") if p.is_dir() and
                  list(p.glob("*-summary.txt")))


def iter_patient_recordings(patient_dir: Path, only_with_seizures: bool = False,
                            max_files: Optional[int] = None, lazy: bool = False) -> Iterator[EEGRecording]:
    patient_dir = Path(patient_dir)
    summaries = list(patient_dir.glob("*-summary.txt"))
    if not summaries:
        raise FileNotFoundError(f"No *-summary.txt in {patient_dir}")
    annotations = parse_summary(summaries[0].read_text(errors="ignore"))
    count = 0
    for fname, seizures in sorted(annotations.items()):
        if only_with_seizures and not seizures:
            continue
        path = patient_dir / fname
        if not path.exists():
            continue
        try:
            if lazy:
                rec = LazyEDFRecording(path, seizures, {"patient_id": patient_dir.name})
            else:
                rec = load_edf(path, seizures=seizures)
                rec.meta["patient_id"] = patient_dir.name
        except ValueError as exc:          # truncated / failed download: skip, don't abort
            log.warning("skipping unreadable EDF %s (%s)", path, exc)
            continue
        yield rec
        count += 1
        if max_files and count >= max_files:
            break


def load_chbmit(root: Path, patients: Optional[Sequence[str]] = None,
                max_files_per_patient: Optional[int] = None,
                only_with_seizures: bool = False, lazy: bool = False) -> Iterator[EEGRecording]:
    """lazy=True: recordings read their samples from disk on demand (for many files)."""
    for pdir in find_patient_dirs(root):
        if patients and pdir.name not in patients:
            continue
        yield from iter_patient_recordings(pdir, only_with_seizures, max_files_per_patient, lazy)
