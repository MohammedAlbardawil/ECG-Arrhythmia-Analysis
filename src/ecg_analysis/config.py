"""Dataset constants for the MIT-BIH Arrhythmia Database.

References
----------
- Moody GB, Mark RG. "The impact of the MIT-BIH Arrhythmia Database."
  IEEE Eng Med Biol 20(3):45-50, 2001.
- ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm
  and ST segment measurement algorithms.
- de Chazal P, O'Dwyer M, Reilly RB. "Automatic classification of heartbeats
  using ECG morphology and heartbeat interval features."
  IEEE Trans Biomed Eng 51(7):1196-1206, 2004.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PHYSIONET_DB = "mitdb"
SAMPLING_RATE_HZ = 360  # MIT-BIH records are sampled at 360 Hz.

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Downloaded databases live in data/<database>/ of the checkout. Set ECG_DATA_ROOT
# to use another location (e.g. when the package is installed, not run from a checkout).
DATA_ROOT = Path(os.environ.get("ECG_DATA_ROOT", PROJECT_ROOT / "data"))
DEFAULT_DATA_DIR = DATA_ROOT / "mitdb"

# All 48 half-hour records in the database.
ALL_RECORDS: tuple[str, ...] = (
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
)  # fmt: skip

# Records with paced beats; AAMI EC57 recommends excluding them.
PACED_RECORDS: frozenset[str] = frozenset({"102", "104", "107", "217"})

# Inter-patient split (de Chazal et al., 2004): train on DS1, evaluate on DS2.
# Keeps every patient's beats on one side of the split, which avoids the
# optimistic bias of random beat-level splits.
DS1_TRAIN: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
)  # fmt: skip
DS2_TEST: tuple[str, ...] = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
)  # fmt: skip

# Mapping from MIT-BIH beat annotation symbols to the five AAMI EC57 classes.
#   N: normal / bundle branch block / escape beats
#   S: supraventricular ectopic beats
#   V: ventricular ectopic beats
#   F: fusion of ventricular and normal beats
#   Q: paced, fusion of paced and normal, unclassifiable
AAMI_CLASSES: tuple[str, ...] = ("N", "S", "V", "F", "Q")
MITBIH_TO_AAMI: dict[str, str] = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}  # fmt: skip

# MIT-BIH Supraventricular Arrhythmia Database (Greenwald, 1990): 78 half-hour
# two-lead Holter records sampled at 128 Hz, rich in supraventricular ectopy.
# Used only as extra training data. Its leads are not specified ("ECG1",
# "ECG2"); ECG1 is used. Beat labels use the same symbols as MIT-BIH.
SVDB_RECORDS: tuple[str, ...] = tuple(
    str(r)
    for r in (
        *range(800, 813), *range(820, 830), *range(840, 895),
    )
)  # fmt: skip


@dataclass(frozen=True)
class Database:
    """A PhysioNet database this project can load."""

    name: str
    records: tuple[str, ...]
    default_lead: str
    fs: float


DATABASES: dict[str, Database] = {
    "mitdb": Database("mitdb", ALL_RECORDS, "MLII", 360.0),
    "svdb": Database("svdb", SVDB_RECORDS, "ECG1", 128.0),
}
