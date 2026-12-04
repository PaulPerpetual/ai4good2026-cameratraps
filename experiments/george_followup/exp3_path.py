"""Lets the scripts in this folder import Experiment 3's modules (data, lda, metrics, ...).

Experiment 3's folder is called exp3 on vinzant and george_exp3 in the team repo."""
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(next(p for p in (_here / "exp3", _here / "george_exp3") if p.is_dir())))
