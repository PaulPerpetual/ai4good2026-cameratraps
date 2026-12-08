"""Makes the follow-up scripts' imports work when run as plain scripts from this folder:
Experiment 3's modules (settings, data, backbones) and the team's iwildcam package."""
import sys
from pathlib import Path

_experiments = Path(__file__).resolve().parent.parent
for folder in (_experiments.parent, _experiments / "george_exp3"):     # repo root, then Experiment 3
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
