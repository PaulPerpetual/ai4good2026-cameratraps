"""Check the numbers of the target-camera label study (Section 4.5, Appendix B) from saved predictions.

    uv run python experiments/new_camera/verify.py

Runs on a CPU in seconds and needs no images, features or GPU. For every setting the paper
reports, predictions/ holds the predicted species of each scored query photo, per repeat.
The true species come from data/metadata.csv.gz, and macro-F1 is the repository's own
(`iwildcam.metrics.macro_f1`), averaged over the three repeats. Each number is compared with
the value recorded when the study was run and with the value printed in the paper.

What this does not check: that the predictions come from the described models. The study
used a linear softmax classifier on cached features, not the final pipeline; make_predictions.py
documents where the files come from.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from iwildcam.data import load_task
from iwildcam.metrics import macro_f1

PREDICTIONS = Path(__file__).resolve().parent / "predictions"
TOLERANCE = 5e-4

ENCODERS = {
    "dinov2b_whole": "DINOv2-B, whole",
    "dinov2l_whole": "DINOv2-L, whole",
    "dinov2l_crop": "DINOv2-L, crop",
    "resnet50_whole": "ResNet-50, whole",
    "resnet50_crop": "ResNet-50, crop",
    "bioclip_whole": "BioCLIP, whole",
    "bioclip_crop": "BioCLIP, crop",
}

# (recorded when the study was run, printed in the paper) for every checked number.
TABLE = {  # without, with, difference
    "dinov2b_whole": [(0.6206, 0.621), (0.7559, 0.756), (0.1353, 0.135)],
    "dinov2l_whole": [(0.6732, 0.673), (0.7906, 0.791), (0.1174, 0.117)],
    "dinov2l_crop": [(0.7807, 0.781), (0.8341, 0.834), (0.0534, 0.053)],
    "resnet50_whole": [(0.4636, 0.464), (0.6268, 0.627), (0.1632, 0.163)],
    "resnet50_crop": [(0.5671, 0.567), (0.6780, 0.678), (0.1109, 0.111)],
    "bioclip_whole": [(0.4943, 0.494), (0.6100, 0.610), (0.1157, 0.116)],
    "bioclip_crop": [(0.5997, 0.600), (0.6849, 0.685), (0.0852, 0.085)],
}
SPECIES_MATCHED = {"species_matched": (0.0575, 0.058), "random_swap": (0.0633, 0.063)}
LABEL_BUDGET = {"without": (0.7489, 0.749), "add_1": (0.0030, 0.003),
                "add_8": (0.0145, 0.015), "add_32": (0.0382, 0.038)}
VALIDATION = {"without": (0.9032, 0.903), "add_8": (0.0052, 0.005)}


def main() -> int:
    truth = load_task(require_files=False).df.set_index("file_name").y

    def f1(frame: pd.DataFrame, column: str) -> float:
        """Macro-F1 of one column, averaged over the repeats."""
        return float(np.mean([macro_f1(truth.loc[g.file_name].to_numpy(), g[column].to_numpy())
                              for _, g in frame.groupby("repeat")]))

    rows = []

    def check(label: str, value: float, recorded_and_paper: tuple[float, float]) -> None:
        recorded, paper = recorded_and_paper
        ok = abs(value - recorded) <= TOLERANCE and abs(value - paper) <= TOLERANCE + 1e-9
        rows.append((label, value, recorded, paper, "OK" if ok else "MISMATCH"))

    q = pd.read_csv(PREDICTIONS / "random_queries.csv.gz")
    for name, label in ENCODERS.items():
        without, with_ = f1(q, f"{name}_without"), f1(q, f"{name}_with")
        for part, value, ref in zip(("without", "with", "difference"),
                                    (without, with_, with_ - without), TABLE[name]):
            check(f"Table: {label}, {part}", value, ref)

    q = pd.read_csv(PREDICTIONS / "species_matched.csv.gz")
    base = f1(q, "without")
    check("Species-matched swap, gain", f1(q, "species_matched") - base, SPECIES_MATCHED["species_matched"])
    check("Random swap, gain", f1(q, "random_swap") - base, SPECIES_MATCHED["random_swap"])

    q = pd.read_csv(PREDICTIONS / "label_budget.csv.gz")
    base = f1(q, "without")
    check("Label budget, no labels", base, LABEL_BUDGET["without"])
    for k in (1, 8, 32):
        check(f"Label budget, gain with up to {k}", f1(q, f"add_{k}") - base, LABEL_BUDGET[f"add_{k}"])

    q = pd.read_csv(PREDICTIONS / "validation.csv.gz")
    base = f1(q, "without")
    check("Validation cameras, no labels", base, VALIDATION["without"])
    check("Validation cameras, gain with up to 8", f1(q, "add_8") - base, VALIDATION["add_8"])

    print("Target-camera label study (Section 4.5, Appendix B): macro-F1 from saved predictions\n")
    print(f"{'Quantity':<42} {'Recomputed':>10} {'Recorded':>9} {'Paper':>6}  Status")
    for label, value, recorded, paper, status in rows:
        print(f"{label:<42} {value:>10.4f} {recorded:>9.4f} {paper:>6.3f}  {status}")
    failed = sum(r[-1] != "OK" for r in rows)
    print(f"\n{len(rows) - failed} of {len(rows)} numbers match.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
