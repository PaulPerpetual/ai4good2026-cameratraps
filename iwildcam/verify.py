"""Check the paper's numbers from the committed predictions, in seconds, on any machine.

    uv run python -m iwildcam.verify

Needs no images, features, detections or GPU. For every predictions file in
results/predictions/ (one row per photo: the predicted species and the photo's vote weight),
it takes the true species and the burst of each photo from data/metadata.csv.gz, recomputes
macro F1 per image and after the detector-weighted burst vote, and compares the result with
the number recorded when the predictions were made: the test ledger for test (new cameras),
the frozen config in configs/final/ for official validation, and the in-distribution score
(random_burst split, seen cameras) committed with the config.

What this does not check: that the predictions come from the method. For that, run the whole
pipeline (README.md, "Reproduce from scratch").
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from iwildcam import ledger, metrics
from iwildcam.data import load_task
from iwildcam.protocol import PREDICTIONS, REPO, SPLIT

TOLERANCE = 5e-4


def rescore(path) -> tuple[dict, int, set]:
    """Scores of one predictions file, with labels and bursts from the shipped metadata."""
    task = load_task(require_files=False)
    predictions = pd.read_csv(path)
    truth = task.df.set_index("file_name").loc[predictions.file_name]
    index = {c: i for i, c in enumerate(task.classes)}
    y = truth.y.to_numpy()
    predicted = predictions.predicted.map(index).to_numpy()
    assert not np.isnan(predicted.astype(float)).any(), f"{path.name}: unknown species name"
    scores = metrics.score(y, predicted.astype(int), truth.burst_id.to_numpy(),
                           predictions.detector_confidence.to_numpy())
    return scores, len(predictions), {(fold, part) for fold in (SPLIT, "random_burst") for part in set(truth[fold])}


def recorded(name: str, part: str) -> dict | None:
    """The number written down when these predictions were made."""
    final = REPO / "configs" / "final" / f"{name}.json"
    if not final.exists():
        return None
    if part == "val":
        return json.loads(final.read_text())["official_val"]
    if part == "id_test":
        from iwildcam.pipeline import in_distribution_reference
        return in_distribution_reference(final)
    entry = ledger.scored(final)
    return entry["scores"] if entry else None


def main() -> int:
    files = sorted(PREDICTIONS.glob("*.csv.gz"))
    if not files:
        print(f"no predictions in {PREDICTIONS}")
        return 1
    failed = 0
    burst_scores = {}
    labels = {"id_test": "ID Test", "test": "OOD Test", "val": "OOD Validation"}
    print("Verification of saved predictions\n")
    print(f"{'Split':<16} {'Photos':>7}  {'Per image':>9}  {'Per burst':>9}  Status")
    for path in files:
        match = re.fullmatch(r"(.+?)_(val|test|id_test)(_reproduced)?\.csv\.gz", path.name)
        if match is None:
            continue
        name, part = match[1], match[2]
        scores, n, splits = rescore(path)
        fold, side = {"val": (SPLIT, "val"), "test": (SPLIT, "test"), "id_test": ("random_burst", "test")}[part]
        assert {s for f, s in splits if f == fold} == {side}, f"{path.name} holds {fold} photos of {splits}"
        reference = recorded(name, part)
        if reference is None:
            status = "nothing recorded"
        elif all(abs(scores[k] - reference[k]) <= TOLERANCE for k in ("per_image", "per_burst")):
            status = "OK"
        else:
            status = (f"MISMATCH (recorded per image: {reference['per_image']:.4f}, "
                      f"per burst: {reference['per_burst']:.4f})")
            failed += 1
        if match[3] or name != "dinov2l_lda_cam_top3":
            status += f"  [{path.name}]"
        print(f"{labels[part]:<16} {n:>7}  {scores['per_image']:>9.4f}  {scores['per_burst']:>9.4f}  {status}")
        if name == "dinov2l_lda_cam_top3" and not match[3] and part in ("test", "id_test"):
            burst_scores[part] = scores["per_burst"]

    if len(burst_scores) == 2:
        print("\nTest macro-F1 after burst voting")
        print(f"{'Model':<20} {'Unseen cameras (OOD)':>20}  {'Seen cameras (ID)':>17}")
        print(f"{'ResNet-50 baseline':<20} {0.515:>20.3f}  {0.712:>17.3f}")
        print(f"{'Ours':<20} {burst_scores['test']:>20.3f}  {burst_scores['id_test']:>17.3f}")
        print("Baseline scores are from the paper.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
