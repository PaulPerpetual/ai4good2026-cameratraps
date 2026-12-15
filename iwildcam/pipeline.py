"""The pipeline: one entry point, one YAML config per run.

    crop -> frozen backbone -> feature store -> head -> burst vote -> score
    (MegaDetector v5a)  (DINOv2-L)   (lda | lda_cam)  (detector-weighted)  (CV · val · test once)

    uv run python -m iwildcam.pipeline configs/dinov2l_lda_cam.yaml               # select on CV, report val
    uv run python -m iwildcam.pipeline configs/dinov2l_lda_cam.yaml --test        # score test, once
    uv run python -m iwildcam.pipeline configs/dinov2l_lda_cam.yaml --reproduce   # recompute the committed test result

A select run chooses the head's settings on the camera-wise CV folds (per-image macro F1),
reports the official validation cameras with camera-bootstrap intervals, freezes the result
in configs/final/<name>.json and appends a row to results/runs.jsonl (committed, so every
method lands in one table). --test refits the frozen config, checks that validation
reproduces, and scores test through the ledger (refused if this config was scored before).
--reproduce does the same for a config that was scored, and checks that the result matches
the one in results/test_ledger.jsonl. Every mode writes its predictions to results/predictions/,
which `python -m iwildcam.verify` rescores without images, features or a GPU.

Features must exist in the store first (scripts/extract_features.py). Adding a stage: give
it a config key, implement it as a function below, and record it in PROTOCOL.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import getpass
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from iwildcam import ledger, lda, metrics, store
from iwildcam.crops import detector_confidence, sha256_of_detections
from iwildcam.multibox import prediction_features
from iwildcam.folds import fold_of
from iwildcam.data import load_task
from iwildcam.protocol import DETECTIONS_SHA256, N_CV_FOLDS, PREDICTIONS, REPO, TOP_K_CROPS

RUNS = REPO / "results" / "runs.jsonl"
HEADS = {"lda": "plain linear discriminant", "lda_cam": "camera-aware linear discriminant (George)"}
TOLERANCE = 5e-4             # --test: official val must reproduce the frozen config exactly
# --reproduce on another machine recomputes float16 features on another GPU / torch build;
# a handful of photos can change prediction, which moves macro F1 by up to a few 1e-3.
REPRODUCE_TOLERANCE = 0.01
DEFAULT_GRID = {
    "lda": {"shrinkage": [0.01, 0.03, 0.1, 0.3, 0.6], "camera_weight": [0]},
    "lda_cam": {"shrinkage": [0.01, 0.03, 0.1, 0.3], "camera_weight": [1, 2, 4, 8, 16]},
}


def read_config(path: Path) -> dict:
    config = yaml.safe_load(Path(path).read_text())
    config.setdefault("view", "crop")
    config.setdefault("grid", DEFAULT_GRID[config["head"]])
    assert config["head"] in HEADS, f"head must be one of {list(HEADS)}"
    assert config.get("select_on", "per_image") == "per_image", "protocol: select on per-image CV macro F1"
    return config


def labelled(backbone: str, view: str):
    rows, x = store.load(backbone, view)
    return rows, x, (rows.y.to_numpy().astype(int), rows.location.to_numpy(), rows.burst_id.to_numpy(),
                     detector_confidence(rows.file_name))


def cross_validate(x, y, cam, burst, conf, train, grid) -> dict:
    """Mean per-image and per-burst macro F1 over the camera-wise folds, for every setting."""
    fold = fold_of(cam)
    settings = list(itertools.product(grid["shrinkage"], grid["camera_weight"]))
    scores = {s: [] for s in settings}
    for f in range(N_CV_FOLDS):
        fit, held = train & (fold != f), train & (fold == f)
        stats = lda.statistics(x[fit], y[fit], cam[fit], burst[fit])
        for s, w in settings:
            pred = lda.classifier(stats, s, w).predict(x[held])
            scores[(s, w)].append(metrics.score(y[held], pred, burst[held], conf[held]))
        print(f"  fold {f + 1}/{N_CV_FOLDS}", flush=True)
    return {s: {k: float(np.mean([r[k] for r in v])) for k in ("per_image", "per_burst")} for s, v in scores.items()}


def with_intervals(y, pred, cam, burst, conf) -> dict:
    voted = metrics.burst_vote(pred, burst, conf)
    out = metrics.score(y, pred, burst, conf)
    out["ci95"] = {"per_image": metrics.camera_bootstrap(y, pred, cam),
                   "per_burst": metrics.camera_bootstrap(y, voted, cam)}
    return out


def select(config_path: Path) -> dict:
    config = read_config(config_path)
    rows, x, (y, cam, burst, conf) = labelled(config["backbone"], config["view"])
    train = (rows.official_ood == "train").to_numpy()
    val = (rows.official_ood == "val").to_numpy()

    # Top-k crop pooling applies to every photo, the training photos included: the head is fit
    # on the same pooled features it predicts from (as in the scored test run, 10 Dec).
    x = prediction_features(config["backbone"], config["view"], "trainval", rows, x)
    table = cross_validate(x, y, cam, burst, conf, train, config["grid"])
    for (s, w), r in sorted(table.items(), key=lambda kv: -kv[1]["per_image"])[:5]:
        print(f"  shrinkage {s:<5} camera_weight {w:<3} CV {r['per_image']:.4f} · {r['per_burst']:.4f}")
    shrinkage, camera_weight = max(table, key=lambda s: table[s]["per_image"])

    classifier = lda.fit(x[train], y[train], cam[train], burst[train], shrinkage, camera_weight)
    val_pred = classifier.predict(x[val])
    val_scores = with_intervals(y[val], val_pred, cam[val], burst[val], conf[val])
    write_predictions(f"{config['name']}_val", rows[val], val_pred, conf[val])
    final = {"name": config["name"], "backbone": config["backbone"], "view": config["view"],
             "head": config["head"], "shrinkage": shrinkage, "camera_weight": camera_weight,
             "fit_on": "official_ood train cameras",
             "store_manifest": json.loads((store.folder(config["backbone"], view=config["view"]) / "manifest.json").read_text()),
             "cv": table[(shrinkage, camera_weight)],
             "official_val": {k: val_scores[k] for k in ("per_image", "per_burst")},
             "official_val_ci95": {k: [v["low"], v["high"]] for k, v in val_scores["ci95"].items()}}
    if config["view"] == "crop":
        final["crop_prediction"] = f"top{TOP_K_CROPS}_detector_weighted"
    out = REPO / "configs" / "final" / f"{config['name']}.json"
    if out.exists() and json.loads(out.read_text()) != final and ledger.entries():
        if any(e["config_hash"] == ledger.config_hash(out) for e in ledger.entries()):
            raise SystemExit(f"{out.name} was scored on test and now differs; give the run a new name")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(final, indent=2))

    _log({"event": "select", **final, "cv_table": {f"{s}/{w}": v for (s, w), v in table.items()}})
    print(f"{config['name']}: shrinkage {shrinkage}, camera_weight {camera_weight}  "
          f"CV {final['cv']['per_image']:.4f} · {final['cv']['per_burst']:.4f}  "
          f"val {final['official_val']['per_image']:.4f} · {final['official_val']['per_burst']:.4f}  -> {out.relative_to(REPO)}")
    return final


def test(config_path: Path, reproduce: bool = False) -> dict:
    config = read_config(config_path)
    final_path = REPO / "configs" / "final" / f"{config['name']}.json"
    final = json.loads(final_path.read_text())
    rows, x, (y, cam, burst, conf) = labelled(final["backbone"], final["view"])
    train = (rows.official_ood == "train").to_numpy()
    val = (rows.official_ood == "val").to_numpy()
    # Older frozen configurations reproduce the historical best-box evaluation.
    k = 1
    if "crop_prediction" in final:
        match = re.fullmatch(r"top([1-9][0-9]*)_detector_weighted", final["crop_prediction"])
        if match is None:
            raise ValueError(f"Unknown frozen crop prediction rule: {final['crop_prediction']}")
        k = int(match.group(1))
    x = prediction_features(final["backbone"], final["view"], "trainval", rows, x, k=k)
    classifier = lda.fit(x[train], y[train], cam[train], burst[train], final["shrinkage"], final["camera_weight"])
    val_pred = classifier.predict(x[val])
    check = metrics.score(y[val], val_pred, burst[val], conf[val])
    tolerance = REPRODUCE_TOLERANCE if reproduce else TOLERANCE
    for key, v in final["official_val"].items():
        if abs(check[key] - v) > tolerance:
            raise SystemExit(f"official val {key} {check[key]:.4f} != {v:.4f} in {final_path.name}: test not scored")
    print(f"official val: {check['per_image']:.4f} · {check['per_burst']:.4f} "
          f"(frozen {final['official_val']['per_image']:.4f} · {final['official_val']['per_burst']:.4f})")

    test_rows, test_x = ledger.load_test(final["backbone"], final_path, final["view"], reproduce=reproduce)
    test_x = prediction_features(final["backbone"], final["view"], "test", test_rows, test_x, k=k)
    ty, tcam, tburst, tconf = (test_rows.y.to_numpy().astype(int), test_rows.location.to_numpy(),
                               test_rows.burst_id.to_numpy(), detector_confidence(test_rows.file_name))
    test_pred = classifier.predict(test_x)
    scores = with_intervals(ty, test_pred, tcam, tburst, tconf)

    # The in-distribution reference: the same frozen settings fit and scored on the
    # random_burst split (seen cameras), which mixes train/val/test cameras of official_ood.
    both = pd.concat([rows, test_rows], ignore_index=True)
    both_x = np.concatenate([x, test_x])
    fold = random_burst_fold(both.file_name)
    id_train, id_test = fold == "train", fold == "test"
    by, bcam, bburst = (both.y.to_numpy().astype(int), both.location.to_numpy(), both.burst_id.to_numpy())
    bconf = np.concatenate([conf, tconf])
    id_classifier = lda.fit(both_x[id_train], by[id_train], bcam[id_train], bburst[id_train],
                            final["shrinkage"], final["camera_weight"])
    id_pred = id_classifier.predict(both_x[id_test])
    id_scores = with_intervals(by[id_test], id_pred, bcam[id_test], bburst[id_test], bconf[id_test])

    # A reproduction keeps the committed predictions and writes its own next to them.
    # Files are named after configs/final/<name>.json, which verify reads them against.
    suffix = "_reproduced" if reproduce and (PREDICTIONS / f"{config['name']}_test.csv.gz").exists() else ""
    write_predictions(f"{config['name']}_val{suffix}", rows[val], val_pred, conf[val])
    write_predictions(f"{config['name']}_test{suffix}", test_rows, test_pred, tconf)
    write_predictions(f"{config['name']}_id_test{suffix}", both[id_test], id_pred, bconf[id_test])
    print(json.dumps({"official_ood": scores, "random_burst": id_scores}, indent=2))
    if not reproduce:
        ledger.record(final_path, {**scores, "in_distribution": id_scores})
        _log({"event": "test", "name": final["name"], "scores": scores, "in_distribution": id_scores})
        return scores

    ok = compare("test (new cameras)", scores, ledger.scored(final_path)["scores"], tolerance)
    reference = in_distribution_reference(final_path)
    if reference is None:
        print("in-distribution: nothing committed to compare with")
    else:
        ok &= compare("in-distribution test", id_scores, reference, tolerance)
    print(f"REPRODUCED (within {tolerance})" if ok else "DOES NOT MATCH the committed test result")
    if not ok:
        sys.exit(1)
    return scores


def compare(what: str, scores: dict, committed: dict, tolerance: float) -> bool:
    for key in ("per_image", "per_burst"):
        print(f"{what} {key}: reproduced {scores[key]:.4f}, committed {committed[key]:.4f}, "
              f"difference {scores[key] - committed[key]:+.4f}")
    return all(abs(scores[key] - committed[key]) <= tolerance for key in ("per_image", "per_burst"))


def random_burst_fold(file_names) -> np.ndarray:
    task = load_task(require_files=False).df.set_index("file_name")
    return task.random_burst.reindex(list(file_names)).to_numpy()


def in_distribution_reference(final_path: Path) -> dict | None:
    """The committed in-distribution test score of a frozen config: in its ledger entry, or
    (for the run of 10 Dec, made with scripts outside this branch) in
    results/dual_protocol_<name>.json."""
    entry = ledger.scored(final_path)
    if entry and "in_distribution" in entry["scores"]:
        return entry["scores"]["in_distribution"]
    report = REPO / "results" / f"dual_protocol_{final_path.stem}.json"
    if report.exists():
        return json.loads(report.read_text())["protocols"]["random_burst"]["scores"]
    return None


def write_predictions(name: str, rows, predicted, confidence) -> None:
    """One row per photo: what the classifier said, and the vote weight it got in its burst.
    Labels are not written: `iwildcam.verify` takes them from data/metadata.csv.gz."""
    classes = load_task(require_files=False).classes
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    out = rows[["file_name"]].assign(predicted=[classes[i] for i in predicted],
                                     detector_confidence=np.round(confidence, 6))
    out.to_csv(PREDICTIONS / f"{name}.csv.gz", index=False)


def check_detections() -> None:
    found = sha256_of_detections()
    if found != DETECTIONS_SHA256:
        print(f"WARNING: the detections file is not the one our results were computed with "
              f"(sha256 {found[:12]}..., expected {DETECTIONS_SHA256[:12]}...). Numbers will differ.",
              file=sys.stderr)


def _log(entry: dict) -> None:
    entry = {"date": dt.datetime.now().isoformat(timespec="seconds"), "who": getpass.getuser(), **entry}
    entry["run_hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True, default=str).encode()).hexdigest()[:12]
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    with RUNS.open("a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("config", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="score the frozen config on test (once)")
    mode.add_argument("--reproduce", action="store_true",
                      help="recompute the committed test result of the frozen config and compare")
    a = p.parse_args()
    check_detections()
    if a.test or a.reproduce:
        test(a.config, reproduce=a.reproduce)
    else:
        select(a.config)
