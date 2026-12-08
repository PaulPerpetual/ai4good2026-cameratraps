"""In-distribution score of a frozen-feature pipeline: the repo's random_burst split, once.

    python scripts/score_random_burst.py --train-cache <train/val cache> --test-cache <test cache> --out <dir>

random_burst moves whole bursts at random, so every camera can appear in training and test.
It uses the same 127,681 labelled images as official_ood, so the two caches of one view
(train/val cameras plus test cameras) together hold every image it needs.

Same head as score_test.py: features standardised with the training images' statistics,
linear discriminant with every burst weighted equally, covariance shrunk toward a scaled
identity. The shrinkage is chosen on random_burst VAL (highest burst-pooled macro-F1, the
selection rule of val_compare.py; ties go to the more regularised value), then
random_burst TEST is scored once. Reported per image, burst-pooled (mean score) and with
Paul's detector-weighted vote.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_test import lda_parts, lda_scores, load_labelled, macro_f1, pool  # noqa: E402
from cache_features import best_detections  # noqa: E402
from iwildcam.data import load_fold, load_task  # noqa: E402

C = 60
SHRINK_GRID = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001]   # val_compare.py's grid
MARKER = "rb_test_scoring_started.txt"


def burst_average(prob, burst, weight):
    """Copied from Paul's linprobe.py."""
    w = pd.Series(weight, dtype=float)
    total = w.groupby(burst).transform("sum").to_numpy()
    w = np.where(total > 0, w.to_numpy(), 1.0)
    num = pd.DataFrame(prob * w[:, None]).groupby(burst).transform("sum").to_numpy()
    return num / pd.Series(w).groupby(burst).transform("sum").to_numpy()[:, None]


def predictions(z, burst, conf):
    codes, _ = pd.factorize(burst)
    per_image = z.argmax(1)
    pooled = pool(z, codes, codes.max() + 1).argmax(1)[codes]
    vote = burst_average(np.eye(C)[per_image], burst, conf).argmax(1)
    return per_image, pooled, vote


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    for done in ("results.json", MARKER):
        if (out / done).exists():
            sys.exit(f"{out / done} exists: random_burst test has been scored before. Not running again.")
    out.mkdir(parents=True, exist_ok=True)

    tr_cfg = json.loads((Path(a.train_cache) / "config.json").read_text())
    te_cfg = json.loads((Path(a.test_cache) / "config.json").read_text())
    for k in ("model", "weights_sha256", "size", "features", "view", "crop_rule"):
        assert tr_cfg.get(k) == te_cfg.get(k), f"caches differ in {k}"

    df1, X1 = load_labelled(Path(a.train_cache))
    df2, X2 = load_labelled(Path(a.test_cache))
    df = pd.concat([df1, df2], ignore_index=True)
    X = np.concatenate([X1, X2])
    assert df["file_name"].is_unique

    task = load_task(require_files=False)
    fold = load_fold(task, "random_burst")
    fn = task.df["file_name"].to_numpy()
    split = {}
    for name, idx in fold.items():
        for f in fn[idx]:
            split[f] = name
    df["rb"] = df["file_name"].map(split)
    assert df["rb"].notna().all() and len(df) == len(task.df), "the caches do not cover the task"
    burst_col = task.burst_col
    bmap = task.df.set_index("file_name")[burst_col]
    df["burst"] = df["file_name"].map(bmap).to_numpy()
    assert (df.groupby("burst")["rb"].nunique() == 1).all(), "a burst spans two random_burst folds"
    counts = df["rb"].value_counts().to_dict()
    print(f"random_burst: {counts}  cameras in train {df[df.rb.eq('train')].location.nunique()}, "
          f"in test {df[df.rb.eq('test')].location.nunique()}", flush=True)

    tr = df["rb"].eq("train").to_numpy()
    y = df["y"].to_numpy().astype(np.int64)
    codes, _ = pd.factorize(df["burst"])
    w = (1.0 / np.bincount(codes)[codes]).astype(np.float32)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = (X - mu) / sd
    present = np.bincount(y[tr], weights=w[tr], minlength=C) > 0
    M, S = lda_parts(Xs[tr], y[tr], w[tr], present, C)
    conf = best_detections(df["file_name"].tolist())[:, 0]

    # choose the shrinkage on random_burst val
    va = df["rb"].eq("val").to_numpy()
    val = {}
    for s in SHRINK_GRID:
        pi, pp, pv = predictions(lda_scores(Xs[va], M, S, s, present), df["burst"].to_numpy()[va], conf[va])
        val[s] = {"per_image": macro_f1(y[va], pi, C), "pooled": macro_f1(y[va], pp, C), "vote": macro_f1(y[va], pv, C)}
    best = max(val[s]["pooled"] for s in SHRINK_GRID)
    chosen = next(s for s in SHRINK_GRID if val[s]["pooled"] == best)
    print(f"shrinkage chosen on random_burst val: {chosen}  (val per image {val[chosen]['per_image']:.4f}, "
          f"pooled {val[chosen]['pooled']:.4f})", flush=True)
    (out / "selection.json").write_text(json.dumps({"chosen_shrinkage": chosen, "val": val}, indent=2))

    # random_burst test, once
    (out / MARKER).write_text(time.strftime("%F %T") + "\n")
    te = df["rb"].eq("test").to_numpy()
    pi, pp, pv = predictions(lda_scores(Xs[te], M, S, chosen, present), df["burst"].to_numpy()[te], conf[te])
    res = {"split": "random_burst", "view": tr_cfg.get("view", "full frame"), "backbone": tr_cfg["model"],
           "chosen_shrinkage": chosen, "counts": counts,
           "test": {"per_image": macro_f1(y[te], pi, C), "burst_pooled": macro_f1(y[te], pp, C),
                    "detector_vote": macro_f1(y[te], pv, C), "accuracy": float((pi == y[te]).mean()),
                    "n_images": int(te.sum()), "n_cameras": int(df.location[te].nunique())},
           "seconds": round(time.time() - t0, 1)}
    np.savez_compressed(out / "test_predictions.npz", file_name=df["file_name"].to_numpy()[te],
                        camera=df["location"].to_numpy()[te], true=y[te], pred_image=pi, pred_burst=pp, pred_vote=pv)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["test"], indent=2))


if __name__ == "__main__":
    main()
