"""Score one fixed frozen-feature pipeline on the official test cameras, once.

    python scripts/score_test.py --train-cache <train/val cache> --test-cache <test cache> --out <dir>

The pipeline is fixed before test is opened: features standardised with the training
images' mean and std, a linear discriminant (species means, pooled within-species
covariance, every burst weighted equally) with the covariance shrunk by --shrinkage toward
a scaled identity. --shrinkage defaults to 0.3, the value Shayan's val_compare.py chose at
held-out training cameras for this cache. The head is fitted on all training cameras and
never sees a validation or test row.

Order of work:
  1. Fit the head on the training cameras.
  2. Reproduce the validation scores of val_compare.py (per image and burst-pooled). If they
     do not match within --tolerance, stop: the head here is not the one that was selected,
     and test is not scored.
  3. Write a marker, then score the test cameras once. The script refuses to run again if
     the marker or the results exist.

Metric: macro F1 over the species present in the scored set (the repo's
`macro_f1_present`). Per burst: the mean discriminant score over a burst's frames, argmax,
given to every frame of the burst (val_compare.py's pooling).

`lda_parts`, `lda_scores`, `masked`, `pool` and `macro_f1` are copied unchanged from
users/shayan/pilot_a (val_compare.py and pilot_a.py), so the head is the same code.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT = "official_ood"
MARKER = "test_scoring_started.txt"


# --- copied unchanged from users/shayan/pilot_a -----------------------------------------

def masked(scores: np.ndarray, present: np.ndarray) -> np.ndarray:
    s = np.array(scores, dtype=np.float64)
    assert np.isfinite(s[:, present]).all(), "non-finite score for a species that was trained on"
    s[:, ~present] = -np.inf
    return s


def lda_parts(Xt, y, w, present, C):
    M = np.zeros((C, Xt.shape[1]), dtype=np.float64)
    for c in np.flatnonzero(present):
        m = y == c
        M[c] = np.average(Xt[m], axis=0, weights=w[m])
    R = (Xt - M[y]) * np.sqrt(w)[:, None]
    return M, (R.T @ R) / w.sum()


def lda_scores(Xq, M, S, shrinkage, present):
    Ss = (1 - shrinkage) * S + shrinkage * (np.trace(S) / len(S)) * np.eye(len(S))
    A = np.linalg.solve(Ss, M.T)
    return masked(Xq @ A - 0.5 * np.einsum("cf,fc->c", M, A), present)


def pool(scores, burst, n_bursts):
    out = np.zeros((n_bursts, scores.shape[1]))
    np.add.at(out, burst, scores)
    return out / np.bincount(burst, minlength=n_bursts)[:, None]


def macro_f1(true, pred, n_classes):
    tp = np.bincount(true[true == pred], minlength=n_classes).astype(float)
    n_true = np.bincount(true, minlength=n_classes).astype(float)
    n_pred = np.bincount(pred, minlength=n_classes).astype(float)
    present = n_true > 0
    return float((2 * tp[present] / np.maximum(n_true[present] + n_pred[present], 1)).mean())


# --- loading -----------------------------------------------------------------------------

def load_labelled(cache: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Labelled rows that decoded, and their features as float32."""
    ix = pd.read_csv(cache / "index.csv.gz")
    ok = np.load(cache / "status.npy") == 1
    X = np.asarray(np.load(cache / "features.npy", mmap_mode="r")[ok], dtype=np.float32)
    ix = ix[ok].reset_index(drop=True)
    lab = ~ix["is_empty"].to_numpy()
    return ix[lab].reset_index(drop=True), X[lab]


def burst_weights(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each image's burst index within `df`, and 1 / (images in its burst)."""
    codes, _ = pd.factorize(df["burst_id"])
    n = np.bincount(codes)
    return codes, (1.0 / n[codes]).astype(np.float32)


def scores_of(true, pred, cam, C) -> dict:
    return {"macro_f1_present": macro_f1(true, pred, C), "accuracy": float((true == pred).mean()),
            "n_images": int(len(true)), "n_cameras": int(len(np.unique(cam))),
            "n_species_present": int(len(np.unique(true)))}


def predict(Xq, df_q, mu, sd, M, S, shrinkage, present):
    z = lda_scores((Xq - mu) / sd, M, S, shrinkage, present)
    codes, _ = pd.factorize(df_q["burst_id"])
    per_image = z.argmax(1)
    pooled = pool(z, codes, codes.max() + 1).argmax(1)[codes]
    return per_image, pooled


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-cache", required=True)
    ap.add_argument("--test-cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shrinkage", type=float, default=0.3)
    ap.add_argument("--expect-val-image", type=float, default=None,
                    help="validation macro-F1 per image this head must reproduce before test is scored")
    ap.add_argument("--expect-val-pooled", type=float, default=None,
                    help="validation macro-F1 burst-pooled this head must reproduce before test is scored")
    ap.add_argument("--tolerance", type=float, default=0.002)
    ap.add_argument("--val-only", action="store_true",
                    help="score the validation cameras, write val_results.json and stop; test is not opened")
    a = ap.parse_args()
    t0 = time.time()

    out = Path(a.out)
    if not a.val_only:
        assert a.test_cache, "--test-cache is required unless --val-only"
        for done in ("results.json", MARKER):
            if (out / done).exists():
                sys.exit(f"{out / done} exists: test has been scored before. Not running again.")
    out.mkdir(parents=True, exist_ok=True)

    tr_cache = Path(a.train_cache)
    tr_cfg = json.loads((tr_cache / "config.json").read_text())
    if not a.val_only:
        te_cache = Path(a.test_cache)
        te_cfg = json.loads((te_cache / "config.json").read_text())
        same = ("model", "weights_sha256", "size", "height", "interpolation", "normalisation", "features",
                "dim", "view", "crop_rule", "detections")
        diff = {k: (tr_cfg.get(k), te_cfg.get(k)) for k in same if tr_cfg.get(k) != te_cfg.get(k)}
        assert not diff, f"train and test caches were not made the same way: {diff}"
        assert te_cfg["folds"] == ["test"], "the test cache is not a test-only cache"

    df, X = load_labelled(tr_cache)
    C = 60
    assert not df[SPLIT].eq("test").any(), "the training cache holds test rows"
    tr, va = df[SPLIT].eq("train").to_numpy(), df[SPLIT].eq("val").to_numpy()
    df_tr, X_tr = df[tr].reset_index(drop=True), X[tr]
    df_va, X_va = df[va].reset_index(drop=True), X[va]

    # 1. fit on the training cameras only
    y_tr = df_tr["y"].to_numpy().astype(np.int64)
    _, w_tr = burst_weights(df_tr)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Xt = (X_tr - mu) / sd
    present = np.bincount(y_tr, weights=w_tr, minlength=C) > 0
    M, S = lda_parts(Xt, y_tr, w_tr, present, C)
    print(f"fitted on {len(df_tr):,} training images from {df_tr['location'].nunique()} cameras, "
          f"{int(present.sum())} species", flush=True)

    # 2. reproduce validation before test is opened
    y_va = df_va["y"].to_numpy().astype(np.int64)
    pi, pp = predict(X_va, df_va, mu, sd, M, S, a.shrinkage, present)
    v_img, v_pool = macro_f1(y_va, pi, C), macro_f1(y_va, pp, C)
    print(f"validation: per image {v_img:.4f} (expected {a.expect_val_image}), "
          f"pooled {v_pool:.4f} (expected {a.expect_val_pooled})", flush=True)
    if a.val_only:
        cam_va = df_va["location"].to_numpy()
        (out / "val_results.json").write_text(json.dumps({
            "head": "linear discriminant", "shrinkage": a.shrinkage, "cache": str(tr_cache),
            "view": tr_cfg.get("view", "full frame"),
            "validation": {"per_image": scores_of(y_va, pi, cam_va, C),
                           "burst_pooled": scores_of(y_va, pp, cam_va, C)}}, indent=2))
        print(f"wrote {out / 'val_results.json'}; test not opened.")
        return
    for expected, got in ((a.expect_val_image, v_img), (a.expect_val_pooled, v_pool)):
        if expected is None:
            sys.exit("give --expect-val-image and --expect-val-pooled (from a --val-only run) before test is scored")
        if abs(got - expected) > a.tolerance:
            sys.exit("validation scores do not match the expected ones; the head differs. Test NOT scored.")

    # 3. test, once
    df_te, X_te = load_labelled(te_cache)
    assert df_te[SPLIT].eq("test").all(), "the test cache holds non-test rows"
    assert not set(df_te["file_name"]) & set(df["file_name"]), "a test image is in the train/val cache"
    assert not set(df_te["location"]) & set(df["location"]), "a test camera is in the train/val cache"
    (out / MARKER).write_text(time.strftime("%F %T") + "\n")
    y_te = df_te["y"].to_numpy().astype(np.int64)
    ti, tp = predict(X_te, df_te, mu, sd, M, S, a.shrinkage, present)
    cam = df_te["location"].to_numpy()

    def per_class(pred):
        f = []
        for c in range(C):
            t, p = y_te == c, pred == c
            n = t.sum()
            f.append(None if n == 0 else float(2 * (t & p).sum() / max(n + p.sum(), 1)))
        return f

    per_camera = []
    for c in np.unique(cam):
        m = cam == c
        per_camera.append({"camera": int(c), "n": int(m.sum()),
                           "macro_f1_present_image": macro_f1(y_te[m], ti[m], C),
                           "macro_f1_present_burst": macro_f1(y_te[m], tp[m], C)})
    per_camera.sort(key=lambda r: -r["n"])

    res = {
        "pipeline": {"backbone": tr_cfg["model"], "size": tr_cfg["size"], "features": tr_cfg["features"],
                     "view": tr_cfg.get("view", "full frame"), "crop_rule": tr_cfg.get("crop_rule"),
                     "head": "linear discriminant", "shrinkage": a.shrinkage,
                     "standardisation": "training images' mean and std", "burst_weighting": "each burst weighs 1",
                     "pooling": "mean discriminant score over a burst, argmax to every frame",
                     "fitted_on": "all training cameras of official_ood"},
        "validation_reproduced": {"per_image": v_img, "burst_pooled": v_pool},
        "test": {"per_image": scores_of(y_te, ti, cam, C), "burst_pooled": scores_of(y_te, tp, cam, C)},
        "test_per_class_f1": {"per_image": per_class(ti), "burst_pooled": per_class(tp),
                              "support": np.bincount(y_te, minlength=C).tolist()},
        "test_per_camera": per_camera,
        "caches": {"train": str(tr_cache), "test": str(te_cache),
                   "train_index_sha256": tr_cfg["index_sha256"], "test_index_sha256": te_cfg["index_sha256"]},
        "seconds": round(time.time() - t0, 1),
    }
    np.savez_compressed(out / "test_predictions.npz", file_name=df_te["file_name"].to_numpy(),
                        camera=cam, true=y_te, pred_image=ti, pred_burst=tp)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["test"], indent=2))
    print(f"wrote {out} in {res['seconds']}s")


if __name__ == "__main__":
    main()
