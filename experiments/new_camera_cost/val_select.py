"""Re-check of Run 11's lead on the validation cameras: label the most uncertain burst first?

    python val_select.py --cache vitl_crop=features/dinov2_vitl14_reg_448_crop --cache resnet_crop=... \
        --primary vitl_crop --repo . --out results/val_select_v1 --device cuda

A pre-specified replication on cameras other than those where the lead was found: the 32
validation cameras of `official_ood`. They were used for model selection in Runs 1-5 and are
therefore not untouched; they were not used in Runs 8-11. Test cameras are not used.

The source model is trained on every training-camera burst. Each validation camera is split in
time as in gap_budget.py's "later_far": its later half of bursts are queries, and its eligible
support is every burst that ends at least --far-hours before its first query. Up to k eligible
bursts per validation camera are labelled and added to the training bursts (ADD), all cameras
at once, so the head is shared.

  U          training bursts only.
  random     a random order of each camera's eligible bursts (--repeats orders).
  spread     k-center greedy over burst-mean features standardised as for U, starting from
             random's first burst, so spread_1 = random_1 (checked).
  uncertain  highest entropy first of U's burst-pooled prediction; deterministic, fitted once.

Selection uses U (fitted on training bursts only) and the eligible support frames only; query
frames enter neither selection, nor scaling, nor fitting. As in Run 11, each ADD model refits its
feature scaling on its own training images. Scored: the query images of cameras with at least one
eligible burst, the same for every arm; bootstrap over those cameras.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pilot_a import Data, gpu_is_free, macro_f1, pool
from val_compare import fit_linear

BUDGETS = (1, 2, 4, 8)
SELECTORS = ("random", "spread", "uncertain")
MARGIN = 0.01


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", action="append", required=True, help="name=folder; repeat for each feature set")
    ap.add_argument("--primary", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-classes", type=int, default=60)
    ap.add_argument("--l2", type=float, default=0.01)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--far-hours", type=float, default=24.0)
    ap.add_argument("--primary-k", type=int, default=1)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--bootstrap", type=int, default=2000, help="for the primary table; the per-image table gets a fifth")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--max-minutes", type=float, default=45)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    caches = dict(c.split("=", 1) for c in a.cache)
    names = list(caches)
    assert a.primary in caches and a.primary_k in BUDGETS
    out = Path(a.out)
    if out.exists():
        print(f"{out} exists; not overwriting")
        sys.exit(6)
    t0 = time.time()
    torch.set_num_threads(a.threads)
    if a.device == "cuda" and not gpu_is_free():
        print("GPU is in use; not starting")
        sys.exit(2)
    d = Data(Path(caches[names[0]]), Path(a.repo), a.n_classes)
    C = d.C

    tr_set = d.b_fold == "train"
    times = d.img.assign(t=pd.to_datetime(d.img["datetime"], errors="coerce")).groupby(d.burst)["t"]
    b_time, b_end = times.min().to_numpy(), times.max().to_numpy()
    b_timed = ~(np.isnat(b_time) | np.isnat(b_end)) & ~times.apply(lambda t: t.isna().any()).to_numpy()
    b_id = d.img.groupby(d.burst)["burst_id"].first().to_numpy()

    # Validation cameras, split in time exactly as gap_budget.py splits training cameras.
    q = np.zeros(len(d.b_y), dtype=bool)
    elig = np.zeros(len(d.b_y), dtype=bool)
    h = np.timedelta64(int(a.far_hours * 3600), "s")
    for c in d.val_cams:
        idx = np.flatnonzero(d.b_cam == c)
        idx = idx[b_timed[idx]]
        idx = idx[np.lexsort((b_end[idx], b_time[idx]))]
        if len(idx) < 2:
            continue
        cut = len(idx) - len(idx) // 2
        s_idx, q_idx = idx[:cut], idx[cut:]
        s_idx = s_idx[b_end[s_idx] < b_time[q_idx].min()]
        if len(s_idx) == 0:
            continue
        q[q_idx] = True
        elig[s_idx[b_end[s_idx] <= b_time[q_idx].min() - h]] = True
    assert not (q & tr_set).any() and not (elig & tr_set).any() and not (q & elig).any()
    n_elig = {c: int((elig & (d.b_cam == c)).sum()) for c in d.val_cams}
    cams_any = np.array([c for c in d.val_cams if n_elig[c] >= 1])
    ranked = {}
    for rep in range(a.repeats):
        r_order = np.random.default_rng(a.seed + 500 + rep)
        ranked[rep] = {c: r_order.permutation(np.flatnonzero(elig & (d.b_cam == c))) for c in cams_any}

    def spread_order(first: int, cand: np.ndarray, F: np.ndarray) -> np.ndarray:
        """k-center greedy over the rows of F (one per candidate burst), starting from `first`."""
        chosen = [int(np.flatnonzero(cand == first)[0])]
        dmin = np.linalg.norm(F - F[chosen[0]], axis=1)
        for _ in range(min(len(cand), max(BUDGETS)) - 1):
            dmin[chosen] = -1
            nxt = int(dmin.argmax())
            chosen.append(nxt)
            dmin = np.minimum(dmin, np.linalg.norm(F - F[nxt], axis=1))
        return cand[np.array(chosen)]

    arms = ["U"] + [f"{s}_{k}" for s in SELECTORS for k in BUDGETS]
    qs = q & np.isin(d.b_cam, cams_any)                  # scored query bursts
    qi = qs[d.burst]
    q_idx = np.flatnonzero(qs)
    preds, fits, plan_rows = {}, [], []
    ref = {"file_name": d.img["file_name"].to_numpy(), "burst": d.burst.copy(), "y": d.y.copy()}

    def fit(X, train_b, dd, tag):
        if a.device == "cuda" and not gpu_is_free():
            print("another job is on the GPU; stopping. Nothing is saved, re-run later.")
            sys.exit(4)
        tr_img = train_b[dd.burst]
        mu, sd = X[tr_img].mean(0), X[tr_img].std(0) + 1e-6
        W, b, diag = fit_linear((X[tr_img] - mu) / sd, dd.y[tr_img], dd.w[tr_img], a.l2, C, a.max_iter, a.device)
        assert np.isfinite(W).all() and np.isfinite(b).all(), f"non-finite weights {tag}"
        fits.append(dict(diag, **tag))
        return mu, sd, W, b

    for ci, name in enumerate(names):
        dd = d if ci == 0 else Data(Path(caches[name]), Path(a.repo), a.n_classes)
        assert (dd.img["file_name"].to_numpy() == ref["file_name"]).all() and (dd.burst == ref["burst"]).all() \
            and (dd.y == ref["y"]).all(), f"{name}: images, bursts or labels differ"
        X = dd.X
        local = np.searchsorted(q_idx, dd.burst[qi])
        mu, sd, W, b = fit(X, tr_set, dd, {"set": name, "arm": "U"})
        outs = {(rep, "U"): ((X[qi] - mu) / sd) @ W + b for rep in range(a.repeats)}
        # U's view of the eligible support bursts only
        el_idx = np.flatnonzero(elig)
        eli = elig[dd.burst]
        Z = (X[eli] - mu) / sd
        loc_e = np.searchsorted(el_idx, dd.burst[eli])
        F = pool(Z, loc_e, len(el_idx))
        pl = pool(Z @ W + b, loc_e, len(el_idx))
        pz = np.exp(pl - pl.max(1, keepdims=True))
        pz /= pz.sum(1, keepdims=True)
        ent = -(pz * np.log(np.maximum(pz, 1e-12))).sum(1)
        pos_of = {bi: j for j, bi in enumerate(el_idx)}
        orders = {}
        for rep in range(a.repeats):
            for c in cams_any:
                rk = ranked[rep][c]
                rows = np.array([pos_of[bi] for bi in rk])
                orders[("random", rep, c)] = rk
                orders[("spread", rep, c)] = spread_order(rk[0], rk, F[rows])
                if rep == 0:
                    orders[("uncertain", 0, c)] = rk[np.lexsort((np.arange(len(rk)), -ent[rows]))]
        for sel in SELECTORS:
            for k in BUDGETS:
                for rep in range(a.repeats):
                    if sel == "uncertain" and rep > 0:
                        outs[(rep, f"{sel}_{k}")] = outs[(0, f"{sel}_{k}")]
                        continue
                    s_k = np.zeros_like(q)
                    for c in cams_any:
                        s_k[orders[(sel, rep, c)][:k]] = True
                    assert not (s_k & ~elig).any() and not ((tr_set | s_k) & q).any()
                    plan_rows.append(pd.DataFrame({"set": name, "selector": sel, "k": k, "repeat": rep, "burst_id": b_id[s_k]}))
                    m2, s2, W2, b2 = fit(X, tr_set | s_k, dd, {"set": name, "arm": f"{sel}_{k}", "repeat": rep})
                    outs[(rep, f"{sel}_{k}")] = ((X[qi] - m2) / s2) @ W2 + b2
        for (rep, arm), s in outs.items():
            assert np.isfinite(s).all(), f"non-finite scores {name} {arm}"
            for kind, p in (("image", s.argmax(1)), ("burst", pool(s, local, len(q_idx)).argmax(1)[local])):
                preds[(name, rep, arm, kind)] = p.astype(np.int16)
        print(f"  {name} done  {time.time() - t0:5.0f}s  {sum(x['set'] == name for x in fits)} fits, "
              f"{sum(x['hit_cap'] for x in fits if x['set'] == name)} reached a cap", flush=True)
        if a.max_minutes and (time.time() - t0) / (ci + 1) * len(names) * 1.15 > a.max_minutes * 60:
            print(f"projected time exceeds --max-minutes {a.max_minutes:.0f}; stopping.")
            sys.exit(3)
        if ci:
            del dd, X

    checks = {f"{n} {rep} spread_1 vs random_1": int((preds[(n, rep, "spread_1", "image")]
                                                     != preds[(n, rep, "random_1", "image")]).sum())
              for n in names for rep in range(a.repeats)}
    if any(checks.values()):
        out.mkdir(parents=True)
        (out / "reproduction_failure.json").write_text(json.dumps(checks, indent=2))
        print(f"spread_1 differs from random_1: {checks}. Stopping.")
        sys.exit(7)

    # --- scoring ---------------------------------------------------------------------------------
    brng = np.random.default_rng(a.seed + 5)
    y, cam = d.y[qi], d.cam[qi]
    cams = np.unique(cam)
    by_cam = {c: np.flatnonzero(cam == c) for c in cams}

    def table(kind: str, n_boot: int) -> dict:
        keys = [(n, arm) for n in names for arm in arms]

        def f1s(ix):
            return np.array([np.mean([macro_f1(y[ix], preds[(n, rep, arm, kind)][ix], C) for rep in range(a.repeats)])
                             for n, arm in keys])

        point = f1s(np.arange(len(y)))
        boot = np.empty((n_boot, len(keys)))
        for i in range(n_boot):
            boot[i] = f1s(np.concatenate([by_cam[c] for c in brng.choice(cams, len(cams))]))
        col = {k_: j for j, k_ in enumerate(keys)}

        def diff(n, x, y_):
            bv = boot[:, col[(n, x)]] - boot[:, col[(n, y_)]]
            return {"value": round(float(point[col[(n, x)]] - point[col[(n, y_)]]), 4),
                    "ci95": [round(float(np.percentile(bv, 2.5)), 4), round(float(np.percentile(bv, 97.5)), 4)]}

        res = {"cameras": int(len(cams)), "images": int(len(y)), "bursts": int(len(q_idx)),
               "species": int(len(np.unique(y))), "bootstrap_resamples": n_boot, "sets": {}}
        for n in names:
            r_ = {"macro_f1": {arm: round(float(point[col[(n, arm)]]), 4) for arm in arms}}
            for k in BUDGETS:
                for sel in SELECTORS:
                    r_[f"gain_{sel}_{k}"] = diff(n, f"{sel}_{k}", "U")
                for sel in ("uncertain", "spread"):
                    r_[f"{sel}_minus_random_{k}"] = diff(n, f"{sel}_{k}", f"random_{k}")
            res["sets"][n] = r_
        return res

    results = {"pooled": table("burst", a.bootstrap), "per image": table("image", a.bootstrap // 5)}
    g = results["pooled"]["sets"][a.primary][f"uncertain_minus_random_{a.primary_k}"]
    lo, hi = g["ci95"]
    verdict = (f"supported: labelling the most uncertain burst beats a random one at k={a.primary_k}, estimate >= one point, interval above zero"
               if g["value"] >= MARGIN and lo > 0 else
               "not supported: a one-point advantage of the most uncertain burst is not supported" if hi < MARGIN
               else "inconclusive")
    more_than_k = {k: round(float(np.mean([n_elig[c] > k for c in cams_any])), 3) for k in BUDGETS}

    out.mkdir(parents=True)
    pd.DataFrame({"file_name": ref["file_name"][qi], "camera": cam, "y": y,
                  **{f"{n}|{rep}|{arm}|{k}": preds[(n, rep, arm, k)]
                     for n in names for rep in range(a.repeats) for arm in arms for k in ("image", "burst")}}
                 ).to_csv(out / "query_images.csv.gz", index=False)
    pd.concat(plan_rows).to_csv(out / "plans.csv.gz", index=False)
    (out / "fits.json").write_text(json.dumps(fits, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    res = {"primary": {"set": a.primary, "contrast": f"uncertain_{a.primary_k} - random_{a.primary_k}, pooled",
                       "margin": MARGIN, "value": g["value"], "ci95": g["ci95"], "verdict": verdict},
           "results": results, "share_of_cameras_with_more_than_k_candidates": more_than_k,
           "eligible_bursts_per_camera": {str(c): n_elig[c] for c in cams_any}, "checks": checks,
           "optimisation": {"fits": len(fits), "reached_a_cap": sum(x["hit_cap"] for x in fits),
                            "max_grad": max(x["grad_max"] for x in fits), "all_fits": "fits.json"},
           "notes": ["Validation cameras: a pre-specified replication on cameras other than the discovery cameras; "
                     "they were used for model selection in Runs 1-5, so they are not untouched.",
                     "Labels are added at every validation camera at once (shared head), not one camera alone.",
                     "Selection uses U and the eligible support frames only; queries enter neither selection, scaling nor fitting."],
           "seconds": round(time.time() - t0, 1), "args": vars(a)}
    (out / "results.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"primary ({a.primary}, uncertain - random at k={a.primary_k}): {g['value']:+.3f} ({lo:+.3f} to {hi:+.3f}) -> {verdict}")
    print("share of cameras with more than k candidates:", more_than_k)
    for key, t in results.items():
        print(f"\n{key}: {t['cameras']} cameras, {t['bursts']} bursts, {t['species']} species")
        for n, s in t["sets"].items():
            print(f"  {n}: U {s['macro_f1']['U']:.3f}")
            for k in BUDGETS:
                print(f"    k={k} " + "  ".join(f"{sel} {s[f'gain_{sel}_{k}']['value']:+.3f}" for sel in SELECTORS)
                      + f"  unc-rand {s[f'uncertain_minus_random_{k}']['value']:+.3f} {s[f'uncertain_minus_random_{k}']['ci95']}"
                      + f"  spread-rand {s[f'spread_minus_random_{k}']['value']:+.3f} {s[f'spread_minus_random_{k}']['ci95']}")
    print(f"\noptimisation: {res['optimisation']['fits']} fits, {res['optimisation']['reached_a_cap']} reached a cap")


if __name__ == "__main__":
    main()
