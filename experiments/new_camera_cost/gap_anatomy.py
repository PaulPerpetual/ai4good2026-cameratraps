"""Where does the remaining new-camera gap of the best model come from? Exploratory, CPU only.

    python gap_anatomy.py --gap results/gap_vitl14_crop_v1 --cache features/dinov2_vitl14_reg_448_crop \
        --repo . --out results/gap_anatomy_v1

Reads a gap_measure.py run's saved per-image predictions (unseen vs seen model on the same query
bursts, primary l2) and fits nothing. Training cameras only. Every number is descriptive: the
bootstrap resamples cameras with the fitted models held fixed. The run's query and support bursts
are rebuilt with gap_measure.py's own split rule and seeds, and the queries are asserted to equal
the saved ones.

  1. Species: per repeat, the macro-F1 gap is exactly the mean over that repeat's present species of
     (F1 seen - F1 unseen); contributions are averaged over repeats (asserted to sum to the gap).
  2. Time of day: the gap within day and within night queries ("night" = hour < 6 or >= 18, a
     proxy). Not an additive split of the gap.
  3. Cameras: image accuracy and burst accuracy changes per camera; each camera's contribution to
     the image-weighted accuracy gap, per repeat then averaged (asserted to sum to it).
     Concentration shares can exceed 100% when other cameras contribute negatively.
  4. A strict camera species list built from the labels of every image in the camera's labelled
     support: how often it would reject an incorrect unseen prediction, a correct one, and the
     query's true species. "Not observed in labelled support" does not mean a species cannot occur
     there, and rejecting a guess does not by itself produce the right answer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pilot_a import Data, macro_f1


def f1_per_class(y: np.ndarray, p: np.ndarray, C: int) -> np.ndarray:
    tp = np.bincount(y[y == p], minlength=C).astype(float)
    return 2 * tp / np.maximum(np.bincount(y, minlength=C) + np.bincount(p, minlength=C), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", required=True, help="gap_measure output folder (query_images.csv.gz, results.json)")
    ap.add_argument("--cache", required=True, help="the feature cache of that run, for metadata")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-classes", type=int, default=60)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0, help="gap_measure's --seed (folds and splits)")
    a = ap.parse_args()
    out = Path(a.out)
    assert not out.exists(), f"{out} exists; not overwriting"
    C = a.n_classes
    rng = np.random.default_rng(a.seed + 99)
    try:
        from iwildcam.data import load_task
        names = list(load_task(10, 5, require_files=False).classes)
    except Exception:                                  # names are a nicety
        names = [str(i) for i in range(C)]

    d = Data(Path(a.cache), Path(a.repo), C)
    q = pd.read_csv(Path(a.gap) / "query_images.csv.gz")
    reported = json.loads((Path(a.gap) / "results.json").read_text())
    args = reported["args"]
    assert args["seed"] == a.seed, "use the source run's seed"
    meta = d.img.set_index("file_name")
    q["hour"] = meta.loc[q["file_name"], "hour"].to_numpy()
    q["night"] = (q["hour"] < 6) | (q["hour"] >= 18)
    q["region"] = [d.region.get(c, "none") for c in q["camera"]]
    tr_bursts = np.bincount(d.b_y[d.b_fold == "train"], minlength=C)
    b_id = d.img.groupby(d.burst)["burst_id"].first().to_numpy()
    burst_label = pd.Series(d.b_y, index=b_id)                     # majority label per burst
    first_label = d.img.groupby(d.burst)["y"].first().to_numpy()
    mixed = int((first_label != d.b_y).sum())                     # bursts whose first image is not the majority
    l2 = reported["primary_l2"]

    # gap_measure.py's split rule, unchanged, to rebuild each repeat's support bursts.
    times = d.img.assign(t=pd.to_datetime(d.img["datetime"], errors="coerce")).groupby(d.burst)["t"]
    b_time, b_end = times.min().to_numpy(), times.max().to_numpy()
    b_timed = ~(np.isnat(b_time) | np.isnat(b_end)) & ~times.apply(lambda t: t.isna().any()).to_numpy()

    def split_bursts(split: str, seed: int):
        r = np.random.default_rng(seed)
        qq, sup = np.zeros(len(d.b_y), dtype=bool), np.zeros(len(d.b_y), dtype=bool)
        for c in d.train_cams:
            idx = np.flatnonzero(d.b_cam == c)
            if split == "later":
                idx = idx[b_timed[idx]]
                idx = idx[np.lexsort((b_end[idx], b_time[idx]))]
            else:
                idx = r.permutation(idx)
            if len(idx) < 2:
                continue
            cut = len(idx) - len(idx) // 2
            s_idx, q_idx = idx[:cut], idx[cut:]
            if split == "later":
                s_idx = s_idx[b_end[s_idx] < b_time[q_idx].min()]
                if len(s_idx) == 0:
                    continue
                assert b_end[s_idx].max() < b_time[q_idx].min()
            qq[q_idx], sup[s_idx] = True, True
        return qq, sup

    res = {"source": str(a.gap), "bursts_whose_first_image_label_differs_from_the_majority": mixed, "notes": [
        "Exploratory and descriptive; training cameras only; nothing fitted.",
        "Bootstrap over cameras with the fitted models held fixed: no training uncertainty.",
        "Night = hour < 6 or >= 18, a time-of-day proxy. Time of day and region do not partition the gap additively.",
        "Species and camera contributions are exact per-repeat decompositions averaged over repeats.",
        "Concentration shares can exceed 100% when other cameras or species contribute negatively.",
        "A support-derived species list rejects species not observed in labelled support; that is not evidence "
        "they cannot occur, and rejecting a guess does not by itself produce the correct answer."]}
    per_cam_rows, species_rows = [], []
    for split in ("random", "later"):
        part = q[q["split"] == split]
        reps = sorted(part["repeat"].unique())
        groups = {r: g.reset_index(drop=True) for r, g in part.groupby("repeat")}
        for kind in ("burst", "image"):                # integrity: the run's own numbers
            u = np.mean([macro_f1(g["y"].to_numpy(), g[f"pred_unseen_{kind}"].to_numpy(), C) for g in groups.values()])
            s = np.mean([macro_f1(g["y"].to_numpy(), g[f"pred_seen_{kind}"].to_numpy(), C) for g in groups.values()])
            rep_ = reported["results"][f"{split} | l2={l2:g} | all query images"]["pooled" if kind == "burst" else "per_image"]
            assert abs(u - rep_["macro_f1_unseen"]) < 1e-3 and abs(s - rep_["macro_f1_seen"]) < 1e-3, (split, kind, u, s, rep_)
        Y = {r: g["y"].to_numpy() for r, g in groups.items()}
        PU = {r: g["pred_unseen_burst"].to_numpy() for r, g in groups.items()}
        PS = {r: g["pred_seen_burst"].to_numpy() for r, g in groups.items()}
        CAM = {r: g["camera"].to_numpy() for r, g in groups.items()}
        gaps = {r: macro_f1(Y[r], PS[r], C) - macro_f1(Y[r], PU[r], C) for r in reps}
        gap = float(np.mean(list(gaps.values())))
        entry = {"repeats": len(reps), "pooled_macro_f1_gap": round(gap, 4)}

        # 1. species, per repeat then averaged
        contrib = np.zeros(C)
        n_q = np.zeros(C)
        for r in reps:
            pres = np.unique(Y[r])
            dF = f1_per_class(Y[r], PS[r], C) - f1_per_class(Y[r], PU[r], C)
            cr = np.zeros(C)
            cr[pres] = dF[pres] / len(pres)
            assert abs(cr.sum() - gaps[r]) < 1e-9
            contrib += cr / len(reps)
            n_q += np.bincount(Y[r], minlength=C) / len(reps)
        assert abs(contrib.sum() - gap) < 1e-9
        seen_any = np.flatnonzero(n_q > 0)
        bins = [(0, 20, "under 20"), (20, 50, "20-49"), (50, 150, "50-149"), (150, 10**9, "150 or more")]
        entry["species"] = {
            "present_in_any_repeat": int(len(seen_any)),
            "by_training_bursts": {lab: {"species": int(((tr_bursts[seen_any] >= lo) & (tr_bursts[seen_any] < hi)).sum()),
                                         "gap_points": round(float(contrib[seen_any][(tr_bursts[seen_any] >= lo) & (tr_bursts[seen_any] < hi)].sum()), 4)}
                                   for lo, hi, lab in bins},
            "positive_negative_zero_contributions": [int((contrib[seen_any] > 1e-12).sum()), int((contrib[seen_any] < -1e-12).sum()),
                                                     int((np.abs(contrib[seen_any]) <= 1e-12).sum())],
            "top_10": [{"species": names[c], "gap_points": round(float(contrib[c]), 4),
                        "query_images_per_repeat": round(float(n_q[c]), 1), "training_bursts": int(tr_bursts[c])}
                       for c in seen_any[np.argsort(-contrib[seen_any])][:10]],
            "share_of_gap_from_top_5": round(float(np.sort(contrib[seen_any])[::-1][:5].sum() / gap), 3) if gap else None}
        species_rows.append(pd.DataFrame({"split": split, "species": [names[c] for c in seen_any], "gap_points": contrib[seen_any],
                                          "query_images_per_repeat": n_q[seen_any], "training_bursts": tr_bursts[seen_any]}))

        # 2. time of day
        tod = {}
        for name, flag in (("day", False), ("night", True)):
            by_rep = []
            for r in reps:
                m = (groups[r]["night"] == flag).to_numpy()
                by_rep.append((Y[r][m], PS[r][m], PU[r][m], CAM[r][m]))
            cl = np.array(sorted(set(np.concatenate([b[3] for b in by_rep]))))
            idx = [{c: np.flatnonzero(cm == c) for c in cl} for *_, cm in by_rep]
            val = np.mean([macro_f1(yy, ps, C) - macro_f1(yy, pu, C) for yy, ps, pu, _ in by_rep])
            boots = []
            for _ in range(a.bootstrap):
                draw = rng.choice(cl, len(cl))
                vs = []
                for (yy, ps, pu, _), ix in zip(by_rep, idx):
                    j = np.concatenate([ix[c] for c in draw])
                    vs.append(macro_f1(yy[j], ps[j], C) - macro_f1(yy[j], pu[j], C))
                boots.append(np.mean(vs))
            tod[name] = {"macro_f1_gap": round(float(val), 4),
                         "ci95_descriptive": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
                         "share_of_query_images": round(float(np.mean([(groups[r]["night"] == flag).mean() for r in reps])), 3),
                         "image_accuracy_unseen": round(float(np.mean([(b[2] == b[0]).mean() for b in by_rep])), 4),
                         "image_accuracy_seen": round(float(np.mean([(b[1] == b[0]).mean() for b in by_rep])), 4)}
        entry["time_of_day"] = tod

        # 3. cameras: contributions per repeat, then averaged
        rows = []
        for r in reps:
            g = groups[r].assign(img_gain=(PS[r] == Y[r]).astype(float) - (PU[r] == Y[r]).astype(float),
                                 img_base=(PU[r] == Y[r]).astype(float))
            n_tot = len(g)
            bt = g.groupby("burst_id").agg(camera=("camera", "first"),
                                           pu=("pred_unseen_burst", "first"), ps=("pred_seen_burst", "first"))
            bt["y"] = burst_label.loc[bt.index].to_numpy()          # majority label, as d.b_y
            bt["b_gain"] = (bt["ps"] == bt["y"]).astype(float) - (bt["pu"] == bt["y"]).astype(float)
            pc_r = g.groupby("camera").agg(image_gain=("img_gain", "mean"), image_base=("img_base", "mean"),
                                           images=("y", "size"), region=("region", "first"))
            pc_r["burst_gain"] = bt.groupby("camera")["b_gain"].mean()
            pc_r["contribution"] = g.groupby("camera")["img_gain"].sum() / n_tot
            assert abs(pc_r["contribution"].sum() - g["img_gain"].mean()) < 1e-9
            rows.append(pc_r.assign(repeat=r))
        cr = pd.concat(rows)
        pc = cr.groupby("camera").agg(image_gain=("image_gain", "mean"), burst_gain=("burst_gain", "mean"),
                                      image_base=("image_base", "mean"), images=("images", "mean"),
                                      region=("region", "first"))
        pc["contribution"] = cr.groupby("camera")["contribution"].sum() / len(reps)
        acc_gap = float(np.mean([((PS[r] == Y[r]).astype(float) - (PU[r] == Y[r]).astype(float)).mean() for r in reps]))
        assert abs(pc["contribution"].sum() - acc_gap) < 1e-9
        srt = pc["contribution"].sort_values(ascending=False)
        n10 = max(1, int(round(0.1 * len(pc))))
        loo = [np.mean([macro_f1(Y[r][CAM[r] != c0], PS[r][CAM[r] != c0], C)
                        - macro_f1(Y[r][CAM[r] != c0], PU[r][CAM[r] != c0], C) for r in reps]) for c0 in pc.index]
        entry["cameras"] = {
            "cameras": int(len(pc)), "image_accuracy_gap": round(acc_gap, 4),
            "cameras_with_image_accuracy_gain_>0_=0_<0": [int((pc["image_gain"] > 0).sum()), int((pc["image_gain"] == 0).sum()),
                                                          int((pc["image_gain"] < 0).sum())],
            f"share_of_image_accuracy_gap_from_top_{n10}_cameras": round(float(srt.iloc[:n10].sum() / acc_gap), 3) if acc_gap else None,
            "by_region": {reg: {"cameras": int((pc["region"] == reg).sum()),
                                "image_accuracy_gap_points": round(float(pc.loc[pc["region"] == reg, "contribution"].sum()), 4)}
                          for reg in sorted(pc["region"].unique())},
            "leave_one_camera_out_macro_f1_gap": {"min": round(float(min(loo)), 4), "max": round(float(max(loo)), 4)}}
        per_cam_rows.append(pc.assign(split=split).reset_index())

        # 4. a strict species list from each camera's labelled support (every image label)
        props = {k: [] for k in ("rejects_incorrect_unseen_prediction", "rejects_correct_unseen_prediction",
                                 "true_species_not_observed_in_support", "rejects_incorrect_among_errors_the_seen_model_fixes")}
        counts = {k: 0 for k in ("unseen_errors", "unseen_correct", "query_images")}
        for r in reps:
            qq, sup = split_bursts(split, a.seed + 10 * r + 1)
            assert set(b_id[qq]) == set(groups[r]["burst_id"]), f"rebuilt queries differ for {split}/{r}"
            sup_img = sup[d.burst]
            lists = pd.Series(d.y[sup_img]).groupby(d.cam[sup_img]).agg(lambda s: set(s.tolist())).to_dict()
            not_obs = lambda species: np.array([s_ not in lists.get(c, set()) for s_, c in zip(species, CAM[r])])
            rej_pred, rej_true = not_obs(PU[r]), not_obs(Y[r])
            wrong, right = PU[r] != Y[r], PU[r] == Y[r]
            fixed = wrong & (PS[r] == Y[r])
            props["rejects_incorrect_unseen_prediction"].append((rej_pred & wrong).sum() / max(wrong.sum(), 1))
            props["rejects_correct_unseen_prediction"].append((rej_pred & right).sum() / max(right.sum(), 1))
            props["true_species_not_observed_in_support"].append(rej_true.mean())
            props["rejects_incorrect_among_errors_the_seen_model_fixes"].append((rej_pred & fixed).sum() / max(fixed.sum(), 1))
            counts["unseen_errors"] += int(wrong.sum()); counts["unseen_correct"] += int(right.sum()); counts["query_images"] += len(wrong)
        entry["support_species_list"] = {**{k: round(float(np.mean(v)), 3) for k, v in props.items()},
                                         "image_repeat_occurrences": counts}
        res[split] = entry

    out.mkdir(parents=True)
    pd.concat(per_cam_rows).to_csv(out / "per_camera.csv", index=False)
    pd.concat(species_rows).to_csv(out / "per_species.csv", index=False)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
