"""Write the compact prediction files in predictions/ from the original result folders.

Run once, by whoever has the original runs (they were made on the group's GPU node from
cached features that are not part of this repository):

    uv run python experiments/new_camera/make_predictions.py /path/to/pilot_a/results

Keeps only what `verify.py` needs: the predicted class index (as in
`iwildcam.data.load_task().classes`) of every scored query photo, for the settings the paper
reports. True species are not stored; `verify.py` takes them from data/metadata.csv.gz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "predictions"

# Table: encoder and input -> original run folder (random-half queries, l2 = 0.01).
ENCODERS = {
    "dinov2b_whole": "gap_vitb14_v2",
    "dinov2l_whole": "gap_vitl14_v1",
    "dinov2l_crop": "gap_vitl14_crop_v1",
    "resnet50_whole": "gap_resnet50_v1",
    "resnet50_crop": "gap_resnet50_crop_v1",
    "bioclip_whole": "gap_bioclip_whole_v1",
    "bioclip_crop": "gap_bioclip_crop_v1",
}


def random_queries(results: Path) -> pd.DataFrame:
    """Burst predictions without and with labels from the camera, for every encoder."""
    frames = []
    for name, folder in ENCODERS.items():
        q = pd.read_csv(results / folder / "query_images.csv.gz")
        q = q[q.split == "random"].set_index(["repeat", "file_name"])
        frames.append(q[["pred_unseen_burst", "pred_seen_burst"]].set_axis(
            [f"{name}_without", f"{name}_with"], axis=1))
    out = pd.concat(frames, axis=1)
    assert not out.isna().any().any(), "the encoders were not scored on the same queries"
    return out.reset_index()


def species_matched(results: Path) -> pd.DataFrame:
    """Chronological queries with a 24 h buffer, scored photos only, DINOv2-L whole photos."""
    cols = {"vitl|U|burst": "without", "vitl|S_match|burst": "species_matched",
            "vitl|S_rand|burst": "random_swap"}
    q = pd.read_csv(results / "decompose_v1" / "query_images.csv.gz",
                    usecols=["split", "repeat", "file_name", "scored", *cols])
    q = q[(q.split == "later_far") & q.scored]
    return q[["repeat", "file_name", *cols]].rename(columns=cols)


def label_budget(results: Path, metadata: Path) -> pd.DataFrame:
    """Up to k labelled bursts per camera, DINOv2-L crops, cameras with at least one eligible burst."""
    plans = pd.read_csv(results / "budget_v1" / "plans.csv.gz")
    camera_of = (pd.read_csv(metadata, usecols=["burst_id", "location"])
                 .drop_duplicates("burst_id").set_index("burst_id").location)
    cameras = set(camera_of.loc[plans.loc[plans.role == "labelled_1", "burst_id"]])
    q = pd.read_csv(results / "budget_v1" / "query_images.csv.gz")
    q = q[q.camera.isin(cameras)]
    arms = {"U": "without", "ADD_1": "add_1", "ADD_8": "add_8", "ADD_32": "add_32"}
    rows = [q[["file_name"] + [f"vitl_crop|{r}|{a}|burst" for a in arms]]
            .set_axis(["file_name", *arms.values()], axis=1).assign(repeat=r) for r in range(3)]
    out = pd.concat(rows)
    expected = json.loads((results / "budget_v1" / "results.json").read_text())
    assert out.file_name.nunique() == expected["results"][
        "up to k labels, cameras with >= 1 eligible burst | pooled"]["images"]
    return out[["repeat", "file_name", *arms.values()]]


def validation(results: Path) -> pd.DataFrame:
    """Validation cameras: up to eight random labelled bursts per camera, DINOv2-L crops."""
    q = pd.read_csv(results / "val_select_v1" / "query_images.csv.gz")
    arms = {"U": "without", "random_8": "add_8"}
    rows = [q[["file_name"] + [f"vitl_crop|{r}|{a}|burst" for a in arms]]
            .set_axis(["file_name", *arms.values()], axis=1).assign(repeat=r) for r in range(3)]
    return pd.concat(rows)[["repeat", "file_name", *arms.values()]]


def main() -> None:
    results = Path(sys.argv[1])
    metadata = HERE.parent.parent / "data" / "metadata.csv.gz"
    OUT.mkdir(exist_ok=True)
    for name, frame in [("random_queries", random_queries(results)),
                        ("species_matched", species_matched(results)),
                        ("label_budget", label_budget(results, metadata)),
                        ("validation", validation(results))]:
        frame.to_csv(OUT / f"{name}.csv.gz", index=False)
        print(f"{name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
