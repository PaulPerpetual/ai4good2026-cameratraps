"""Loading the task, the image files, and the datasets built on top of them.

`load_task` is the entry point. It returns a `Task`: the labelled images, the class set,
and the `empty` frames kept separately as unlabelled data.

Two rules hold throughout:

1. **The class set comes from the full metadata, not from the files on disk.** Which
   images you happen to have prepared must not change what the classes are.
2. **`empty` frames are not part of the labelled task.** A third of the images contain no
   animal. They are handed back unlabelled by `unlabelled_frames`, for adaptation methods.

The two evaluation folds are shipped as columns of the metadata rather than computed
here, so every student gets the same partition however much of the archive they have
prepared. `load_fold` reads them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from iwildcam.protocol import ORIGINALS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

EMPTY = "empty"

# Annotator fallbacks and camera-operation markers, not animals: not a visual category a
# model can learn, so each would score near zero and depress macro F1 for a reason
# unrelated to transfer. WILDS drops exactly these categories too.
JUNK_CATEGORIES = {"motorcycle", "unknown", "unidentifiable", "misfire", "start", "end"}


def _is_junk(category: pd.Series) -> pd.Series:
    """True where `category` is in `JUNK_CATEGORIES` or starts with `"unknown "`."""
    return category.isin(JUNK_CATEGORIES) | category.str.startswith("unknown ")


@dataclass
class Task:
    """The labelled task and the unlabelled pool, kept apart.

    Attributes:
        df: one row per labelled image, with `y` as the class index. `empty` frames and
            junk categories are already removed.
        empty: the `empty` frames, carrying no species label.
        classes: species names; `classes[y]` is the name of class `y`.
        image_dir: folder the JPEGs are read from.
    """

    df: pd.DataFrame           # labelled rows: one per image, `empty` and junk removed
    empty: pd.DataFrame        # the unlabelled pool: `empty` frames, no species label
    classes: list[str]         # index -> species name
    image_dir: Path

    @property
    def n_classes(self) -> int:
        """Number of species."""
        return len(self.classes)

    @property
    def y(self) -> np.ndarray:
        """Class index of every labelled image."""
        return self.df["y"].to_numpy()

    @property
    def camera(self) -> np.ndarray:
        """Camera id of every labelled image. Stored in the `location` column."""
        return self.df["location"].to_numpy()

    def cameras(self) -> np.ndarray:
        """The distinct camera ids in the task, sorted."""
        return np.unique(self.camera)

    @property
    def n_domains(self) -> int:
        """Number of distinct cameras. Size a domain classifier head to this."""
        return len(self.cameras())

    @property
    def domain(self) -> np.ndarray:
        """The camera of each image as an index in `0..n_domains-1`.

        Camera ids themselves are sparse, so they cannot be used as classifier targets.
        The mapping is fixed for the whole task, so a camera has the same index in train,
        val and test.
        """
        return np.searchsorted(self.cameras(), self.camera)

    @property
    def burst_col(self) -> str:
        """Name of the column holding the burst id splits must not break.

        Raises:
            KeyError: if the metadata has no `burst_id`. `seq_id` is not a substitute --
                it is the raw camera sequence, capped at 10 frames, so one burst spans
                several of them and splitting on it would leak near-duplicate frames.
        """
        if "burst_id" not in self.df.columns:
            raise KeyError("metadata has no `burst_id` column")
        return "burst_id"

    def summary(self) -> str:
        """One line: image, species, camera and burst counts."""
        return (f"{len(self.df):,} labelled images, {self.n_classes} species, "
                f"{self.df['location'].nunique()} cameras, "
                f"{self.df[self.burst_col].nunique():,} bursts; "
                f"{len(self.empty):,} unlabelled empty frames "
                f"from {self.empty['location'].nunique()} cameras")


METADATA = DATA / "metadata.csv.gz"


def load_metadata(path: Path | None = None) -> pd.DataFrame:
    """Read the metadata table: one row per image, including the `empty` frames.

    Args:
        path: metadata file to read. Defaults to the shipped `data/metadata.csv.gz`.

    Returns:
        DataFrame with `file_name`, `location`, `category`, `datetime`, `burst_id` and
        the EXIF columns. 201,399 rows.

        `burst_id` is the unit a split must not break. `seq_id` is the raw sequence the
        camera recorded, capped at 10 frames, so one burst usually spans several of them;
        it is kept for reference and nothing here splits on it. `official_ood` and
        `random_burst` hold this image's split -- train, val or test -- for each fold.
    """
    return pd.read_csv(path or METADATA, parse_dates=["datetime", "date"])


def load_task(min_per_camera: int = 10, min_cameras: int = 5,
              metadata: Path | None = None, image_dir: Path | str | None = None,
              require_files: bool = True) -> Task:
    """Build the labelled task from the metadata and a folder of JPEGs.

    A species joins the class set if at least `min_cameras` distinct cameras saw it at
    least `min_per_camera` times. The defaults give 60 species; `(1, 1)` keeps them all.
    The class set is decided before any file check, so it does not depend on how many
    images you have prepared.

    Args:
        min_per_camera: images a camera needs before it counts for a species.
        min_cameras: cameras a species needs to join the class set.
        metadata: metadata file to read. Defaults to the shipped one.
        image_dir: folder holding the JPEGs. Defaults to `protocol.ORIGINALS`.
        require_files: drop images missing from `image_dir`. Set False to inspect the
            metadata with no images on disk.

    Returns:
        A `Task`.

    Raises:
        FileNotFoundError: if `require_files` and `image_dir` does not exist.
    """
    img_dir = Path(image_dir) if image_dir else ORIGINALS
    df = load_metadata(metadata)

    full_lab = df[(df["category"] != EMPTY) & ~_is_junk(df["category"])]
    mat = pd.crosstab(full_lab["category"], full_lab["location"])
    keep = mat.index[(mat >= min_per_camera).sum(axis=1) >= min_cameras]

    if require_files:
        if not img_dir.exists():
            raise FileNotFoundError(f"no image folder at {img_dir}; see README.md, 'Data'")
        have = {p.name for p in img_dir.iterdir()}
        missing = (~df["file_name"].isin(have)).sum()
        if missing:
            print(f"note: {missing:,} of {len(df):,} images are not in {img_dir}, "
                  f"dropping them")
        df = df[df["file_name"].isin(have)].copy()

    empty = df[df["category"] == EMPTY].copy()
    lab = df[df["category"].isin(keep)].copy()

    classes = sorted(lab["category"].unique())
    lab["y"] = lab["category"].map({c: i for i, c in enumerate(classes)}).astype("int64")
    return Task(df=lab.reset_index(drop=True), empty=empty.reset_index(drop=True),
                classes=classes, image_dir=img_dir)


FOLDS = ("official_ood", "random_burst")


def load_fold(task: Task, name: str = "official_ood") -> dict[str, np.ndarray]:
    """Read one of the two shipped evaluation folds.

    The folds are fixed, stored as a column per fold in the metadata.

    `official_ood` holds out 48 whole cameras as test and 32 more as validation: no image
    from a test or validation camera is anywhere in training. 
    `random_burst` is the in-distribution reference: the same cameras can appear in train,
      val, and test. Images from the same burst are never split across train, val, and test.
    
    The drop in performance from 'random_burst' to `official_ood` is the gap the project is about.
    Both split samples per whole bursts, never single images.

    Args:
        task: the task to index into.
        name: `"official_ood"` or `"random_burst"`.

    Returns:
        `{"train": idx, "val": idx, "test": idx}`, each an index array into `task.df`.

    Raises:
        ValueError: if `name` is not one of `FOLDS`.
        KeyError: if the metadata has no column for it.
    """
    if name not in FOLDS:
        raise ValueError(f"unknown fold {name!r}, have {' and '.join(FOLDS)}")
    if name not in task.df.columns:
        raise KeyError(f"metadata has no `{name}` column")
    col = task.df[name].to_numpy()
    return {s: np.flatnonzero(col == s) for s in ("train", "val", "test")}


def load_taxonomy(path: Path | None = None) -> pd.DataFrame:
    """Read the taxonomy: the genus, family, order and class of each species.

    Nothing uses this by default.
    This is extra information you could use to improve your model. 

    Args:
        path: taxonomy file to read. Defaults to the shipped `data/taxonomy.csv`.

    Returns:
        DataFrame indexed by species name, with `genus`, `family`, `order`, `class`.
    """
    df = pd.read_csv(path or (DATA / "taxonomy.csv"))
    return df.set_index("query")[["genus", "family", "order", "class"]]


def official_test_cameras(path: Path | None = None) -> list[int]:
    """The 48 camera ids held out in the official ood test split.

    Args:
        path: JSON file to read. Defaults to `data/official_test_cameras.json`.

    Returns:
        The 48 camera ids.
    """
    data = json.loads((path or (DATA / "official_test_cameras.json")).read_text())
    return list(data["cameras"])
