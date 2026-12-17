"""Top-k crop pooling at prediction time (Pia, 2026-12-06).

A photo with several qualifying animal boxes (confidence >= 0.2) is described by the
detector-confidence-weighted mean of the features of its top k crops. Because the LDA head
is linear, this gives the same scores as averaging the head's scores over the crops. The
pipeline pools the training photos the same way before fitting the head. Features of the extra crops are computed on first use (this
needs the original JPEGs and, in practice, a GPU) and cached next to the feature store.
"""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image

from iwildcam import store
from iwildcam.backbones import REGISTRY, autocast, device
from iwildcam.crops import square_box, ranked_animal_boxes
from iwildcam.protocol import MIN_DETECTION_CONFIDENCE, ORIGINALS, TOP_K_CROPS


def prediction_features(backbone, view, cameras, rows, primary, k=TOP_K_CROPS):
    """A weighted feature mean gives the weighted mean of affine LDA scores."""
    if type(k) is not int or k < 1:
        raise ValueError("crop limit k must be a positive integer")
    if view != "crop" or k == 1:
        return primary
    ranked = ranked_animal_boxes()
    records = []
    pooled = primary.copy()
    for i, name in enumerate(rows.file_name):
        boxes = [box for box in ranked.get(name, ())[:k] if box[0] >= MIN_DETECTION_CONFIDENCE]
        if len(boxes) < 2:
            continue
        total = sum(box[0] for box in boxes)
        pooled[i] *= boxes[0][0] / total
        records.extend((i, name, box, box[0] / total) for box in boxes[1:])

    if not records:
        return primary
    folder = store.folder(backbone, cameras, view)
    # IWILDCAM_EXTRA_CROPS: another cache of extra-crop features, one subfolder per camera set
    # (trainval/, test/) with the same file names, e.g. the exact vectors a committed test
    # score was computed with.
    if "IWILDCAM_EXTRA_CROPS" in os.environ:
        cache = Path(os.environ["IWILDCAM_EXTRA_CROPS"]) / cameras
    else:
        cache = folder / "extra_crops_v1"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = (folder / "manifest.json").read_bytes()
    model = None
    for start in range(0, len(records), 256):
        chunk = records[start:start + 256]
        key = [(name, box) for _, name, box, _ in chunk]
        digest = hashlib.sha256(manifest + json.dumps(key).encode()).hexdigest()[:32]
        path = cache / f"{digest}.npy"
        if not path.exists():
            if model is None:
                model, transform = REGISTRY[backbone].load()
                model = model.to(device())
            extra = extract_chunk(model, transform, chunk)
            with NamedTemporaryFile(dir=cache, delete=False) as tmp:
                try:
                    np.save(tmp, extra)
                    tmp.close()
                    os.replace(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
        extra = np.load(path)
        for (i, _, _, weight), feature in zip(chunk, extra, strict=True):
            pooled[i] += feature.astype(np.float32) * weight
    return pooled


@torch.inference_mode()
def extract_chunk(model, transform, chunk):
    outputs = []
    for start in range(0, len(chunk), 4):
        images = []
        for _, name, box, _ in chunk[start:start + 4]:
            with Image.open(ORIGINALS / name) as photo:
                width, height = photo.size
                bounds = square_box(box, width, height)
                pixels = tuple(round(v * size) for v, size in zip(bounds, (width, height) * 2))
                images.append(transform(photo.convert("RGB").crop(pixels)))
        where = device()
        with autocast(where):
            outputs.append(model(torch.stack(images).to(where)).half().cpu().numpy())
    extra = np.concatenate(outputs)
    if not np.isfinite(extra).all():
        raise ValueError("non-finite features from an additional animal crop")
    return extra

