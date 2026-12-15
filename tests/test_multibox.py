import json
from types import SimpleNamespace

import numpy as np
import pytest

from iwildcam import crops, multibox


@pytest.mark.parametrize('k, expected', [(3, [.7, .4]), (5, [.7, .4, .2])])
def test_weighted_features_match_crop_scores_and_reuse_cache(monkeypatch, tmp_path, k, expected):
    detections = tmp_path / "boxes.json"
    boxes = [("1", .4), ("2", .99), ("1", .8), ("1", .2), ("1", .7), ("1", .1)]
    detections.write_text(json.dumps({"images": [{"file": "group", "detections": [
        {"category": category, "conf": conf, "bbox": [0, 0, .5, .5]} for category, conf in boxes]}]}))
    monkeypatch.setattr(crops, "DETECTIONS", detections)
    crops.ranked_animal_boxes.cache_clear()
    try:
        monkeypatch.setattr(multibox.store, "folder", lambda *args: tmp_path)
        (tmp_path / "manifest.json").write_text("{}")
        monkeypatch.setitem(multibox.REGISTRY, "fake", SimpleNamespace(
            load=lambda: (SimpleNamespace(to=lambda where: None), None)))
        extra = np.array([[1, 0], [0, 1], [2, 1]], dtype=np.float16)[:len(expected)]

        def extract(model, transform, chunk):
            assert [box[0] for _, _, box, _ in chunk] == expected
            return extra

        monkeypatch.setattr(multibox, "extract_chunk", extract)
        base = np.array([[2, 3], [4, 5]], dtype=np.float32)
        args = ("fake", "crop", "trainval", SimpleNamespace(file_name=["group", "empty"]), base)
        assert multibox.prediction_features(*args, k=1) is base
        pooled = multibox.prediction_features(*args, k=k)
        weights = np.array([[2, -1], [3, 1]])
        bias = np.array([1, -3])
        scores = np.vstack([base[0], extra]) @ weights + bias
        np.testing.assert_allclose(pooled[0] @ weights + bias,
                                   np.average(scores, axis=0, weights=[.8, *expected]))
        np.testing.assert_array_equal(pooled[1], base[1])
        monkeypatch.delitem(multibox.REGISTRY, "fake")
        np.testing.assert_array_equal(multibox.prediction_features(*args, k=k), pooled)
    finally:
        crops.ranked_animal_boxes.cache_clear()
