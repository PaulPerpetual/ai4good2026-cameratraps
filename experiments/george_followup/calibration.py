"""Can the classifier's confidence be trusted as a confidence score?

    python calibration.py --backbone dinov2l          # step 2: camera-aware classifier on crops

The classifier's scores become probabilities with a softmax at a temperature fitted on the
validation cameras (for ID: on random_burst's validation part). Photos and bursts get their
own temperature: averaging the photos of a burst already evens out their probabilities, so a
burst needs less softening than a single photo. A temperature never changes which species is
predicted, only how sure the model says it is. Reported before and after, per photo and per
burst:
    ECE   expected calibration error: average gap between confidence and actual accuracy
    NLL   average -log(probability of the true species)
and how the macro F1 of the photos kept changes when the least confident are left out.
Per burst means our standard per-burst score: every photo gets its burst's voted species and
everything is computed over photos.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import exp3_path  # noqa: F401
import plots
from common import RESULTS, classifier, settings, training_statistics
from iwildcam.metrics import burst_vote, macro_f1

N_BINS = 15
KEPT_SHARES = (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=["resnet50", "dinov2l"])
    parser.add_argument("--step", type=int, default=2, choices=[1, 2, 3])
    args = parser.parse_args()

    report = {"backbone": args.backbone, "step": args.step}
    for setting in settings(args.backbone, args.step):
        model = classifier(training_statistics(setting.train), args.backbone, args.step, setting.name)
        val_scores, val = model.scores(setting.val.features), setting.val
        temperatures = {
            "per_image": fit_temperature(lambda t: negative_log_likelihood(probabilities(val_scores, t), val.species)),
            "per_burst": fit_temperature(lambda t: negative_log_likelihood(per_burst(probabilities(val_scores, t), val)[0], val.species)),
        }
        report[setting.name] = {
            "temperatures": temperatures,
            "val": evaluate(val_scores, val, temperatures),
            "test": evaluate(model.scores(setting.test.features), setting.test, temperatures),
        }
        test = report[setting.name]["test"]
        print(f"{args.backbone} {setting.name}: temperature {temperatures['per_image']:.1f} per photo, "
              f"{temperatures['per_burst']:.1f} per burst   ECE per photo "
              f"{test['raw']['per_image']['ece']:.3f} -> {test['calibrated']['per_image']['ece']:.3f}, "
              f"per burst {test['raw']['per_burst']['ece']:.3f} -> {test['calibrated']['per_burst']['ece']:.3f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    name = f"calibration_{args.backbone}_step{args.step}"
    (RESULTS / f"{name}.json").write_text(json.dumps(report, indent=2))
    plots.reliability_and_coverage(report, f"Calibration, {args.backbone}, step {args.step}", RESULTS / f"{name}.png")


def probabilities(scores, temperature):
    """Softmax of scores / temperature. Species never seen in training get probability 0."""
    z = scores / temperature
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def negative_log_likelihood(p, true):
    return float(-np.log(np.clip(p[np.arange(len(true)), true], 1e-12, None)).mean())


def fit_temperature(loss) -> float:
    """The temperature that minimises loss(temperature), searched on a log scale."""
    result = minimize_scalar(lambda log_t: loss(np.exp(log_t)), bounds=(-5, 12), method="bounded")
    return float(np.exp(result.x))


def evaluate(scores, photos, temperatures) -> dict:
    raw = probabilities(scores, 1.0)
    photo_p = probabilities(scores, temperatures["per_image"])
    raw_burst_p, voted = per_burst(raw, photos)
    burst_p, _ = per_burst(probabilities(scores, temperatures["per_burst"]), photos)
    true = photos.species
    return {
        "raw": {"per_image": calibration(raw, true), "per_burst": calibration(raw_burst_p, true, voted)},
        "calibrated": {"per_image": calibration(photo_p, true), "per_burst": calibration(burst_p, true, voted)},
        "macro_f1": {"per_image": macro_f1(true, photo_p.argmax(1)), "per_burst": macro_f1(true, voted)},
        "coverage_per_image": coverage(photo_p, true),
        "coverage_per_burst": coverage(burst_p, true, voted),
    }


def per_burst(p, photos):
    """Every photo gets its burst's answer, exactly as in our standard per-burst score: the
    species the burst votes for (metrics.burst_vote). Scores are then computed over photos,
    as everywhere else.

    The burst's probabilities are the photos' probabilities averaged, each weighted by
    MegaDetector's confidence (equally if it found nothing in the whole burst), the same
    weights the vote uses. Returns them per photo, and the voted species per photo."""
    burst_index, _ = pd.factorize(photos.bursts)
    weight = photos.detector_confidence
    total = np.bincount(burst_index, weights=weight)
    weight = np.where(total[burst_index] > 0, weight, 1.0)
    summed = np.zeros((burst_index.max() + 1, p.shape[1]))
    np.add.at(summed, burst_index, p * weight[:, None])
    burst_p = summed / summed.sum(1, keepdims=True)
    voted = burst_vote(p.argmax(1), photos.bursts, photos.detector_confidence)
    return burst_p[burst_index], voted


def calibration(p, true, predicted=None) -> dict:
    """predicted: the answer being judged (default: the most probable species). Its confidence
    is the probability given to that answer."""
    predicted = p.argmax(1) if predicted is None else predicted
    confidence = p[np.arange(len(p)), predicted]
    correct = predicted == true
    edges = np.linspace(0, 1, N_BINS + 1)
    which = np.clip(np.digitize(confidence, edges) - 1, 0, N_BINS - 1)
    bins = []
    for b in range(N_BINS):
        inside = which == b
        bins.append({"count": int(inside.sum()),
                     "confidence": float(confidence[inside].mean()) if inside.any() else None,
                     "accuracy": float(correct[inside].mean()) if inside.any() else None})
    ece = sum(b["count"] * abs(b["confidence"] - b["accuracy"]) for b in bins if b["count"]) / len(true)
    return {"ece": float(ece), "nll": negative_log_likelihood(p, true), "accuracy": float(correct.mean()),
            "mean_confidence": float(confidence.mean()), "bins": bins}


def coverage(p, true, predicted=None) -> list:
    """Keep only the most confident share of photos and score those. Per burst, all photos of a
    burst share one confidence, so whole bursts are kept or dropped together."""
    predicted = p.argmax(1) if predicted is None else predicted
    confidence = p[np.arange(len(p)), predicted]
    rows = []
    for share in KEPT_SHARES:
        threshold = np.quantile(confidence, 1 - share) if share < 1 else 0.0
        kept = confidence >= threshold
        rows.append({"kept": float(kept.mean()), "threshold": float(threshold),
                     "macro_f1": macro_f1(true[kept], predicted[kept]),
                     "accuracy": float((predicted[kept] == true[kept]).mean())})
    return rows


if __name__ == "__main__":
    main()
