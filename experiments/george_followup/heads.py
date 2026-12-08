"""Is the classifier the bottleneck? Four kinds of classifier on the same frozen crop features.

    python heads.py --backbone dinov2l
    python heads.py --backbone resnet50
    python heads.py --backbone dinov2l --heads lda knn     # only some classifiers

Everything except the classifier is held fixed: Experiment 3's step-2 features (MegaDetector
v5a crops at 448 px), the training cameras of official_ood, and every burst counting once.
Each classifier's settings are chosen by the mean per-photo macro F1 over the 5 camera-wise
folds of the training cameras (the team's data/camera_folds.csv, via iwildcam.folds);
the chosen setting is then fitted on all training cameras and scored on the official
validation cameras, per photo and per burst. The test cameras are never read.

    lda       camera-aware linear discriminant (the classifier we use)
    logistic  multinomial logistic regression
    mlp       one hidden layer of 1024 units; validation reported over 3 seeds
    knn       nearest neighbours by cosine similarity, votes weighted by similarity
"""
import argparse
import json
import time
from itertools import product

import numpy as np
import torch

import exp3_path  # noqa: F401
from common import RESULTS
from data import detector_confidence, load_features
from iwildcam import lda
from iwildcam.folds import fold_of
from iwildcam.metrics import macro_f1, score
from iwildcam.protocol import CAMERA_FOLDS, N_SPECIES

THREADS = 16

GRIDS = {
    "lda": [{"shrinkage": s, "camera_weight": c} for s, c in product((0.01, 0.03, 0.1, 0.3), (0, 1, 2, 4, 8, 16))],
    "logistic": [{"weight_decay": w} for w in (1e-5, 1e-4, 1e-3, 1e-2)],
    "mlp": [{"weight_decay": w, "dropout": d} for w, d in product((1e-4, 1e-2), (0.2, 0.5))],
    "knn": [{"k": k} for k in (1, 5, 10, 25, 50, 100)],
}
SEEDS = (0, 1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=["resnet50", "dinov2l"])
    parser.add_argument("--heads", nargs="+", default=list(GRIDS), choices=list(GRIDS))
    args = parser.parse_args()
    torch.set_num_threads(THREADS)

    photos, features = load_features(args.backbone, test=False)
    train = (photos.official_ood == "train").to_numpy()
    val = (photos.official_ood == "val").to_numpy()
    folds = fold_of(photos.location[train])
    assert (folds >= 0).all(), "a training camera has no fold"
    training = Part(photos[train], features[train])
    validation = Part(photos[val], features[val])

    report = {"backbone": args.backbone, "folds": CAMERA_FOLDS.name, "heads": {}}
    for head in args.heads:
        started = time.time()
        cv = {json.dumps(setting): cross_validate(head, setting, training, folds) for setting in GRIDS[head]}
        chosen = json.loads(max(cv, key=cv.get))
        seeds = SEEDS if head == "mlp" else (0,)
        scores = [validation.score(fit(head, chosen, training, seed).predict(validation.features)) for seed in seeds]
        report["heads"][head] = {
            "cv_per_image": cv, "chosen": chosen, "cv_best": cv[json.dumps(chosen)],
            "val_per_image": float(np.mean([s["per_image"] for s in scores])),
            "val_per_burst": float(np.mean([s["per_burst"] for s in scores])),
            "val_per_seed": scores, "minutes": (time.time() - started) / 60,
        }
        r = report["heads"][head]
        print(f"{args.backbone} {head:8s} chosen {chosen}  CV {r['cv_best']:.3f}  "
              f"val {r['val_per_image']:.3f} · {r['val_per_burst']:.3f}  ({r['minutes']:.0f} min)", flush=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.heads == list(GRIDS) else "_" + "_".join(args.heads)
    (RESULTS / f"heads_{args.backbone}{suffix}.json").write_text(json.dumps(report, indent=2))


class Part:
    """Photos with their features, species, cameras, bursts and detector confidence."""

    def __init__(self, table, features):
        self.table = table.reset_index(drop=True)
        self.features = features
        self.species = self.table.y.to_numpy().astype(int)
        self.cameras = self.table.location.to_numpy()
        self.bursts = self.table.burst_id.to_numpy()
        self.confidence = detector_confidence(self.table.file_name)

    def subset(self, mask):
        return Part(self.table[mask], self.features[mask])

    def score(self, predicted) -> dict:
        return score(self.species, predicted, self.bursts, self.confidence)


def cross_validate(head, setting, training, folds) -> float:
    """Mean per-photo macro F1 over the folds, each fold's cameras held out in turn."""
    scores = []
    for fold in np.unique(folds):
        fitted = fit(head, setting, training.subset(folds != fold), seed=0)
        held_out = training.subset(folds == fold)
        scores.append(macro_f1(held_out.species, fitted.predict(held_out.features)))
    return float(np.mean(scores))


def fit(head, setting, part, seed):
    if head == "lda":
        return lda.fit(part.features, part.species, part.cameras, part.bursts, **setting)
    if head == "knn":
        return NearestNeighbours(part, **setting)
    return Network(part, hidden=1024 if head == "mlp" else 0, seed=seed, **setting)


class Standardise:
    """Scale every feature to mean 0 and standard deviation 1 on the training photos."""

    def __init__(self, features):
        self.mean, self.std = features.mean(0), features.std(0) + 1e-6

    def __call__(self, features):
        return torch.from_numpy((features - self.mean) / self.std).float()


class Network:
    """Logistic regression (hidden=0) or a one-hidden-layer network, trained with each burst
    counting once. Species absent from the training photos are never predicted."""

    EPOCHS, BATCH, LEARNING_RATE = 15, 1024, 1e-3

    def __init__(self, part, hidden, seed, weight_decay, dropout=0.0):
        torch.manual_seed(seed)
        self.standardise = Standardise(part.features)
        x, y = self.standardise(part.features), torch.from_numpy(part.species)
        weight = torch.from_numpy(lda.burst_weights(part.bursts)).float()
        self.trained = torch.from_numpy(np.bincount(part.species, minlength=N_SPECIES) > 0)
        if hidden:
            self.network = torch.nn.Sequential(torch.nn.Linear(x.shape[1], hidden), torch.nn.ReLU(),
                                               torch.nn.Dropout(dropout), torch.nn.Linear(hidden, N_SPECIES))
            self._train_in_batches(x, y, weight, weight_decay)
        else:
            self.network = torch.nn.Linear(x.shape[1], N_SPECIES)
            self._train_full_batch(x, y, weight, weight_decay)
        self.network.eval()

    def _loss(self, x, y, weight):
        losses = torch.nn.functional.cross_entropy(self.network(x), y, reduction="none")
        return (losses * weight).sum() / weight.sum()

    def _train_full_batch(self, x, y, weight, weight_decay):
        """Logistic regression: the whole training set at once, L-BFGS."""
        optimiser = torch.optim.LBFGS(self.network.parameters(), max_iter=300, history_size=20,
                                      line_search_fn="strong_wolfe")

        def closure():
            optimiser.zero_grad()
            loss = self._loss(x, y, weight) + weight_decay * self.network.weight.pow(2).sum()
            loss.backward()
            return loss
        optimiser.step(closure)

    def _train_in_batches(self, x, y, weight, weight_decay):
        optimiser = torch.optim.AdamW(self.network.parameters(), lr=self.LEARNING_RATE, weight_decay=weight_decay)
        steps = self.EPOCHS * ((len(x) + self.BATCH - 1) // self.BATCH)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
        self.network.train()
        for _ in range(self.EPOCHS):
            for batch in torch.randperm(len(x)).split(self.BATCH):
                optimiser.zero_grad()
                self._loss(x[batch], y[batch], weight[batch]).backward()
                optimiser.step()
                schedule.step()

    @torch.no_grad()
    def predict(self, features):
        scores = self.network(self.standardise(features))
        scores[:, ~self.trained] = -torch.inf
        return scores.argmax(1).numpy()


class NearestNeighbours:
    """The k most similar training photos vote, each with its similarity, and each burst's
    photos sharing one vote so that every burst counts once."""

    def __init__(self, part, k):
        self.k = k
        self.standardise = Standardise(part.features)
        self.reference = torch.nn.functional.normalize(self.standardise(part.features), dim=1)
        self.species = torch.from_numpy(part.species)
        self.weight = torch.from_numpy(lda.burst_weights(part.bursts)).float()

    @torch.no_grad()
    def predict(self, features, chunk=4096):
        query = torch.nn.functional.normalize(self.standardise(features), dim=1)
        predicted = []
        for rows in query.split(chunk):
            similarity, nearest = (rows @ self.reference.T).topk(self.k, dim=1)
            votes = torch.zeros(len(rows), N_SPECIES)
            votes.scatter_add_(1, self.species[nearest], similarity.clamp(min=0) * self.weight[nearest])
            predicted.append(votes.argmax(1))
        return torch.cat(predicted).numpy()


if __name__ == "__main__":
    main()
