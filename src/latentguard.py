"""Scores simples pour le benchmark CIFAR-10/PGD."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from torchvision.models import resnet18

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MEAN = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
STD = torch.tensor((0.2023, 0.1994, 0.2010)).view(1, 3, 1, 1)
SCORES = ("confidence", "entropy", "layer2", "avgpool")


def load_model(weights: Path) -> torch.nn.Module:
    model = resnet18(weights=None, num_classes=10)
    model.conv1 = torch.nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    model.maxpool = torch.nn.Identity()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_clean(path: Path) -> tuple[np.ndarray, np.ndarray]:
    table = pq.read_table(path, columns=["img", "label"]).to_pydict()
    images = np.stack([
        np.asarray(Image.open(io.BytesIO(item["bytes"])).convert("RGB"), dtype=np.uint8)
        for item in table["img"]
    ])
    return images, np.asarray(table["label"], dtype=np.int64)


def load_adversarial(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert set(data) == {"images", "labels", "attack_success"}
    return data["images"].numpy(), data["labels"].numpy(), data["attack_success"].numpy()


def pair_images(clean: np.ndarray, clean_labels: np.ndarray, adversarial: np.ndarray,
                adversarial_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Retrouve les indices source, puis vérifie la proximité pixel par pixel."""
    clean_chw = clean.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    pool = lambda x: torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(x), (8, 8)).flatten(1).numpy()
    neighbor = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=2).fit(pool(clean_chw))
    indices = neighbor.kneighbors(pool(adversarial), return_distance=False).ravel()
    max_delta = np.abs(clean_chw[indices] - adversarial).max(axis=(1, 2, 3))
    if len(set(indices.tolist())) != len(indices):
        raise ValueError("Deux variantes correspondent à la même image source")
    if not np.array_equal(clean_labels[indices], adversarial_labels):
        raise ValueError("Les labels appariés ne concordent pas")
    if not np.all(max_delta <= 0.03001):
        raise ValueError(f"Appariement incertain : différence maximale {max_delta.max():.6f}")
    return indices, max_delta


def select_splits(clean_labels: np.ndarray, paired_indices: np.ndarray, seed: int,
                  reference_per_class: int, calibration_per_class: int,
                  test_per_class: int | None = None) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    paired = set(paired_indices.tolist())
    reference, calibration, test = [], [], []
    for label in range(10):
        available = np.array([i for i in np.flatnonzero(clean_labels == label) if i not in paired])
        rng.shuffle(available)
        need = reference_per_class + calibration_per_class
        if len(available) < need:
            raise ValueError(f"Pas assez d'images propres pour la classe {label}")
        reference.extend(available[:reference_per_class])
        calibration.extend(available[reference_per_class:need])
        candidates = paired_indices[clean_labels[paired_indices] == label]
        if test_per_class is not None:
            candidates = np.sort(candidates)[:test_per_class]
        test.extend(candidates)
    splits = {"reference": np.array(reference), "calibration": np.array(calibration), "test": np.array(test)}
    assert_disjoint(splits)
    return splits


def assert_disjoint(splits: dict[str, np.ndarray]) -> None:
    groups = {name: set(values.tolist()) for name, values in splits.items()}
    for first in groups:
        for second in groups:
            if first < second and groups[first] & groups[second]:
                raise ValueError(f"Fuite entre {first} et {second}")


def normalize(images: np.ndarray) -> torch.Tensor:
    if images.dtype == np.uint8:
        tensor = torch.from_numpy(images.copy()).permute(0, 3, 1, 2).float() / 255.0
    else:
        tensor = torch.from_numpy(images.copy()).float()
    return (tensor - MEAN) / STD


def pooled(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.mean(dim=(-2, -1)) if tensor.ndim == 4 else tensor.flatten(1)


class ActivationCapture:
    def __init__(self, model: torch.nn.Module, layers: tuple[str, ...] = ("layer2", "avgpool")):
        self.values: dict[str, torch.Tensor] = {}
        self.handles = [getattr(model, name).register_forward_hook(self._hook(name)) for name in layers]

    def _hook(self, name: str):
        def capture(_module, _inputs, output):
            self.values[name] = pooled(output).detach()
        return capture

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def centers_from_reference(features: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
    centers = []
    for label in range(10):
        selected = features[true_labels == label]
        if len(selected) == 0:
            raise ValueError(f"Classe {label} absente de la référence")
        centers.append(selected.mean(axis=0))
    return np.stack(centers)


def output_scores(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probability = np.exp(shifted)
    probability /= probability.sum(axis=1, keepdims=True)
    confidence = 1.0 - probability.max(axis=1)
    entropy = -(probability * np.log(np.maximum(probability, 1e-12))).sum(axis=1)
    return confidence, entropy


def latent_score(features: np.ndarray, predicted_labels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Le vrai label n'est volontairement pas un paramètre."""
    return np.linalg.norm(features - centers[predicted_labels], axis=1)


def threshold_from_calibration(scores: np.ndarray, target_fpr: float) -> float:
    return float(np.quantile(scores, 1.0 - target_fpr, method="higher"))


def alert(scores: np.ndarray, threshold: float) -> np.ndarray:
    return np.asarray(scores) > threshold


def stable_id(index: int) -> str:
    return f"cifar10-test-{index:05d}"


def select_examples(rows: list[dict]) -> list[dict]:
    """Deux erreurs PGD confiantes, l'une signalée et l'autre manquée par avgpool.

    Chaque groupe est trié par confiance décroissante, puis par identifiant source
    croissant pour départager les valeurs identiques en précision float32.
    """
    examples = []
    for alerted, selection in ((1, "pgd_error_detected_avgpool"),
                               (0, "pgd_error_missed_avgpool")):
        candidates = [row for row in rows if row["origin"] == "pgd"
                      and int(row["correct"]) == 0
                      and int(row["alert_avgpool"]) == alerted]
        if candidates:
            chosen = min(candidates, key=lambda row: (-float(row["max_probability"]), row["source_id"]))
            examples.append({"selection": selection, **chosen})
    return examples
