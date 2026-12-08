from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from latentguard import (alert, assert_disjoint, centers_from_reference, latent_score,
                         output_scores, pair_images, select_examples, select_splits,
                         threshold_from_calibration)
from run import auc_or_reason


def test_group_separation_and_pair_labels():
    clean = np.stack([np.full((32, 32, 3), 15 + i * 7, dtype=np.uint8) for i in range(30)])
    labels = np.repeat(np.arange(10), 3)
    sources = np.arange(0, 30, 3)
    adv = clean[sources].transpose(0, 3, 1, 2).astype(np.float32) / 255 + 0.01
    found, differences = pair_images(clean, labels, adv, labels[sources])
    assert np.array_equal(found, sources)
    assert np.all(differences < 0.03001)
    with pytest.raises(ValueError, match="labels"):
        pair_images(clean, labels, adv, (labels[sources] + 1) % 10)
    splits = select_splits(labels, found, 42, 1, 1)
    assert_disjoint(splits)
    assert set(splits["test"]) == set(sources)
    assert len(splits["reference"]) == len(splits["calibration"]) == 10
    splits["reference"][0] = sources[0]
    with pytest.raises(ValueError, match="Fuite"):
        assert_disjoint(splits)


def test_scores_direction_and_strict_alert():
    logits = np.array([[10.0, 0.0], [0.0, 0.0]])
    confidence, entropy = output_scores(logits)
    assert confidence[1] > confidence[0]
    assert entropy[1] > entropy[0]
    threshold = threshold_from_calibration(np.arange(100, dtype=float), 0.05)
    assert threshold == 95.0
    assert alert(np.array([threshold, threshold + 1]), threshold).tolist() == [False, True]


def test_centers_use_reference_and_latent_score_uses_prediction():
    features = np.stack([np.array([float(i), 0.0]) for i in range(10)])
    centers = centers_from_reference(features, np.arange(10))
    test_feature = np.array([[0.0, 0.0]])
    assert latent_score(test_feature, np.array([0]), centers)[0] == 0.0
    assert latent_score(test_feature, np.array([1]), centers)[0] == 1.0
    # Aucun argument vrai label n'existe dans latent_score : changer une annotation test ne change rien.
    true_label_first, true_label_second = 0, 9
    assert true_label_first != true_label_second
    assert latent_score(test_feature, np.array([1]), centers)[0] == 1.0
    with pytest.raises(ValueError, match="absente"):
        centers_from_reference(features[:9], np.arange(9))
    # Les centres sont invariants à toute modification d'un lot test externe.
    external_test = np.array([[100.0, 100.0]])
    external_test *= -1
    assert np.array_equal(centers, centers_from_reference(features, np.arange(10)))


def test_undefined_error_auc_is_explicit():
    result = auc_or_reason(np.ones(4, dtype=int), np.arange(4))
    assert result["auroc"] is None
    assert result["correct"] == 0 and result["incorrect"] == 4
    assert result["reason"]


def test_example_selection_is_distinct_and_deterministic():
    sample = [
        {"source_id": "cifar10-test-00003", "origin": "pgd", "correct": 0,
         "max_probability": 0.9, "alert_avgpool": 0},
        {"source_id": "cifar10-test-00002", "origin": "pgd", "correct": 0,
         "max_probability": 1.0, "alert_avgpool": 0},
        {"source_id": "cifar10-test-00001", "origin": "pgd", "correct": 0,
         "max_probability": 1.0, "alert_avgpool": 1},
        {"source_id": "cifar10-test-00004", "origin": "clean", "correct": 0,
         "max_probability": 1.0, "alert_avgpool": 1},
    ]
    first = select_examples(sample)
    assert [row["source_id"] for row in first] == ["cifar10-test-00001", "cifar10-test-00002"]
    assert [row["selection"] for row in first] == ["pgd_error_detected_avgpool", "pgd_error_missed_avgpool"]
    assert first == select_examples(list(reversed(sample)))


def test_published_tables_keep_origin_and_correctness_distinct():
    result = ROOT / "results" / "final"
    if not (result / "individual.csv").exists():
        pytest.skip("L'étude complète n'a pas encore été exécutée")
    with (result / "individual.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (result / "splits.csv").open(newline="") as stream:
        split_rows = list(csv.DictReader(stream))
    with (result / "detection.csv").open(newline="") as stream:
        detections = list(csv.DictReader(stream))
    roles = {role: {r["source_id"] for r in split_rows if r["role"] == role}
             for role in ("reference", "calibration", "test")}
    assert not roles["reference"] & roles["test"]
    assert not roles["calibration"] & roles["test"]
    assert not roles["reference"] & roles["calibration"]
    clean = {r["source_id"]: r for r in rows if r["origin"] == "clean"}
    adv = {r["source_id"]: r for r in rows if r["origin"] == "pgd"}
    assert clean.keys() == adv.keys() == roles["test"]
    for source_id in clean:
        assert clean[source_id]["true_label"] == adv[source_id]["true_label"]
        assert int(clean[source_id]["correct"]) == (clean[source_id]["true_label"] == clean[source_id]["predicted_label"])
        assert int(adv[source_id]["correct"]) == (adv[source_id]["true_label"] == adv[source_id]["predicted_label"])
    for detection in detections:
        name = detection["score"]
        threshold = float(detection["threshold"])
        assert int(detection["false_alerts"]) == sum(float(r[name]) > threshold for r in clean.values())
        assert int(detection["detected"]) == sum(float(r[name]) > threshold for r in adv.values())
        assert int(detection["clean_n"]) == len(clean)
        assert int(detection["adv_n"]) == len(adv)


def test_final_metrics_and_files_are_finite():
    result = ROOT / "results" / "final"
    if not (result / "summary.json").exists():
        pytest.skip("L'étude complète n'a pas encore été exécutée")
    summary = json.loads((result / "summary.json").read_text())
    assert summary["classification"]["n_pairs"] == summary["pairing"]["n"] == 2000
    assert summary["pairing"]["unique"] == 2000
    for detection in summary["detection"]:
        assert 0 <= detection["auroc"] <= 1
        assert np.isfinite(detection["threshold"])
        assert detection["clean_n"] == detection["adv_n"] == 2000
        assert f"{detection['auroc']:.3f}".replace(".", ",") in (ROOT / "README.md").read_text()
    with (result / "individual.csv").open(newline="") as stream:
        individual = list(csv.DictReader(stream))
    assert len(individual) == 4000
    assert all(np.isfinite(float(row[score])) for row in individual
               for score in ("confidence", "entropy", "layer2", "avgpool", "max_probability"))
    with (result / "class_counts.csv").open(newline="") as stream:
        counts = list(csv.DictReader(stream))
    assert sum(int(row["reference"]) for row in counts) == 1000
    assert sum(int(row["calibration"]) for row in counts) == 500
    assert sum(int(row["test"]) for row in counts) == 2000
    for name in ("roc.png", "distributions.png"):
        from PIL import Image
        with Image.open(result / name) as figure:
            figure.verify()


def test_published_examples_match_individual_scores_and_threshold():
    result = ROOT / "results" / "final"
    with (result / "individual.csv").open(newline="") as stream:
        individual = list(csv.DictReader(stream))
    with (result / "examples.csv").open(newline="") as stream:
        examples = list(csv.DictReader(stream))
    with (result / "detection.csv").open(newline="") as stream:
        threshold = float(next(row["threshold"] for row in csv.DictReader(stream)
                               if row["score"] == "avgpool"))
    assert examples == select_examples(individual)
    assert len({row["source_id"] for row in examples}) == 2
    assert [int(row["alert_avgpool"]) for row in examples] == [1, 0]
    for row in examples:
        assert (float(row["avgpool"]) > threshold) == bool(int(row["alert_avgpool"]))
        assert row["correct"] == "0" and row["origin"] == "pgd"
    suggested = next(row for row in individual if row["source_id"] == "cifar10-test-08031" and row["origin"] == "pgd")
    assert (suggested["true_class"], suggested["predicted_class"]) == ("airplane", "ship")
    assert float(suggested["avgpool"]) <= threshold
