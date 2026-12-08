"""Exécute le protocole figé sur CPU, sans générer d'attaque."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
import torchvision
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from latentguard import (ActivationCapture, CLASSES, SCORES, alert, assert_disjoint,
                         centers_from_reference, latent_score, load_adversarial,
                         load_clean, load_model, normalize, output_scores, pair_images,
                         select_splits, stable_id, threshold_from_calibration)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Table vide : {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def predict(model: torch.nn.Module, images: np.ndarray, batch_size: int) -> dict[str, np.ndarray]:
    capture = ActivationCapture(model)
    blocks = {"logits": [], "layer2": [], "avgpool": []}
    try:
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                inputs = normalize(images[start:start + batch_size])
                logits = model(inputs)
                blocks["logits"].append(logits.numpy())
                for layer in ("layer2", "avgpool"):
                    blocks[layer].append(capture.values[layer].numpy())
    finally:
        capture.close()
    return {name: np.concatenate(parts) for name, parts in blocks.items()}


def attach_scores(prediction: dict[str, np.ndarray], centers: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    predicted = prediction["logits"].argmax(axis=1)
    confidence, entropy = output_scores(prediction["logits"])
    return {"confidence": confidence, "entropy": entropy,
            "layer2": latent_score(prediction["layer2"], predicted, centers["layer2"]),
            "avgpool": latent_score(prediction["avgpool"], predicted, centers["avgpool"])}


def auc_or_reason(y: np.ndarray, score: np.ndarray) -> dict:
    correct = int(np.sum(y == 0))
    incorrect = int(np.sum(y == 1))
    if correct == 0 or incorrect == 0:
        return {"auroc": None, "correct": correct, "incorrect": incorrect,
                "reason": "une seule catégorie de prédictions est présente"}
    return {"auroc": float(roc_auc_score(y, score)), "correct": correct,
            "incorrect": incorrect, "reason": None}


def plot_results(output: Path, rows: list[dict]) -> None:
    clean = [r for r in rows if r["origin"] == "clean"]
    adversarial = [r for r in rows if r["origin"] == "pgd"]
    plt.rcParams.update({"font.size": 9})
    fig, axis = plt.subplots(figsize=(6, 5))
    for score in SCORES:
        y = np.array([0] * len(clean) + [1] * len(adversarial))
        values = np.array([r[score] for r in clean + adversarial])
        fpr, tpr, _ = roc_curve(y, values)
        axis.plot(fpr, tpr, label=f"{score} (AUC {roc_auc_score(y, values):.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axis.set(xlabel="Taux de fausses alertes (propres)", ylabel="Taux de détection (PGD)",
             title="ROC — positif : variante PGD publiée", xlim=(0, 1), ylim=(0, 1))
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "roc.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for axis, score in zip(axes.flat, SCORES):
        a = np.array([r[score] for r in clean])
        b = np.array([r[score] for r in adversarial])
        bins = np.histogram_bin_edges(np.r_[a, b], bins=30)
        axis.hist(a, bins=bins, density=True, alpha=0.55, label=f"propre, n={len(a)}")
        axis.hist(b, bins=bins, density=True, alpha=0.55, label=f"PGD, n={len(b)}")
        axis.set(xlabel="Score (élevé = suspect)", ylabel="Densité", title=score)
        axis.legend(fontsize=7)
    fig.suptitle("Distributions — positif : variante PGD publiée")
    fig.tight_layout()
    fig.savefig(output / "distributions.png", dpi=160)
    plt.close(fig)


def latency(model: torch.nn.Module, inputs: torch.Tensor, centers: dict[str, np.ndarray],
            config: dict, output: Path) -> list[dict]:
    center_tensors = {name: torch.from_numpy(value) for name, value in centers.items()}
    modes = ("classifier", "confidence", "entropy", "layer2", "avgpool")
    raw = []
    with torch.inference_mode():
        for mode in modes:
            capture = ActivationCapture(model, (mode,)) if mode in ("layer2", "avgpool") else None
            def execute(x):
                logits = model(x)
                if mode == "confidence":
                    _ = 1 - logits.softmax(1).max(1).values
                elif mode == "entropy":
                    p = logits.softmax(1)
                    _ = -(p * p.clamp_min(1e-12).log()).sum(1)
                elif mode in ("layer2", "avgpool"):
                    predicted = logits.argmax(1)
                    _ = torch.linalg.vector_norm(capture.values[mode] - center_tensors[mode][predicted], dim=1)
            for _ in range(config["latency_warmup"]):
                execute(inputs[0:1])
            for repetition in range(config["latency_repetitions"]):
                for index in range(len(inputs)):
                    start = time.perf_counter_ns()
                    execute(inputs[index:index + 1])
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    raw.append({"mode": mode, "repetition": repetition, "image_index": index,
                                "milliseconds": elapsed})
            if capture is not None:
                capture.close()
    write_csv(output / "latency_raw.csv", raw)
    baseline = float(np.median([r["milliseconds"] for r in raw if r["mode"] == "classifier"]))
    result = []
    for mode in modes:
        values = np.array([r["milliseconds"] for r in raw if r["mode"] == mode])
        median = float(np.median(values))
        result.append({"mode": mode, "n": len(values), "median_ms": median,
                       "p95_ms": float(np.percentile(values, 95)),
                       "overhead_ms": median - baseline})
    write_csv(output / "latency.csv", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Petit parcours distinct des résultats finaux")
    args = parser.parse_args()
    start_wall = time.perf_counter()
    config = json.loads((ROOT / "config.json").read_text())
    torch.set_num_threads(config["threads"])
    np.random.seed(config["seed"])
    output = ROOT / "results" / ("quick" if args.quick else "final")
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "data" / "raw"
    clean_path, adv_path, weights_path = (source / "cifar10_test.parquet", source / "pgd.pt", source / "resnet18.pth")
    clean, clean_labels = load_clean(clean_path)
    adversarial, adv_labels, attack_success = load_adversarial(adv_path)
    if clean.shape != (10000, 32, 32, 3) or adversarial.shape != (2000, 3, 32, 32):
        raise ValueError("Dimensions inattendues du benchmark")
    paired_indices, deltas = pair_images(clean, clean_labels, adversarial, adv_labels)
    if not attack_success.all():
        raise ValueError("Le fichier publié contient des variantes sans indicateur de succès")
    splits = select_splits(clean_labels, paired_indices, config["seed"],
                           4 if args.quick else config["reference_per_class"],
                           2 if args.quick else config["calibration_per_class"],
                           2 if args.quick else None)
    assert_disjoint(splits)
    adv_by_clean = {int(source_index): row for row, source_index in enumerate(paired_indices)}
    write_csv(output / "splits.csv", [
        {"source_id": stable_id(int(index)), "source_index": int(index),
         "role": role, "true_label": int(clean_labels[index]), "class_name": CLASSES[clean_labels[index]]}
        for role, indices in splits.items() for index in indices
    ])
    model = load_model(weights_path)
    reference = predict(model, clean[splits["reference"]], config["batch_size"])
    centers = {layer: centers_from_reference(reference[layer], clean_labels[splits["reference"]])
               for layer in ("layer2", "avgpool")}
    calibration = predict(model, clean[splits["calibration"]], config["batch_size"])
    calibration_scores = attach_scores(calibration, centers)
    thresholds = {name: threshold_from_calibration(calibration_scores[name], config["target_false_alarm_rate"])
                  for name in SCORES}
    clean_ids = splits["test"]
    adv_rows = np.array([adv_by_clean[int(i)] for i in clean_ids])
    test_clean = predict(model, clean[clean_ids], config["batch_size"])
    test_adv = predict(model, adversarial[adv_rows], config["batch_size"])
    scores_clean = attach_scores(test_clean, centers)
    scores_adv = attach_scores(test_adv, centers)
    rows = []
    for origin, predictions, scores in (("clean", test_clean, scores_clean), ("pgd", test_adv, scores_adv)):
        logits = predictions["logits"]
        shifted = logits - logits.max(axis=1, keepdims=True)
        probabilities = np.exp(shifted); probabilities /= probabilities.sum(axis=1, keepdims=True)
        predicted = logits.argmax(axis=1)
        for j, index in enumerate(clean_ids):
            row = {"source_id": stable_id(int(index)), "source_index": int(index), "origin": origin,
                   "true_label": int(clean_labels[index]), "true_class": CLASSES[clean_labels[index]],
                   "predicted_label": int(predicted[j]), "predicted_class": CLASSES[predicted[j]],
                   "correct": int(predicted[j] == clean_labels[index]),
                   "max_probability": float(probabilities[j].max())}
            for name in SCORES:
                row[name] = float(scores[name][j])
                row[f"alert_{name}"] = int(alert(np.array([scores[name][j]]), thresholds[name])[0])
            rows.append(row)
    write_csv(output / "individual.csv", rows)
    clean_rows = rows[:len(clean_ids)]
    adv_rows_out = rows[len(clean_ids):]
    assert [r["source_id"] for r in clean_rows] == [r["source_id"] for r in adv_rows_out]
    originally_correct = [j for j, r in enumerate(clean_rows) if r["correct"]]
    classification = {
        "n_pairs": len(clean_ids),
        "clean_correct": sum(r["correct"] for r in clean_rows),
        "adv_correct": sum(r["correct"] for r in adv_rows_out),
        "changed": sum(a["predicted_label"] != b["predicted_label"] for a, b in zip(clean_rows, adv_rows_out)),
        "initially_correct": len(originally_correct),
        "became_wrong": sum(not adv_rows_out[j]["correct"] for j in originally_correct),
    }
    for numerator, denominator, key in [("clean_correct", "n_pairs", "clean_accuracy"),
                                        ("adv_correct", "n_pairs", "adv_accuracy"),
                                        ("changed", "n_pairs", "changed_rate"),
                                        ("became_wrong", "initially_correct", "became_wrong_rate")]:
        classification[key] = classification[numerator] / classification[denominator] if classification[denominator] else None
    detection = []
    errors = []
    for name in SCORES:
        clean_values = np.array([r[name] for r in clean_rows])
        adv_values = np.array([r[name] for r in adv_rows_out])
        false_alerts = int(alert(clean_values, thresholds[name]).sum())
        detected = int(alert(adv_values, thresholds[name]).sum())
        detection.append({"score": name, "auroc": float(roc_auc_score(
            np.r_[np.zeros(len(clean_values)), np.ones(len(adv_values))], np.r_[clean_values, adv_values])),
            "threshold": thresholds[name], "calibration_false_alerts": int(alert(calibration_scores[name], thresholds[name]).sum()),
            "calibration_n": len(splits["calibration"]), "false_alerts": false_alerts, "clean_n": len(clean_values),
            "test_fpr": false_alerts / len(clean_values), "detected": detected,
            "adv_n": len(adv_values), "detection_rate": detected / len(adv_values)})
        for origin, subset in (("clean", clean_rows), ("pgd", adv_rows_out)):
            result = auc_or_reason(np.array([not r["correct"] for r in subset], dtype=int),
                                   np.array([r[name] for r in subset]))
            errors.append({"score": name, "origin": origin, **result})
    write_csv(output / "detection.csv", detection)
    write_csv(output / "error_detection.csv", errors)
    class_counts = []
    for label, class_name in enumerate(CLASSES):
        class_counts.append({"class_label": label, "class_name": class_name,
                             **{role: int(np.sum(clean_labels[indices] == label)) for role, indices in splits.items()}})
    write_csv(output / "class_counts.csv", class_counts)
    illustrative = []
    wrong = [r for r in rows if not r["correct"]]
    if wrong:
        high = max(wrong, key=lambda r: (r["max_probability"], r["source_id"], r["origin"]))
        illustrative.append({"selection": "highest_confidence_error", **high})
        miss = [r for r in wrong if any(not r[f"alert_{name}"] for name in SCORES)]
        if miss:
            failure = max(miss, key=lambda r: (r["max_probability"], r["source_id"], r["origin"]))
            illustrative.append({"selection": "highest_confidence_missed_error", **failure})
    if illustrative:
        write_csv(output / "examples.csv", illustrative)
    plot_results(output, rows)
    latency_positions = np.linspace(0, len(clean_ids) - 1,
                                    min(config["latency_images"], len(clean_ids)), dtype=int)
    latency_inputs = normalize(clean[clean_ids[latency_positions]])
    write_csv(output / "latency_sources.csv", [
        {"image_index": j, "source_id": stable_id(int(clean_ids[position]))}
        for j, position in enumerate(latency_positions)
    ])
    latency_result = latency(model, latency_inputs, centers, config, output)
    environment = {"python": platform.python_version(), "pytorch": torch.__version__,
                   "torchvision": torchvision.__version__, "numpy": np.__version__,
                   "scikit_learn": sklearn.__version__, "processor": platform.processor(),
                   "cpu_model": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                      if line.startswith("model name")), "unknown"),
                   "platform": platform.platform(), "threads": torch.get_num_threads(),
                   "context": "machine locale ENSAI-ID-STD037, Linux, CPU", "latency_images": len(latency_inputs),
                   "latency_repetitions": config["latency_repetitions"], "latency_warmup": config["latency_warmup"],
                   "latency_preprocessing_included": False,
                   "input_sha256": {name: sha256(path) for name, path in
                                    (("clean", clean_path), ("adversarial", adv_path), ("weights", weights_path))}}
    (output / "environment.json").write_text(json.dumps(environment, indent=2, ensure_ascii=False) + "\n")
    summary = {"quick": args.quick, "classification": classification, "detection": detection,
               "error_detection": errors, "class_counts": class_counts,
               "pairing": {"n": len(paired_indices), "unique": len(set(paired_indices.tolist())),
                           "max_pixel_delta": float(deltas.max()), "min_pixel_delta": float(deltas.min()),
                           "all_attack_success_flags": bool(attack_success.all())},
               "layers": {"layer2": {"raw_shape": [128, 16, 16], "vector_dim": 128},
                          "avgpool": {"raw_shape": [512, 1, 1], "vector_dim": 512}},
               "latency": latency_result,
               "duration_seconds": time.perf_counter() - start_wall}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "classification": classification,
                      "duration_seconds": summary["duration_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
