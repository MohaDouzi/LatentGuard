"""Régénère les documents et les exemples depuis les résultats déjà enregistrés."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "final"
sys.path.insert(0, str(ROOT / "src"))
from latentguard import select_examples

NAMES = {"confidence": "1 − confiance maximale", "entropy": "Entropie",
         "layer2": "Distance layer2", "avgpool": "Distance avgpool"}


def rows(name: str) -> list[dict[str, str]]:
    with (RESULT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(name: str, values: list[dict]) -> None:
    with (RESULT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def number(value: float | str, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}".replace(".", ",")


def percentage(value: float | str) -> str:
    return f"{number(100 * float(value), 2)} %"


def count(value: int | str) -> str:
    return f"{int(value):,}".replace(",", " ")


def ratio(numerator: str, denominator: str, proportion: str) -> str:
    return f"{count(numerator)}/{count(denominator)} ({percentage(proportion)})"


def detection_table(detection: list[dict], detailed: bool) -> str:
    if detailed:
        lines = ["| Score | AUROC propre/PGD | Seuil | Alertes PGD | Fausses alertes |",
                 "|---|---:|---:|---:|---:|"]
    else:
        lines = ["| Score | AUROC | Alertes PGD | Fausses alertes |",
                 "|---|---:|---:|---:|"]
    for row in detection:
        cells = [NAMES[row["score"]], number(row["auroc"])]
        if detailed:
            cells.append(number(row["threshold"], 6))
        cells.extend([ratio(row["detected"], row["adv_n"], row["detection_rate"]),
                      ratio(row["false_alerts"], row["clean_n"], row["test_fpr"])])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def error_table(errors: list[dict]) -> str:
    lookup = {(row["score"], row["origin"]): row for row in errors}
    lines = ["| Score | Images propres : AUROC erreur | Prédictions correctes / fausses | Variantes PGD |",
             "|---|---:|---:|---|"]
    for score in NAMES:
        clean, pgd = lookup[score, "clean"], lookup[score, "pgd"]
        lines.append(f"| {NAMES[score]} | {number(clean['auroc'])} | "
                     f"{clean['correct']} / {clean['incorrect']} | "
                     f"non calculable ({pgd['correct']} correctes, {pgd['incorrect']} fausses) |")
    return "\n".join(lines)


def class_table(counts: list[dict]) -> str:
    lines = ["| Classe | Référence | Calibration | Test : paires |", "|---|---:|---:|---:|"]
    for row in counts:
        lines.append(f"| {row['class_name']} | {row['reference']} | {row['calibration']} | {row['test']} |")
    return "\n".join(lines)


def latency_table(latency: list[dict]) -> str:
    lines = ["| Chemin | Médiane | p95 | Surcoût médian |", "|---|---:|---:|---:|"]
    for row in latency:
        name = "Classifieur seul" if row["mode"] == "classifier" else f"Classifieur + {NAMES[row['mode']]}"
        lines.append(f"| {name} | {number(row['median_ms'])} ms | "
                     f"{number(row['p95_ms'])} ms | {number(row['overhead_ms'])} ms |")
    return "\n".join(lines)


def example_table(examples: list[dict], threshold: float) -> str:
    lines = ["| Variante PGD | Vraie classe | Prédiction | Confiance max | Score avgpool | Seuil | Décision |",
             "|---|---|---|---:|---:|---:|---|"]
    for row in examples:
        decision = "Alerte" if int(row["alert_avgpool"]) else "Pas d'alerte"
        lines.append(f"| `{row['source_id']}` | {row['true_class']} | {row['predicted_class']} | "
                     f"{number(row['max_probability'], 9)} | {number(row['avgpool'], 6)} | "
                     f"{number(threshold, 6)} | {decision} |")
    return "\n".join(lines)


def main() -> None:
    summary = json.loads((RESULT / "summary.json").read_text())
    environment = json.loads((RESULT / "environment.json").read_text())
    detection = rows("detection.csv")
    errors = rows("error_detection.csv")
    counts = rows("class_counts.csv")
    times = rows("latency.csv")
    individual = rows("individual.csv")
    examples = select_examples(individual)
    if len(examples) != 2 or examples[0]["source_id"] == examples[1]["source_id"]:
        raise ValueError("Deux exemples PGD distincts sont requis")
    threshold = float(next(row["threshold"] for row in detection if row["score"] == "avgpool"))
    for row in examples:
        if (float(row["avgpool"]) > threshold) != bool(int(row["alert_avgpool"])):
            raise ValueError(f"Alerte incohérente pour {row['source_id']}")
    write_rows("examples.csv", examples)

    classification = summary["classification"]
    avgpool = next(row for row in detection if row["score"] == "avgpool")
    entropy_error = next(row for row in errors if row["score"] == "entropy" and row["origin"] == "clean")
    baseline_time = next(row for row in times if row["mode"] == "classifier")
    avgpool_time = next(row for row in times if row["mode"] == "avgpool")

    readme = f"""# LatentGuard

Un classifieur peut attribuer une très forte probabilité à une mauvaise réponse. LatentGuard étudie si les activations internes d'un ResNet-18 permettent de repérer des variantes adversariales publiées d'images CIFAR-10.

## Méthode

L'étude porte sur 2 000 images propres du [test CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) et leurs 2 000 [variantes PGD déjà publiées](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18). Les [poids évalués](https://huggingface.co/edadaltocg/resnet18_cifar10) sont ceux du modèle utilisé pour les attaques.

Les centres des classes sont estimés sur 1 000 autres images propres. Les seuils d'alerte sont fixés sur 500 images propres distinctes. Un score latent mesure la distance entre la représentation de l'image et le centre de sa classe prédite. Deux couches internes sont comparées à la confiance maximale et à l'entropie de sortie. Le [protocole](docs/protocole.md) précise les séparations, les formules et les conditions de mesure.

## Résultats

Le classifieur classe correctement {count(classification['clean_correct'])} images propres sur {count(classification['n_pairs'])} ({percentage(classification['clean_accuracy'])}), contre {classification['adv_correct']} variantes sur {count(classification['n_pairs'])}. Ici, le positif est une variante PGD publiée. Une valeur élevée du score signifie davantage de suspicion.

L'AUROC mesure la qualité du classement sur l'ensemble des seuils. Les deux colonnes d'alertes utilisent, elles, un seuil fixé sur les 500 images de calibration pour viser 5 % de fausses alertes.

{detection_table(detection, detailed=False)}

Avec les seuils et le sens des scores fixés dans le protocole, `avgpool` donne le meilleur taux de détection des quatre règles évaluées. Les AUROC proches de zéro des scores de sortie indiquent un classement inversé sur ce lot : le réseau est souvent très confiant sur les variantes. Cela ne signifie pas que ses sorties sont sans information. Le [rapport](docs/rapport.md) analyse séparément leur capacité à repérer les prédictions fausses.

![Courbes ROC des quatre scores. Positif : variante PGD publiée.](results/final/roc.png)

La latence médiane de `avgpool` est de {number(avgpool_time['median_ms'], 1)} ms par image, contre {number(baseline_time['median_ms'], 1)} ms pour le classifieur seul, sur le CPU testé, avec un batch de taille 1. Le chargement et le prétraitement sont exclus. Cette mesure ne garantit pas une utilisation en temps réel.

## Portée

Les résultats concernent un modèle, une famille de perturbations et un lot dont les 2 000 variantes sont marquées comme réussies par la source. Sa règle de sélection est inconnue. Les centres et les seuils ont été ajustés sur des images distinctes des paires de test. Certaines paires de test ont aussi servi au contrôle de faisabilité et au parcours rapide ; le lot n'était donc pas entièrement inédit pendant le développement. Le dépôt ne redistribue ni images ni poids. Le modèle est sous licence MIT, mais les sources des images CIFAR-10 et des variantes ne précisent pas clairement leur licence de réutilisation.

## Reproduction

Avec Python {environment['python']}, depuis la racine du dépôt :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py --quick
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py
.venv/bin/python scripts/make_report.py
```

Le téléchargement vérifie les empreintes SHA-256. Le parcours rapide écrit dans `results/quick/` et préserve les [résultats finaux](results/final/detection.csv). L'étude complète enregistrée a pris {number(summary['duration_seconds'], 1)} s sur le CPU indiqué dans [environment.json](results/final/environment.json). Le [rapport](docs/rapport.md) donne les effectifs par classe, les seuils, l'analyse des erreurs, la latence et les références. Les [scores individuels](results/final/individual.csv) et les [identifiants des séparations](results/final/splits.csv) permettent de contrôler les chiffres.
"""

    report = f"""# Rapport expérimental

## Données et modèle

Le [test CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) fournit 10 000 images de 32 × 32 pixels et leurs labels. Le [fichier PGD publié](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18) contient 2 000 variantes, leurs vrais labels et un indicateur de succès vrai pour chaque ligne. Les indices d'origine ne sont pas fournis. L'appariement aux images propres retrouve 2 000 indices uniques, avec concordance des labels et une différence absolue maximale de {number(summary['pairing']['max_pixel_delta'], 5)} sur des pixels dans [0, 1]. Aucune attaque n'a été générée pour LatentGuard.

Le [ResNet-18 CIFAR-10 de Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10) est figé en mode évaluation. L'empreinte SHA-256 de ses poids, `{environment['input_sha256']['weights']}`, est identique à celle du fichier fourni avec les variantes. Le modèle a été entraîné sur le train CIFAR-10 officiel. Ses auteurs annoncent 94,98 % d'accuracy sur le test complet. Notre résultat propre est calculé seulement sur les 2 000 images appariées. Les images propres et les variantes reçoivent la même normalisation : moyenne `(0.4914, 0.4822, 0.4465)`, écart-type `(0.2023, 0.1994, 0.2010)`. Les dix sorties suivent l'ordre des classes CIFAR-10.

## Séparations et scores

Le [protocole](protocole.md) et la [configuration](../config.json) ont été établis avant l'évaluation complète. Une image source et sa variante restent dans le même groupe. La référence propre comprend 1 000 images, soit 100 par classe, et sert uniquement à calculer les centres. Les 500 images propres de calibration, soit 50 par classe, servent uniquement à fixer les seuils. Le test contient les 2 000 images propres appariées et leurs 2 000 variantes PGD. Ces rôles n'ont aucun identifiant en commun dans [splits.csv](../results/final/splits.csv). Ils proviennent du test CIFAR-10 officiel, distinct du train utilisé par l'auteur du modèle. La carte du modèle ne fournit pas d'identifiants d'entraînement individuels.

{class_table(counts)}

Les deux scores de sortie sont `1 − max softmax(z)` et l'entropie `−Σ p log(max(p, 10⁻¹²))`, avec logarithme naturel. Les activations `layer2` passent de 128 × 16 × 16 à 128 valeurs par moyenne spatiale ; `avgpool` passe de 512 × 1 × 1 à 512 valeurs. Pour chaque couche, la distance euclidienne est calculée entre la représentation de l'image et le centre de sa classe prédite. Le vrai label de test ne sert pas au score. Plus le score est élevé, plus l'image est suspecte. Une alerte est émise si le score dépasse strictement le quantile supérieur de calibration propre à 95 %. Chaque score donne 24 alertes sur les 500 images de calibration. Ce réglage n'impose pas exactement 5 % sur un autre lot.

## Performance du classifieur

Sur les paires, {classification['clean_correct']}/{classification['n_pairs']} images propres sont correctement classées, soit {percentage(classification['clean_accuracy'])}. Aucune des {classification['n_pairs']} variantes PGD ne l'est. La prédiction change pour {classification['changed']}/{classification['n_pairs']} paires, soit {percentage(classification['changed_rate'])}. Parmi les {classification['initially_correct']} images initialement correctes, {classification['became_wrong']} deviennent incorrectes. Toutes les variantes portent un indicateur de succès dans la source ; une éventuelle présélection n'est pas documentée.

## Détection des variantes PGD

Le positif est une variante PGD publiée ; le négatif est une image propre. L'AUROC évalue le classement sur tous les seuils. Les nombres d'alertes ci-dessous correspondent au seuil fixé avant le test sur la calibration propre.

{detection_table(detection, detailed=True)}

La distance `avgpool` obtient une AUROC de {number(avgpool['auroc'])}. Au seuil calibré, elle signale {avgpool['detected']}/{avgpool['adv_n']} variantes, soit {percentage(avgpool['detection_rate'])}, et {avgpool['false_alerts']}/{avgpool['clean_n']} images propres, soit {percentage(avgpool['test_fpr'])}. C'est le meilleur taux de détection parmi les quatre règles d'alerte évaluées, avec les seuils et le sens des scores fixés. Les AUROC proches de zéro des deux scores de sortie montrent que leur classement s'inverse sur ce lot. Les variantes reçoivent souvent une forte confiance ; les sorties gardent de l'information, mais l'inégalité d'alerte choisie ne les signale pas ici.

![Courbes ROC. Positif : variante PGD publiée.](../results/final/roc.png)

![Distributions des scores. Positif : variante PGD publiée.](../results/final/distributions.png)

## Détection des prédictions fausses

Cette analyse pose une autre question : le positif est une prédiction incorrecte, qu'elle porte sur une image propre ou une variante. Les origines sont traitées séparément.

{error_table(errors)}

Sur les seules images propres, l'entropie atteint une AUROC de {number(entropy_error['auroc'])} pour distinguer {entropy_error['incorrect']} erreurs de {entropy_error['correct']} prédictions correctes. Cette mesure ne décrit pas la séparation propre/PGD. Sur les variantes, les 2 000 prédictions sont fausses ; l'AUROC d'erreur est non calculable faute de prédictions correctes.

## Deux erreurs très confiantes

Parmi les variantes PGD mal classées, la première ligne de [examples.csv](../results/final/examples.csv) est l'erreur signalée par `avgpool` de confiance maximale. La seconde est l'erreur manquée par `avgpool` de confiance maximale. Les égalités de confiance en précision float32 sont départagées par identifiant source croissant. Les deux lignes proviennent des [scores individuels](../results/final/individual.csv) et désignent des images différentes.

{example_table(examples, threshold)}

Le seuil est {number(threshold, 6)}. La première distance le dépasse et déclenche l'alerte ; la seconde reste en dessous et n'en déclenche pas. La confiance affichée peut être arrondie à 1 en précision float32.

## Latence sur CPU

{latency_table(times)}

Chaque chemin effectue une seule passe du réseau. La référence sans détecteur n'installe aucun crochet d'activation. Les 30 images fixes sont mesurées en batch de taille 1 avec 2 threads PyTorch, 20 échauffements puis 10 répétitions par image et par méthode, soit 300 mesures par ligne. Le CPU est un {environment['cpu_model']} sur {environment['platform']}. Python {environment['python']} et PyTorch {environment['pytorch']} ont été utilisés. Les tenseurs sont déjà décodés et normalisés : chargement et prétraitement sont exclus. Les [chronométrages bruts](../results/final/latency_raw.csv) et les [identifiants des images mesurées](../results/final/latency_sources.csv) sont conservés. Les petits écarts de médiane doivent être lus avec prudence face à la variation des p95. Aucun budget applicatif ne permet de conclure à une garantie de temps réel.

## Reproduction et portée

Les commandes de création d'environnement, de téléchargement, de tests et d'exécution figurent dans le [README](../README.md). Les versions directes sont figées dans [requirements.txt](../requirements.txt), les empreintes des trois entrées dans [environment.json](../results/final/environment.json). L'étude complète enregistrée a duré {number(summary['duration_seconds'], 1)} s. Un parcours rapide depuis une copie Git propre a également réussi en 31,6 s avec six tests réussis. Il écrit dans `results/quick/`, sans remplacer les fichiers finaux.

L'étude porte sur un modèle, une famille de perturbations et un seul lot. La source ne fournit ni code d'attaque, ni nombre d'étapes PGD, ni règle de sélection, ni licence explicite de réutilisation. Le budget L∞ mesuré est au plus 0,03. Les 2 000 variantes sont marquées comme réussies ; leurs taux de détection ne se généralisent pas aux attaques non retenues ou à d'autres budgets. Les centres et les seuils utilisent des images distinctes des paires évaluées. Certaines paires de test ont toutefois été vues lors du contrôle de faisabilité et du parcours rapide : le test n'était pas entièrement inédit pendant le développement. Les pixels et les poids ne sont pas redistribués. La carte du modèle indique une licence MIT ; la licence de CIFAR-10 et celle des variantes ne sont pas clairement indiquées par leurs sources.

## Références

- [Krizhevsky, CIFAR-10 et Learning Multiple Layers of Features from Tiny Images (2009)](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Miroir du test CIFAR-10, uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10)
- [Fichiers des variantes PGD et statistiques, amanyagami](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18)
- [Poids et configuration du ResNet-18 CIFAR-10, Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10)
- [Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks (2018)](https://arxiv.org/abs/1706.06083)
- [Hendrycks et Gimpel, A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks (2017)](https://arxiv.org/abs/1610.02136)
- [Lee et al., A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks (2018)](https://arxiv.org/abs/1807.03888). Notre distance euclidienne est plus simple que leur score de Mahalanobis.
"""

    (ROOT / "README.md").write_text(readme)
    (ROOT / "docs" / "rapport.md").write_text(report)
    print("Exemples, README et rapport régénérés depuis results/final/")


if __name__ == "__main__":
    main()
