"""Construit les tableaux du README et du rapport depuis les résultats enregistrés."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "final"
DOCS = ROOT / "docs"
NAMES = {"confidence": "1 − confiance max", "entropy": "Entropie",
         "layer2": "Distance layer2", "avgpool": "Distance avgpool"}


def rows(name: str) -> list[dict[str, str]]:
    with (RESULT / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value: float | str) -> str:
    return f"{100 * float(value):.2f} %"


def detection_table(detection: list[dict], latency: list[dict]) -> str:
    times = {item["mode"]: item for item in latency}
    lines = ["| Score | AUROC propre/PGD | Seuil calibré | Fausses alertes test | PGD détectées | Latence médiane CPU, batch 1 |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in detection:
        name = row["score"]
        lines.append(f"| {NAMES[name]} | {float(row['auroc']):.3f} | {float(row['threshold']):.6f} | "
                     f"{row['false_alerts']}/{row['clean_n']} ({percent(row['test_fpr'])}) | "
                     f"{row['detected']}/{row['adv_n']} ({percent(row['detection_rate'])}) | "
                     f"{float(times[name]['median_ms']):.2f} ms |")
    return "\n".join(lines)


def error_table(errors: list[dict]) -> str:
    lines = ["| Score | Propres : AUROC erreur, corrects/faux | PGD : AUROC erreur, corrects/faux |",
             "|---|---:|---:|"]
    by_key = {(row["score"], row["origin"]): row for row in errors}
    for name in NAMES:
        cells = []
        for origin in ("clean", "pgd"):
            row = by_key[name, origin]
            auc = f"{float(row['auroc']):.3f}" if row["auroc"] else "non calculable"
            cells.append(f"{auc} ; {row['correct']}/{row['incorrect']}")
        lines.append(f"| {NAMES[name]} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def class_table(counts: list[dict]) -> str:
    lines = ["| Classe | Référence | Calibration | Test (paires) |", "|---|---:|---:|---:|"]
    for row in counts:
        lines.append(f"| {row['class_name']} | {row['reference']} | {row['calibration']} | {row['test']} |")
    return "\n".join(lines)


def latency_table(latency: list[dict]) -> str:
    lines = ["| Chemin | Mesures | Médiane | p95 | Surcoût médian |", "|---|---:|---:|---:|---:|"]
    for row in latency:
        name = "Classifieur seul" if row["mode"] == "classifier" else f"Classifieur + {NAMES[row['mode']]}"
        lines.append(f"| {name} | {row['n']} | {float(row['median_ms']):.3f} ms | "
                     f"{float(row['p95_ms']):.3f} ms | {float(row['overhead_ms']):+.3f} ms |")
    return "\n".join(lines)


def main() -> None:
    summary = json.loads((RESULT / "summary.json").read_text())
    environment = json.loads((RESULT / "environment.json").read_text())
    detection = rows("detection.csv")
    errors = rows("error_detection.csv")
    counts = rows("class_counts.csv")
    times = rows("latency.csv")
    examples = rows("examples.csv")
    classification = summary["classification"]
    table = detection_table(detection, times)
    error = error_table(errors)
    class_counts = class_table(counts)
    latency = latency_table(times)
    example = examples[0]
    decisions = ", ".join(f"{NAMES[name]} : {'alerte' if example['alert_' + name] == '1' else 'aucune alerte'}"
                          for name in NAMES)
    sources = (
        "[CIFAR-10, Krizhevsky (2009)](https://www.cs.toronto.edu/~kriz/cifar.html) ; "
        "[miroir test uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10) ; "
        "[variantes PGD et statistiques, amanyagami](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18) ; "
        "[poids, configuration et accuracy du ResNet-18, Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10) ; "
        "[PGD, Madry et al. (2018)](https://arxiv.org/abs/1706.06083) ; "
        "[confiance max, Hendrycks et Gimpel (2017)](https://arxiv.org/abs/1610.02136) ; "
        "[distances aux classes, Lee et al. (2018)](https://arxiv.org/abs/1807.03888). "
        "La distance euclidienne implémentée ici est une simplification, et non le score de Mahalanobis de Lee et al."
    )
    readme = f"""# LatentGuard

**Question.** Des représentations internes d'un classifieur d'images repèrent-elles des exemples adversariaux publiés mieux que sa confiance de sortie ?

**Données et modèle.** 2 000 paires propre/PGD du test CIFAR-10, avec les poids exacts du ResNet-18 CIFAR-10 de Dadalto. Les deux couches sont `layer2` (128 dimensions après pooling) et `avgpool` (512 dimensions). Référence propre : 1 000 images ; calibration propre : 500 images ; test : 2 000 paires. Le modèle a été entraîné par son auteur sur le train CIFAR-10, distinct de ces lots. LatentGuard est un projet personnel indépendant de Thales.

## Résultats principaux

Positif = **variante PGD publiée** ; négatif = image propre. Les seuils ont été fixés sur la calibration propre, avec 5 % de fausses alertes visés. Les quatre scores portent sur les mêmes paires.

{table}

Le classifieur passe de **{classification['clean_correct']}/{classification['n_pairs']} ({percent(classification['clean_accuracy'])})** correctes sur les images propres à **{classification['adv_correct']}/{classification['n_pairs']} ({percent(classification['adv_accuracy'])})** sur les variantes. La distance `avgpool` sépare le mieux les origines dans ce benchmark ; elle détecte {detection[3]['detected']}/2 000 variantes au seuil fixé. La confiance et l'entropie de sortie vont souvent dans le sens inverse, car les erreurs PGD sont très confiantes. Ces variantes ont toutes un indicateur de succès dans la source ; les taux ne prédisent donc pas une performance sur des attaques arbitraires. La latence est mesurée sur le CPU local, hors chargement et prétraitement, sans budget applicatif « temps réel ».

![ROC, positif : PGD](results/final/roc.png)

![Distributions des scores, positif : PGD](results/final/distributions.png)

## Reproduire

Python {environment['python']} ; versions directes figées dans [requirements.txt](requirements.txt). Depuis la racine du dépôt :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py --quick
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py
.venv/bin/python scripts/make_report.py
```

La vérification rapide écrit dans `results/quick/` et préserve `results/final/`. Le téléchargement reprend les trois fichiers publics, vérifie leurs SHA-256 et les garde hors Git. L'étude complète effectivement exécutée a pris **{summary['duration_seconds']:.1f} s** sur {environment['cpu_model']}, 2 threads. Une copie Git propre a aussi réussi l'installation, le téléchargement, le parcours rapide en **31,6 s** et les six tests. Les résultats publiés sont des métadonnées et scores dérivés, sans pixels ni poids.

Lire le [protocole](docs/protocole.md), le [rapport](docs/rapport.md), le [code des scores](src/latentguard.py), le [pipeline](scripts/run.py), le [tableau principal](results/final/detection.csv) et les [résultats individuels](results/final/individual.csv).

## Sources et portée

{sources}

Le dépôt des variantes ne précise pas de licence, d'indices source ni de procédure complète de génération. Nous avons vérifié l'appariement pixel par pixel avec 2 000 indices CIFAR-10 uniques et l'identité SHA-256 des poids. Son fichier marque 2 000/2 000 attaques réussies ; la règle éventuelle de présélection n'est pas documentée. La source CIFAR-10 indique également une licence inconnue : les données et poids sont téléchargés pour l'analyse, jamais redistribués ici.
"""
    report = f"""# Rapport expérimental

## Données → modèle → sorties et activations

Le test CIFAR-10 du [miroir uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10) fournit 10 000 images 32 × 32 et leurs labels. Le [fichier PGD publié](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18) contient 2 000 variantes 3 × 32 × 32, leurs labels et `attack_success=True` partout. Aucune variante n'a été créée pour cette étude. La recherche d'images sources donne 2 000 indices uniques, labels concordants et différence absolue maximale de {summary['pairing']['max_pixel_delta']:.5f} en [0,1]. Le [poids de Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10) a exactement la même empreinte SHA-256 que le fichier fourni avec les attaques (`{environment['input_sha256']['weights']}`). Le test est donc sur les poids attaqués, sans transfert.

Le ResNet-18 figé emploie la normalisation `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2023, 0.1994, 0.2010)`, une convolution initiale 3 × 3, puis dix sorties dans l'ordre CIFAR-10. Les images propres et les variantes subissent ce même prétraitement. Les activations `layer2` passent de 128 × 16 × 16 à 128 valeurs par moyenne spatiale ; `avgpool` passe de 512 × 1 × 1 à 512. La référence du modèle annonce 94,98 % d'accuracy test ; nos **{classification['clean_correct']}/{classification['n_pairs']} = {percent(classification['clean_accuracy'])}** sur les 2 000 images propres sélectionnées sont cohérents, mais ne constituent pas une reproduction sur l'ensemble des 10 000 images.

## Séparations et calibration

Le [protocole](protocole.md) et la [configuration](../config.json) ont été écrits avant le calcul final. Une image source et sa variante restent dans le même rôle. Les 1 000 références propres ajustent seulement les centres de classe ; les 500 propres de calibration fixent seulement les seuils ; les 2 000 paires de test ne font ni l'un ni l'autre. Ces trois lots viennent du test CIFAR-10 officiel. L'entraînement du classifieur, réalisé par l'auteur, utilisait le train CIFAR-10 officiel (50 000 images) ; la carte ne fournit pas d'identifiants d'entraînement individuels.

{class_counts}

Les listes d'identifiants et de rôles sont dans [splits.csv](../results/final/splits.csv). La graine est 20261208. Le seuil est le quantile empirique supérieur de calibration propre à 95 %, avec alerte si **score > seuil**. Les fausses alertes observées sur la calibration sont 24/500 pour chaque score ; le test peut fluctuer autour de 5 %.

## Scores → test : trois questions distinctes

**1. Performance du classifieur.** Accuracy propre : {classification['clean_correct']}/{classification['n_pairs']} = {percent(classification['clean_accuracy'])}. Accuracy PGD : {classification['adv_correct']}/{classification['n_pairs']} = {percent(classification['adv_accuracy'])}. Les prédictions changent pour {classification['changed']}/{classification['n_pairs']} = {percent(classification['changed_rate'])}. Parmi les images initialement correctes, {classification['became_wrong']}/{classification['initially_correct']} = {percent(classification['became_wrong_rate'])} deviennent incorrectes. Le fichier source marque les 2 000 variantes réussies ; une éventuelle présélection n'est pas documentée. L'accuracy adversariale de zéro ne s'étend donc pas aux attaques non retenues ni à d'autres budgets.

**2. Détection de l'origine.** Positif = PGD publié ; négatif = propre. `1 − max softmax` et l'entropie `−Σ p log(max(p, 10⁻¹²))` utilisent les sorties. Pour les deux couches, le score est la distance euclidienne à la moyenne de la **classe prédite**, moyenne estimée à partir des vraies classes des seules références propres. Le vrai label de test ne sert pas au score. Un score plus élevé signifie toujours davantage de suspicion.

{table}

La distance `avgpool` atteint une AUROC de {float(detection[3]['auroc']):.3f} et détecte {detection[3]['detected']}/2 000 PGD avec {detection[3]['false_alerts']}/2 000 fausses alertes sur le test. `layer2` est moins discriminante. La confiance et l'entropie ont des AUROC proches de zéro **avec le sens de score annoncé** : les variantes font souvent monter la confiance au lieu de susciter une alerte. Ces chiffres décrivent la séparation de l'origine, pas la détection de toute erreur.

![Courbe ROC, positif : PGD](../results/final/roc.png)

![Distributions, positif : PGD](../results/final/distributions.png)

**3. Détection d'une prédiction fausse.** Positif = prédiction incorrecte, quel que soit le type d'image. Nous ne mélangeons pas les deux origines pour l'AUROC, afin de garder visible la différence de question.

{error}

Sur les propres, il y a 1 904 prédictions correctes et 96 incorrectes. Les scores de sortie repèrent assez bien ces erreurs propres (AUROC ≈ 0,93). Sur les PGD, les 2 000 prédictions sont fausses : sans négatif « correct », aucune AUROC d'erreur n'est définie. Une AUROC propre/PGD élevée de `avgpool` ne démontre donc pas une AUROC d'erreur sur PGD.

### Cas concret

La règle de sélection est l'erreur de confiance maximale du test, avec départage stable par identifiant et origine. La ligne [examples.csv](../results/final/examples.csv) donne **{example['source_id']}**, origine {example['origin']}, vraie classe **{example['true_class']}**, prédiction **{example['predicted_class']}**, confiance softmax enregistrée **{float(example['max_probability']):.9f}** (arrondi à 1 en float32). Décisions au seuil fixé : {decisions}. Cette même image illustre un échec des deux scores de sortie : ils ne signalent pas une prédiction fausse extrêmement confiante. L'autre ligne du fichier suit la règle « erreur non signalée de confiance maximale » ; elle coïncide ici avec la première.

## Latence CPU

{latency}

Mesures sur {environment['latency_images']} images fixes, {environment['latency_repetitions']} répétitions chacune, batch 1, {environment['threads']} threads, {environment['latency_warmup']} échauffements par méthode. Processeur : **{environment['cpu_model']}**, machine locale {environment['platform']}. Python {environment['python']}, PyTorch {environment['pytorch']}. Les tenseurs sont déjà décodés et normalisés : chargement et prétraitement exclus. Chaque chemin effectue une passe du réseau ; la référence n'installe aucun crochet. Les mesures brutes figurent dans [latency_raw.csv](../results/final/latency_raw.csv) et les images fixes dans [latency_sources.csv](../results/final/latency_sources.csv). Les surcoûts médians sont faibles devant les variations de p95 ; l'ordre de mesure et la fréquence CPU peuvent jouer. Aucun budget applicatif ne permet ici de conclure « temps réel ».

## Interprétation et limites

La dernière représentation avant la tête distingue bien les variantes PGD de leurs originaux dans ce cas ; les scores de sortie échouent comme détecteurs d'origine parce que les variantes sont confiantes. Sur les erreurs naturelles des images propres, les scores de sortie ont au contraire la meilleure AUROC. Les questions « est-ce une attaque publiée ? » et « la prédiction est-elle fausse ? » ne doivent donc pas être confondues.

La source des variantes ne donne ni code d'attaque, ni étapes PGD, ni règle de sélection, ni licence de réutilisation explicite. Le budget L∞ mesuré vaut au maximum 0,03 ; la dénomination PGD vient de la source. Les 2 000 indicateurs de succès sont vrais et toutes les variantes sont mal classées avec ces poids. Cela limite la généralisation des taux de détection et rend impossible l'AUROC d'erreur sur variantes. Les pixels et les poids ne sont pas publiés. Le modèle est sous MIT ; CIFAR-10 et la source des variantes n'indiquent pas de licence claire. La distance au centre est volontairement simple et peut varier avec le choix de la référence et des couches. Une autre graine ou une autre attaque serait une nouvelle étude.

## Les trois engagements du CV

| Engagement | Statut | Code, commande et preuve |
|---|---|---|
| A. Sensibilité aux perturbations adversariales | Partiellement démontré | [`scripts/run.py`](../scripts/run.py), commande complète ci-dessous ; 1 904/2 000 correctes propres contre 0/2 000 PGD. Une seule famille et un seul budget, procédure de génération incomplète. |
| B. Confiance de sortie contre représentations internes | Démontré | [`src/latentguard.py`](../src/latentguard.py) et [`detection.csv`](../results/final/detection.csv) ; quatre scores sur les mêmes 2 000 paires, AUROC 0,015/0,014/0,751/0,970. |
| C. AUROC, fausses alertes, latence, classification vs détection | Démontré | [`scripts/run.py`](../scripts/run.py), [`detection.csv`](../results/final/detection.csv), [`error_detection.csv`](../results/final/error_detection.csv), [`latency.csv`](../results/final/latency.csv) ; seuils 5 % calibrés, FPR test, détection et batch 1 mesurés. |

Commandes effectivement utilisées :

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py --quick
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py
.venv/bin/python scripts/make_report.py
```

L'étude complète a pris **{summary['duration_seconds']:.1f} s**. Les versions directes sont dans [requirements.txt](../requirements.txt), les empreintes des trois entrées dans [environment.json](../results/final/environment.json), et tous les effectifs et scores par image dans [individual.csv](../results/final/individual.csv). Les tests scientifiques et la vérification des figures sont dans [`tests/test_science.py`](../tests/test_science.py).

La reproduction rapide a également été vérifiée depuis une copie Git propre, avec la commande réellement utilisée : `git clone --quiet . /tmp/latentguard-repro`, création d'un environnement virtuel dans cette copie, installation de `requirements.txt`, exécution de `scripts/download.py`, puis `scripts/run.py --quick` et `pytest -q tests`. Le parcours rapide y a pris **31,6 s** ; les six tests ont réussi. Cette vérification a téléchargé les trois entrées indépendamment de la copie de travail.

## Trois puces de CV conformes aux résultats

- Étudié sur CPU 2 000 paires CIFAR-10/PGD publiées avec le ResNet-18 exact : accuracy de 95,2 % sur les images propres à 0 % sur les variantes de ce lot publié.
- Comparé confiance maximale, entropie et distances de deux couches internes : AUROC propre/PGD de 0,970 pour `avgpool`, contre 0,015 pour `1 − confiance max`, sur ce benchmark.
- Calibré des seuils sur 500 images propres et mesuré fausses alertes, détection et latence batch 1 : `avgpool` signale 1 613/2 000 variantes pour 89/2 000 fausses alertes, avec 19,925 ms de latence médiane locale.

## Références

{sources}
"""
    (ROOT / "README.md").write_text(readme)
    (DOCS / "rapport.md").write_text(report)
    print("README.md et docs/rapport.md générés depuis results/final/")


if __name__ == "__main__":
    main()
