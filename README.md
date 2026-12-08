# LatentGuard

Un classifieur peut attribuer une très forte probabilité à une mauvaise réponse. LatentGuard étudie si les activations internes d'un ResNet-18 permettent de repérer des variantes adversariales publiées d'images CIFAR-10.

## Méthode

L'étude porte sur 2 000 images propres du [test CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) et leurs 2 000 [variantes PGD déjà publiées](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18). Les [poids évalués](https://huggingface.co/edadaltocg/resnet18_cifar10) sont ceux du modèle utilisé pour les attaques.

Les centres des classes sont estimés sur 1 000 autres images propres. Les seuils d'alerte sont fixés sur 500 images propres distinctes. Un score latent mesure la distance entre la représentation de l'image et le centre de sa classe prédite. Deux couches internes sont comparées à la confiance maximale et à l'entropie de sortie. Le [protocole](docs/protocole.md) précise les séparations, les formules et les conditions de mesure.

## Résultats

Le classifieur classe correctement 1 904 images propres sur 2 000 (95,20 %), contre 0 variantes sur 2 000. Ici, le positif est une variante PGD publiée. Une valeur élevée du score signifie davantage de suspicion.

L'AUROC mesure la qualité du classement sur l'ensemble des seuils. Les deux colonnes d'alertes utilisent, elles, un seuil fixé sur les 500 images de calibration pour viser 5 % de fausses alertes.

| Score | AUROC | Alertes PGD | Fausses alertes |
|---|---:|---:|---:|
| 1 − confiance maximale | 0,015 | 0/2 000 (0,00 %) | 76/2 000 (3,80 %) |
| Entropie | 0,014 | 0/2 000 (0,00 %) | 69/2 000 (3,45 %) |
| Distance layer2 | 0,751 | 361/2 000 (18,05 %) | 109/2 000 (5,45 %) |
| Distance avgpool | 0,970 | 1 613/2 000 (80,65 %) | 89/2 000 (4,45 %) |

Avec les seuils et le sens des scores fixés dans le protocole, `avgpool` donne le meilleur taux de détection des quatre règles évaluées. Les AUROC proches de zéro des scores de sortie indiquent un classement inversé sur ce lot : le réseau est souvent très confiant sur les variantes. Cela ne signifie pas que ses sorties sont sans information. Le [rapport](docs/rapport.md) analyse séparément leur capacité à repérer les prédictions fausses.

![Courbes ROC des quatre scores. Positif : variante PGD publiée.](results/final/roc.png)

La latence médiane de `avgpool` est de 19,9 ms par image, contre 19,7 ms pour le classifieur seul, sur le CPU testé, avec un batch de taille 1. Le chargement et le prétraitement sont exclus. Cette mesure ne garantit pas une utilisation en temps réel.

## Portée

Les résultats concernent un modèle, une famille de perturbations et un lot dont les 2 000 variantes sont marquées comme réussies par la source. Sa règle de sélection est inconnue. Les centres et les seuils ont été ajustés sur des images distinctes des paires de test. Certaines paires de test ont aussi servi au contrôle de faisabilité et au parcours rapide ; le lot n'était donc pas entièrement inédit pendant le développement. Le dépôt ne redistribue ni images ni poids. Le modèle est sous licence MIT, mais les sources des images CIFAR-10 et des variantes ne précisent pas clairement leur licence de réutilisation.

## Reproduction

Avec Python 3.12.3, depuis la racine du dépôt :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py --quick
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py
.venv/bin/python scripts/make_report.py
```

Le téléchargement vérifie les empreintes SHA-256. Le parcours rapide écrit dans `results/quick/` et préserve les [résultats finaux](results/final/detection.csv). L'étude complète enregistrée a pris 106,6 s sur le CPU indiqué dans [environment.json](results/final/environment.json). Le [rapport](docs/rapport.md) donne les effectifs par classe, les seuils, l'analyse des erreurs, la latence et les références. Les [scores individuels](results/final/individual.csv) et les [identifiants des séparations](results/final/splits.csv) permettent de contrôler les chiffres.
