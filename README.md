# LatentGuard

**Question.** Des représentations internes d'un classifieur d'images repèrent-elles des exemples adversariaux publiés mieux que sa confiance de sortie ?

**Données et modèle.** 2 000 paires propre/PGD du test CIFAR-10, avec les poids exacts du ResNet-18 CIFAR-10 de Dadalto. Les deux couches sont `layer2` (128 dimensions après pooling) et `avgpool` (512 dimensions). Référence propre : 1 000 images ; calibration propre : 500 images ; test : 2 000 paires. Le modèle a été entraîné par son auteur sur le train CIFAR-10, distinct de ces lots. LatentGuard est un projet personnel indépendant de Thales.

## Résultats principaux

Positif = **variante PGD publiée** ; négatif = image propre. Les seuils ont été fixés sur la calibration propre, avec 5 % de fausses alertes visés. Les quatre scores portent sur les mêmes paires.

| Score | AUROC propre/PGD | Seuil calibré | Fausses alertes test | PGD détectées | Latence médiane CPU, batch 1 |
|---|---:|---:|---:|---:|---:|
| 1 − confiance max | 0.015 | 0.174617 | 76/2000 (3.80 %) | 0/2000 (0.00 %) | 19.75 ms |
| Entropie | 0.014 | 0.567245 | 69/2000 (3.45 %) | 0/2000 (0.00 %) | 19.79 ms |
| Distance layer2 | 0.751 | 0.504318 | 109/2000 (5.45 %) | 361/2000 (18.05 %) | 19.72 ms |
| Distance avgpool | 0.970 | 4.197545 | 89/2000 (4.45 %) | 1613/2000 (80.65 %) | 19.92 ms |

Le classifieur passe de **1904/2000 (95.20 %)** correctes sur les images propres à **0/2000 (0.00 %)** sur les variantes. La distance `avgpool` sépare le mieux les origines dans ce benchmark ; elle détecte 1613/2 000 variantes au seuil fixé. La confiance et l'entropie de sortie vont souvent dans le sens inverse, car les erreurs PGD sont très confiantes. Ces variantes ont toutes un indicateur de succès dans la source ; les taux ne prédisent donc pas une performance sur des attaques arbitraires. La latence est mesurée sur le CPU local, hors chargement et prétraitement, sans budget applicatif « temps réel ».

![ROC, positif : PGD](results/final/roc.png)

![Distributions des scores, positif : PGD](results/final/distributions.png)

## Reproduire

Python 3.12.3 ; versions directes figées dans [requirements.txt](requirements.txt). Depuis la racine du dépôt :

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/download.py
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py --quick
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python scripts/run.py
.venv/bin/python scripts/make_report.py
```

La vérification rapide écrit dans `results/quick/` et préserve `results/final/`. Le téléchargement reprend les trois fichiers publics, vérifie leurs SHA-256 et les garde hors Git. L'étude complète effectivement exécutée a pris **106.6 s** sur 13th Gen Intel(R) Core(TM) i7-1365U, 2 threads. Une copie Git propre a aussi réussi l'installation, le téléchargement, le parcours rapide en **31,6 s** et les six tests. Les résultats publiés sont des métadonnées et scores dérivés, sans pixels ni poids.

Lire le [protocole](docs/protocole.md), le [rapport](docs/rapport.md), le [code des scores](src/latentguard.py), le [pipeline](scripts/run.py), le [tableau principal](results/final/detection.csv) et les [résultats individuels](results/final/individual.csv).

## Sources et portée

[CIFAR-10, Krizhevsky (2009)](https://www.cs.toronto.edu/~kriz/cifar.html) ; [miroir test uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10) ; [variantes PGD et statistiques, amanyagami](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18) ; [poids, configuration et accuracy du ResNet-18, Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10) ; [PGD, Madry et al. (2018)](https://arxiv.org/abs/1706.06083) ; [confiance max, Hendrycks et Gimpel (2017)](https://arxiv.org/abs/1610.02136) ; [distances aux classes, Lee et al. (2018)](https://arxiv.org/abs/1807.03888). La distance euclidienne implémentée ici est une simplification, et non le score de Mahalanobis de Lee et al.

Le dépôt des variantes ne précise pas de licence, d'indices source ni de procédure complète de génération. Nous avons vérifié l'appariement pixel par pixel avec 2 000 indices CIFAR-10 uniques et l'identité SHA-256 des poids. Son fichier marque 2 000/2 000 attaques réussies ; la règle éventuelle de présélection n'est pas documentée. La source CIFAR-10 indique également une licence inconnue : les données et poids sont téléchargés pour l'analyse, jamais redistribués ici.
