# Rapport expérimental

## Données et modèle

Le [test CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10) fournit 10 000 images de 32 × 32 pixels et leurs labels. Le [fichier PGD publié](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18) contient 2 000 variantes, leurs vrais labels et un indicateur de succès vrai pour chaque ligne. Les indices d'origine ne sont pas fournis. L'appariement aux images propres retrouve 2 000 indices uniques, avec concordance des labels et une différence absolue maximale de 0,03000 sur des pixels dans [0, 1]. Aucune attaque n'a été générée pour LatentGuard.

Le [ResNet-18 CIFAR-10 de Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10) est figé en mode évaluation. L'empreinte SHA-256 de ses poids, `f656242526b567dbd46857276acbcfcb4ee74a7f8a7ae5e56557b7e8fa5d914a`, est identique à celle du fichier fourni avec les variantes. Le modèle a été entraîné sur le train CIFAR-10 officiel. Ses auteurs annoncent 94,98 % d'accuracy sur le test complet. Notre résultat propre est calculé seulement sur les 2 000 images appariées. Les images propres et les variantes reçoivent la même normalisation : moyenne `(0.4914, 0.4822, 0.4465)`, écart-type `(0.2023, 0.1994, 0.2010)`. Les dix sorties suivent l'ordre des classes CIFAR-10.

## Séparations et scores

Le [protocole](protocole.md) et la [configuration](../config.json) ont été établis avant l'évaluation complète. Une image source et sa variante restent dans le même groupe. La référence propre comprend 1 000 images, soit 100 par classe, et sert uniquement à calculer les centres. Les 500 images propres de calibration, soit 50 par classe, servent uniquement à fixer les seuils. Le test contient les 2 000 images propres appariées et leurs 2 000 variantes PGD. Ces rôles n'ont aucun identifiant en commun dans [splits.csv](../results/final/splits.csv). Ils proviennent du test CIFAR-10 officiel, distinct du train utilisé par l'auteur du modèle. La carte du modèle ne fournit pas d'identifiants d'entraînement individuels.

| Classe | Référence | Calibration | Test : paires |
|---|---:|---:|---:|
| airplane | 100 | 50 | 200 |
| automobile | 100 | 50 | 204 |
| bird | 100 | 50 | 202 |
| cat | 100 | 50 | 198 |
| deer | 100 | 50 | 184 |
| dog | 100 | 50 | 192 |
| frog | 100 | 50 | 200 |
| horse | 100 | 50 | 202 |
| ship | 100 | 50 | 195 |
| truck | 100 | 50 | 223 |

Les deux scores de sortie sont `1 − max softmax(z)` et l'entropie `−Σ p log(max(p, 10⁻¹²))`, avec logarithme naturel. Les activations `layer2` passent de 128 × 16 × 16 à 128 valeurs par moyenne spatiale ; `avgpool` passe de 512 × 1 × 1 à 512 valeurs. Pour chaque couche, la distance euclidienne est calculée entre la représentation de l'image et le centre de sa classe prédite. Le vrai label de test ne sert pas au score. Plus le score est élevé, plus l'image est suspecte. Une alerte est émise si le score dépasse strictement le quantile supérieur de calibration propre à 95 %. Chaque score donne 24 alertes sur les 500 images de calibration. Ce réglage n'impose pas exactement 5 % sur un autre lot.

## Performance du classifieur

Sur les paires, 1904/2000 images propres sont correctement classées, soit 95,20 %. Aucune des 2000 variantes PGD ne l'est. La prédiction change pour 1926/2000 paires, soit 96,30 %. Parmi les 1904 images initialement correctes, 1904 deviennent incorrectes. Toutes les variantes portent un indicateur de succès dans la source ; une éventuelle présélection n'est pas documentée.

## Détection des variantes PGD

Le positif est une variante PGD publiée ; le négatif est une image propre. L'AUROC évalue le classement sur tous les seuils. Les nombres d'alertes ci-dessous correspondent au seuil fixé avant le test sur la calibration propre.

| Score | AUROC propre/PGD | Seuil | Alertes PGD | Fausses alertes |
|---|---:|---:|---:|---:|
| 1 − confiance maximale | 0,015 | 0,174617 | 0/2 000 (0,00 %) | 76/2 000 (3,80 %) |
| Entropie | 0,014 | 0,567245 | 0/2 000 (0,00 %) | 69/2 000 (3,45 %) |
| Distance layer2 | 0,751 | 0,504318 | 361/2 000 (18,05 %) | 109/2 000 (5,45 %) |
| Distance avgpool | 0,970 | 4,197545 | 1 613/2 000 (80,65 %) | 89/2 000 (4,45 %) |

La distance `avgpool` obtient une AUROC de 0,970. Au seuil calibré, elle signale 1613/2000 variantes, soit 80,65 %, et 89/2000 images propres, soit 4,45 %. C'est le meilleur taux de détection parmi les quatre règles d'alerte évaluées, avec les seuils et le sens des scores fixés. Les AUROC proches de zéro des deux scores de sortie montrent que leur classement s'inverse sur ce lot. Les variantes reçoivent souvent une forte confiance ; les sorties gardent de l'information, mais l'inégalité d'alerte choisie ne les signale pas ici.

![Courbes ROC. Positif : variante PGD publiée.](../results/final/roc.png)

![Distributions des scores. Positif : variante PGD publiée.](../results/final/distributions.png)

## Détection des prédictions fausses

Cette analyse pose une autre question : le positif est une prédiction incorrecte, qu'elle porte sur une image propre ou une variante. Les origines sont traitées séparément.

| Score | Images propres : AUROC erreur | Prédictions correctes / fausses | Variantes PGD |
|---|---:|---:|---|
| 1 − confiance maximale | 0,932 | 1904 / 96 | non calculable (0 correctes, 2000 fausses) |
| Entropie | 0,933 | 1904 / 96 | non calculable (0 correctes, 2000 fausses) |
| Distance layer2 | 0,574 | 1904 / 96 | non calculable (0 correctes, 2000 fausses) |
| Distance avgpool | 0,910 | 1904 / 96 | non calculable (0 correctes, 2000 fausses) |

Sur les seules images propres, l'entropie atteint une AUROC de 0,933 pour distinguer 96 erreurs de 1904 prédictions correctes. Cette mesure ne décrit pas la séparation propre/PGD. Sur les variantes, les 2 000 prédictions sont fausses ; l'AUROC d'erreur est non calculable faute de prédictions correctes.

## Deux erreurs très confiantes

Parmi les variantes PGD mal classées, la première ligne de [examples.csv](../results/final/examples.csv) est l'erreur signalée par `avgpool` de confiance maximale. La seconde est l'erreur manquée par `avgpool` de confiance maximale. Les égalités de confiance en précision float32 sont départagées par identifiant source croissant. Les deux lignes proviennent des [scores individuels](../results/final/individual.csv) et désignent des images différentes.

| Variante PGD | Vraie classe | Prédiction | Confiance max | Score avgpool | Seuil | Décision |
|---|---|---|---:|---:|---:|---|
| `cifar10-test-00028` | truck | automobile | 1,000000000 | 6,550659 | 4,197545 | Alerte |
| `cifar10-test-00033` | dog | frog | 0,999999881 | 4,143425 | 4,197545 | Pas d'alerte |

Le seuil est 4,197545. La première distance le dépasse et déclenche l'alerte ; la seconde reste en dessous et n'en déclenche pas. La confiance affichée peut être arrondie à 1 en précision float32.

## Latence sur CPU

| Chemin | Médiane | p95 | Surcoût médian |
|---|---:|---:|---:|
| Classifieur seul | 19,705 ms | 48,970 ms | 0,000 ms |
| Classifieur + 1 − confiance maximale | 19,748 ms | 39,128 ms | 0,043 ms |
| Classifieur + Entropie | 19,792 ms | 45,038 ms | 0,087 ms |
| Classifieur + Distance layer2 | 19,724 ms | 29,950 ms | 0,020 ms |
| Classifieur + Distance avgpool | 19,925 ms | 41,347 ms | 0,220 ms |

Chaque chemin effectue une seule passe du réseau. La référence sans détecteur n'installe aucun crochet d'activation. Les 30 images fixes sont mesurées en batch de taille 1 avec 2 threads PyTorch, 20 échauffements puis 10 répétitions par image et par méthode, soit 300 mesures par ligne. Le CPU est un 13th Gen Intel(R) Core(TM) i7-1365U sur Linux-7.0.0-44-generic-x86_64-with-glibc2.39. Python 3.12.3 et PyTorch 2.15.0+cpu ont été utilisés. Les tenseurs sont déjà décodés et normalisés : chargement et prétraitement sont exclus. Les [chronométrages bruts](../results/final/latency_raw.csv) et les [identifiants des images mesurées](../results/final/latency_sources.csv) sont conservés. Les petits écarts de médiane doivent être lus avec prudence face à la variation des p95. Aucun budget applicatif ne permet de conclure à une garantie de temps réel.

## Reproduction et portée

Les commandes de création d'environnement, de téléchargement, de tests et d'exécution figurent dans le [README](../README.md). Les versions directes sont figées dans [requirements.txt](../requirements.txt), les empreintes des trois entrées dans [environment.json](../results/final/environment.json). L'étude complète enregistrée a duré 106,6 s. Un parcours rapide depuis une copie Git propre a également réussi en 31,6 s avec six tests réussis. Il écrit dans `results/quick/`, sans remplacer les fichiers finaux.

L'étude porte sur un modèle, une famille de perturbations et un seul lot. La source ne fournit ni code d'attaque, ni nombre d'étapes PGD, ni règle de sélection, ni licence explicite de réutilisation. Le budget L∞ mesuré est au plus 0,03. Les 2 000 variantes sont marquées comme réussies ; leurs taux de détection ne se généralisent pas aux attaques non retenues ou à d'autres budgets. Les centres et les seuils utilisent des images distinctes des paires évaluées. Certaines paires de test ont toutefois été vues lors du contrôle de faisabilité et du parcours rapide : le test n'était pas entièrement inédit pendant le développement. Les pixels et les poids ne sont pas redistribués. La carte du modèle indique une licence MIT ; la licence de CIFAR-10 et celle des variantes ne sont pas clairement indiquées par leurs sources.

## Références

- [Krizhevsky, CIFAR-10 et Learning Multiple Layers of Features from Tiny Images (2009)](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Miroir du test CIFAR-10, uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10)
- [Fichiers des variantes PGD et statistiques, amanyagami](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18)
- [Poids et configuration du ResNet-18 CIFAR-10, Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10)
- [Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks (2018)](https://arxiv.org/abs/1706.06083)
- [Hendrycks et Gimpel, A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks (2017)](https://arxiv.org/abs/1610.02136)
- [Lee et al., A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks (2018)](https://arxiv.org/abs/1807.03888). Notre distance euclidienne est plus simple que leur score de Mahalanobis.
