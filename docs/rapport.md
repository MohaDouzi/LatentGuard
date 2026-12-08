# Rapport expérimental

## Données → modèle → sorties et activations

Le test CIFAR-10 du [miroir uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10) fournit 10 000 images 32 × 32 et leurs labels. Le [fichier PGD publié](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18) contient 2 000 variantes 3 × 32 × 32, leurs labels et `attack_success=True` partout. Aucune variante n'a été créée pour cette étude. La recherche d'images sources donne 2 000 indices uniques, labels concordants et différence absolue maximale de 0.03000 en [0,1]. Le [poids de Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10) a exactement la même empreinte SHA-256 que le fichier fourni avec les attaques (`f656242526b567dbd46857276acbcfcb4ee74a7f8a7ae5e56557b7e8fa5d914a`). Le test est donc sur les poids attaqués, sans transfert.

Le ResNet-18 figé emploie la normalisation `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2023, 0.1994, 0.2010)`, une convolution initiale 3 × 3, puis dix sorties dans l'ordre CIFAR-10. Les images propres et les variantes subissent ce même prétraitement. Les activations `layer2` passent de 128 × 16 × 16 à 128 valeurs par moyenne spatiale ; `avgpool` passe de 512 × 1 × 1 à 512. La référence du modèle annonce 94,98 % d'accuracy test ; nos **1904/2000 = 95.20 %** sur les 2 000 images propres sélectionnées sont cohérents, mais ne constituent pas une reproduction sur l'ensemble des 10 000 images.

## Séparations et calibration

Le [protocole](protocole.md) et la [configuration](../config.json) ont été écrits avant le calcul final. Une image source et sa variante restent dans le même rôle. Les 1 000 références propres ajustent seulement les centres de classe ; les 500 propres de calibration fixent seulement les seuils ; les 2 000 paires de test ne font ni l'un ni l'autre. Ces trois lots viennent du test CIFAR-10 officiel. L'entraînement du classifieur, réalisé par l'auteur, utilisait le train CIFAR-10 officiel (50 000 images) ; la carte ne fournit pas d'identifiants d'entraînement individuels.

| Classe | Référence | Calibration | Test (paires) |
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

Les listes d'identifiants et de rôles sont dans [splits.csv](../results/final/splits.csv). La graine est 20261208. Le seuil est le quantile empirique supérieur de calibration propre à 95 %, avec alerte si **score > seuil**. Les fausses alertes observées sur la calibration sont 24/500 pour chaque score ; le test peut fluctuer autour de 5 %.

## Scores → test : trois questions distinctes

**1. Performance du classifieur.** Accuracy propre : 1904/2000 = 95.20 %. Accuracy PGD : 0/2000 = 0.00 %. Les prédictions changent pour 1926/2000 = 96.30 %. Parmi les images initialement correctes, 1904/1904 = 100.00 % deviennent incorrectes. Le fichier source marque les 2 000 variantes réussies ; une éventuelle présélection n'est pas documentée. L'accuracy adversariale de zéro ne s'étend donc pas aux attaques non retenues ni à d'autres budgets.

**2. Détection de l'origine.** Positif = PGD publié ; négatif = propre. `1 − max softmax` et l'entropie `−Σ p log(max(p, 10⁻¹²))` utilisent les sorties. Pour les deux couches, le score est la distance euclidienne à la moyenne de la **classe prédite**, moyenne estimée à partir des vraies classes des seules références propres. Le vrai label de test ne sert pas au score. Un score plus élevé signifie toujours davantage de suspicion.

| Score | AUROC propre/PGD | Seuil calibré | Fausses alertes test | PGD détectées | Latence médiane CPU, batch 1 |
|---|---:|---:|---:|---:|---:|
| 1 − confiance max | 0.015 | 0.174617 | 76/2000 (3.80 %) | 0/2000 (0.00 %) | 19.75 ms |
| Entropie | 0.014 | 0.567245 | 69/2000 (3.45 %) | 0/2000 (0.00 %) | 19.79 ms |
| Distance layer2 | 0.751 | 0.504318 | 109/2000 (5.45 %) | 361/2000 (18.05 %) | 19.72 ms |
| Distance avgpool | 0.970 | 4.197545 | 89/2000 (4.45 %) | 1613/2000 (80.65 %) | 19.92 ms |

La distance `avgpool` atteint une AUROC de 0.970 et détecte 1613/2 000 PGD avec 89/2 000 fausses alertes sur le test. `layer2` est moins discriminante. La confiance et l'entropie ont des AUROC proches de zéro **avec le sens de score annoncé** : les variantes font souvent monter la confiance au lieu de susciter une alerte. Ces chiffres décrivent la séparation de l'origine, pas la détection de toute erreur.

![Courbe ROC, positif : PGD](../results/final/roc.png)

![Distributions, positif : PGD](../results/final/distributions.png)

**3. Détection d'une prédiction fausse.** Positif = prédiction incorrecte, quel que soit le type d'image. Nous ne mélangeons pas les deux origines pour l'AUROC, afin de garder visible la différence de question.

| Score | Propres : AUROC erreur, corrects/faux | PGD : AUROC erreur, corrects/faux |
|---|---:|---:|
| 1 − confiance max | 0.932 ; 1904/96 | non calculable ; 0/2000 |
| Entropie | 0.933 ; 1904/96 | non calculable ; 0/2000 |
| Distance layer2 | 0.574 ; 1904/96 | non calculable ; 0/2000 |
| Distance avgpool | 0.910 ; 1904/96 | non calculable ; 0/2000 |

Sur les propres, il y a 1 904 prédictions correctes et 96 incorrectes. Les scores de sortie repèrent assez bien ces erreurs propres (AUROC ≈ 0,93). Sur les PGD, les 2 000 prédictions sont fausses : sans négatif « correct », aucune AUROC d'erreur n'est définie. Une AUROC propre/PGD élevée de `avgpool` ne démontre donc pas une AUROC d'erreur sur PGD.

### Cas concret

La règle de sélection est l'erreur de confiance maximale du test, avec départage stable par identifiant et origine. La ligne [examples.csv](../results/final/examples.csv) donne **cifar10-test-09997**, origine pgd, vraie classe **dog**, prédiction **bird**, confiance softmax enregistrée **1.000000000** (arrondi à 1 en float32). Décisions au seuil fixé : 1 − confiance max : aucune alerte, Entropie : aucune alerte, Distance layer2 : alerte, Distance avgpool : alerte. Cette même image illustre un échec des deux scores de sortie : ils ne signalent pas une prédiction fausse extrêmement confiante. L'autre ligne du fichier suit la règle « erreur non signalée de confiance maximale » ; elle coïncide ici avec la première.

## Latence CPU

| Chemin | Mesures | Médiane | p95 | Surcoût médian |
|---|---:|---:|---:|---:|
| Classifieur seul | 300 | 19.705 ms | 48.970 ms | +0.000 ms |
| Classifieur + 1 − confiance max | 300 | 19.748 ms | 39.128 ms | +0.043 ms |
| Classifieur + Entropie | 300 | 19.792 ms | 45.038 ms | +0.087 ms |
| Classifieur + Distance layer2 | 300 | 19.724 ms | 29.950 ms | +0.020 ms |
| Classifieur + Distance avgpool | 300 | 19.925 ms | 41.347 ms | +0.220 ms |

Mesures sur 30 images fixes, 10 répétitions chacune, batch 1, 2 threads, 20 échauffements par méthode. Processeur : **13th Gen Intel(R) Core(TM) i7-1365U**, machine locale Linux-7.0.0-44-generic-x86_64-with-glibc2.39. Python 3.12.3, PyTorch 2.15.0+cpu. Les tenseurs sont déjà décodés et normalisés : chargement et prétraitement exclus. Chaque chemin effectue une passe du réseau ; la référence n'installe aucun crochet. Les mesures brutes figurent dans [latency_raw.csv](../results/final/latency_raw.csv) et les images fixes dans [latency_sources.csv](../results/final/latency_sources.csv). Les surcoûts médians sont faibles devant les variations de p95 ; l'ordre de mesure et la fréquence CPU peuvent jouer. Aucun budget applicatif ne permet ici de conclure « temps réel ».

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

L'étude complète a pris **106.6 s**. Les versions directes sont dans [requirements.txt](../requirements.txt), les empreintes des trois entrées dans [environment.json](../results/final/environment.json), et tous les effectifs et scores par image dans [individual.csv](../results/final/individual.csv). Les tests scientifiques et la vérification des figures sont dans [`tests/test_science.py`](../tests/test_science.py).

La reproduction rapide a également été vérifiée depuis une copie Git propre, avec la commande réellement utilisée : `git clone --quiet . /tmp/latentguard-repro`, création d'un environnement virtuel dans cette copie, installation de `requirements.txt`, exécution de `scripts/download.py`, puis `scripts/run.py --quick` et `pytest -q tests`. Le parcours rapide y a pris **31,6 s** ; les six tests ont réussi. Cette vérification a téléchargé les trois entrées indépendamment de la copie de travail.

## Trois puces de CV conformes aux résultats

- Étudié sur CPU 2 000 paires CIFAR-10/PGD publiées avec le ResNet-18 exact : accuracy de 95,2 % sur les images propres à 0 % sur les variantes de ce lot publié.
- Comparé confiance maximale, entropie et distances de deux couches internes : AUROC propre/PGD de 0,970 pour `avgpool`, contre 0,015 pour `1 − confiance max`, sur ce benchmark.
- Calibré des seuils sur 500 images propres et mesuré fausses alertes, détection et latence batch 1 : `avgpool` signale 1 613/2 000 variantes pour 89/2 000 fausses alertes, avec 19,925 ms de latence médiane locale.

## Références

[CIFAR-10, Krizhevsky (2009)](https://www.cs.toronto.edu/~kriz/cifar.html) ; [miroir test uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10) ; [variantes PGD et statistiques, amanyagami](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main/adversarial/cifar10/resnet18) ; [poids, configuration et accuracy du ResNet-18, Dadalto](https://huggingface.co/edadaltocg/resnet18_cifar10) ; [PGD, Madry et al. (2018)](https://arxiv.org/abs/1706.06083) ; [confiance max, Hendrycks et Gimpel (2017)](https://arxiv.org/abs/1610.02136) ; [distances aux classes, Lee et al. (2018)](https://arxiv.org/abs/1807.03888). La distance euclidienne implémentée ici est une simplification, et non le score de Mahalanobis de Lee et al.
