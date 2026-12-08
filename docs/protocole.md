# Protocole figé avant l'évaluation complète

## Faisabilité et sources

Le benchmark est le fichier `adversarial/cifar10/resnet18/pgd.pt` de [amanyagami/cifar32-weights-adv](https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/tree/main). Il contient 2 000 tenseurs adversariaux de forme 3 × 32 × 32, leurs vrais labels et un indicateur de succès. Le fichier de statistiques annonce 95,2 % d'accuracy propre, 0 % sur les variantes et 100 % de succès. Le dépôt ne fournit ni code de génération, ni indices CIFAR d'origine, ni licence explicite. Le nom PGD et le budget mesuré sont vérifiables ; le nombre d'étapes et la règle de sélection ne le sont pas. Aucune image ni aucun poids de cette source ne seront redistribués.

Les images propres viennent du [test CIFAR-10 publié par uoft-cs](https://huggingface.co/datasets/uoft-cs/cifar10/tree/main/plain_text). Chaque variante est rattachée par recherche du plus proche voisin en valeurs de pixels à une image propre. L'appariement est accepté uniquement si les 2 000 indices sont uniques, les labels coïncident et la différence absolue maximale est ≤ 0,03001. Les identifiants stables sont `cifar10-test-00000` à `cifar10-test-09999`. La source CIFAR-10 indique une licence inconnue : les pixels ne sont pas publiés dans ce dépôt.

Le modèle est [edadaltocg/resnet18_cifar10](https://huggingface.co/edadaltocg/resnet18_cifar10), sous licence MIT, entraîné sur le train CIFAR-10 (50 000 images). Son accuracy test annoncée est 94,98 %. Le SHA-256 de ses poids est identique à celui du fichier `weights/cifar10/resnet18.pth` fourni avec les attaques : il s'agit donc des poids exacts, pas d'un test de transfert. La carte ne documente pas chaque image d'entraînement ; la séparation train/test officielle de CIFAR-10 est la garantie disponible. Le test et les lots propres de LatentGuard proviennent exclusivement du test CIFAR-10, distinct du train officiel.

Le ResNet-18 CIFAR emploie une convolution initiale 3 × 3, pas de maxpool, puis une tête à dix classes. Les pixels propres et adversariaux sont tous dans [0,1] et reçoivent la même normalisation `(x − mean) / std`, avec `mean=(0.4914, 0.4822, 0.4465)` et `std=(0.2023, 0.1994, 0.2010)`. Les classes suivent l'ordre CIFAR-10 : airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. Le modèle reste figé en mode évaluation.

## Séparations et effectifs prévus

La configuration dans [`config.json`](../config.json) fixe la graine 20261208. Le test final contient **toutes les 2 000 paires** publiées, sans filtre dépendant de la prédiction : 2 000 images propres et 2 000 variantes. Parmi les 8 000 indices propres restants, une permutation aléatoire indépendante par classe choisit 100 images par classe pour la référence (1 000), puis 50 par classe pour la calibration (500). Les mêmes identifiants sont exclus des trois rôles. Aucun résultat du test final ne sert à ajuster les centres ou les seuils. Les effectifs réellement obtenus par classe et les identifiants sont conservés dans `results/`. Certaines paires de test ont été vues lors du contrôle de faisabilité et du parcours rapide. Le lot n'était donc pas entièrement inédit pendant le développement, même si les centres et les seuils n'en dépendent pas.

## Scores et couches

La convention est toujours « score élevé = plus suspect ». Les sorties sont `1 − max softmax(z)` et `H(p)=−Σ_c p_c log(max(p_c, 10⁻¹²))`, en logarithme naturel. La distance latente d'une couche vaut `||g(x) − μ_{ŷ}||₂`, où `g` est le global average pooling spatial, `ŷ` la **classe prédite**, et `μ_c` la moyenne des représentations des images de vraie classe `c` de la seule référence propre. Le vrai label d'une image test n'intervient jamais. L'absence d'une classe en référence provoque une erreur explicite plutôt qu'une distance arbitraire.

`layer2` donne une carte 128 × 16 × 16 puis un vecteur de 128 dimensions. `avgpool` donne 512 × 1 × 1 puis 512 dimensions. La première couche conserve une représentation intermédiaire ; la seconde est juste avant la tête de classification. Les quatre scores sont calculés sur exactement les mêmes images.

## Tâches et seuils

1. **Classification appariée** : accuracy propre et adversariale, changement de prédiction, et fraction des images initialement correctes qui deviennent incorrectes. Toutes les fractions portent leurs numérateurs et dénominateurs.
2. **Origine** : positif = variante PGD publiée, négatif = image propre. L'AUROC est indépendante du seuil. Pour chaque score, le seuil est le quantile empirique de calibration propre visant au plus 5 % d'alertes (`score > seuil`). Le taux de fausses alertes et la détection sont ensuite mesurés une seule fois sur le test. Le taux de test peut différer de 5 % par variation d'échantillonnage et décalage entre lots.
3. **Erreur** : positif = prédiction fausse, négatif = prédiction correcte. L'AUROC est calculée séparément sur les images propres et sur les variantes, uniquement si les deux catégories existent. Une métrique indéfinie est marquée « non calculable » avec sa raison.

Les exemples illustratifs sont sélectionnés après mesure parmi les variantes PGD mal classées. Nous retenons l'erreur de confiance maximale signalée par `avgpool`, puis celle de confiance maximale manquée par `avgpool`. Les égalités de confiance en précision float32 sont départagées par identifiant source croissant.

## Latence CPU

Sur 30 images test fixes, batch 1, 2 threads PyTorch, 20 échauffements et 10 répétitions par image et méthode. Les tenseurs déjà décodés et normalisés sont utilisés : chargement et prétraitement exclus. Chaque méthode fait une seule passe du réseau. La référence sans détecteur n'installe aucun crochet d'activation. La mesure comprend le réseau et le calcul du score, éventuellement la capture des activations et la distance au centre. Les échantillons bruts, la médiane, le p95, l'environnement et le surcoût médian sont enregistrés. Cette latence locale ne suffit pas à affirmer une aptitude « temps réel » sans budget applicatif.
