# Décisions

## 2026-10-21 — Racine du projet
- **Choix :** `PROTOCOLE_1/` est la racine du dépôt, sans sous-dossier `memoire_fca/`.
- **Raison :** `CLAUDE.md` y était déjà placé ; on garde la structure prévue, directement à la racine.

## 2026-10-21 — Énumération des concepts
- **Choix :** Close-by-One codé dans le projet (`m2_facteurs/fca.py`) comme méthode principale ; `fcapy` (0.1.4.5) sert uniquement de référence dans les tests.
- **Raison :** code court, lisible et défendable ligne par ligne ; travaille directement sur des masques numpy ; la comparaison avec une bibliothèque reconnue garantit la justesse. `fcapy` tire `skmine`, qui utilise des API numpy dépréciées : risque de casse futur, limité aux tests.

## 2026-10-21 — GreCon : départage des égalités
- **Choix :** à nombre égal de croix nouvelles, on garde le concept de plus grande extension (règle fixée par `CLAUDE.md`). Si l'égalité persiste, on garde le concept dont l'intention, lue comme liste croissante d'indices d'attributs, vient en premier dans l'ordre lexicographique.
- **Raison :** la seconde règle rend GreCon indépendant de l'algorithme d'énumération des concepts (CbO, fcapy…), et reste proche de la règle de GreConD (premier attribut dans l'ordre des colonnes).

## 2026-10-21 — GreConD : trace
- **Choix :** la trace est un champ optionnel `trace` (liste de `PasTrace`) de `ResultatFactorisation`, `None` par défaut (donc pour GreCon).
- **Raison :** un seul champ en plus ne justifie pas un type de résultat propre à GreConD ; GreCon et GreConD gardent le même type de sortie.

## 2026-10-21 — PyBMF comme vérification seulement
- **Choix :** PyBMF installé depuis GitHub, commit `03c9b4364d480fa4445c10b6d65e93dcaedc74d6`. Absent de `requirements.txt` et des tests ; utilisé seulement par `experiences/comparer_pybmf.py`.
- **Raison :** sa version de GreConD s'écarte de l'article (voir JOURNAL, étape 3) ; il ne peut pas servir de référence numérique exacte.

## 2026-10-21 — Pima : noms des colonnes et codage de la classe
- **Choix :** colonnes nommées dans la copie figée `donnees/pima.csv` : preg → grossesses, plas → glucose, pres → pression, skin → pli_cutane, insu → insuline, mass → imc, pedi → pedigree, age → age. Classe codée 1 = diabète (`tested_positive` dans OpenML), 0 = négatif.
- **Raison :** noms lisibles pour les attributs binaires de M1 (`glucose<=99`…) ; codage 0/1 standard pour les modèles, le décodage vers des libellés lisibles se fera à l'affichage.

## 2026-10-21 — Pima : copie figée et découpages
- **Choix :** téléchargement unique, sauvegarde dans `donnees/pima.csv` versionné ; toute la chaîne lit ce fichier. Découpage stratifié en deux temps (60/40, puis 40 → 20/20), `random_state=42`, indices de lignes sauvegardés dans `donnees/decoupages/` ; la fonction de création refuse d'écraser des fichiers existants.
- **Raison :** reproductibilité indépendante d'OpenML et du réseau ; découpages jamais régénérés (`CLAUDE.md`).

## 2026-10-21 — Pima : source des données
- **Choix :** CSV de l'UCI via le miroir GitHub de J. Brownlee, https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv, téléchargé le 2026-10-21 (SHA-256 du fichier source : 6bfe5d0f379d17a0e0819b996407e3c09bf80febd4287f2ed212190dfff154af).
- **Raison :** OpenML (id 37) inaccessible depuis notre réseau (délai dépassé sur www.openml.org et api.openml.org). Même jeu UCI, même ordre de colonnes ; conformité vérifiée par les tests (768 objets, 500/268, zéros connus par variable).

## 2026-10-21 — M1 : zéros manquants (option b)
- **Choix :** pour glucose, pression, pli_cutane, insuline et imc, un zéro signifie « valeur inconnue » : les seuils sont calculés sur les valeurs non nulles de l'apprentissage, et un objet de valeur 0 ne reçoit aucun des trois attributs de la variable. grossesses n'est pas concernée (0 est une vraie valeur).
- **Raison :** ni correction ni imputation ; seuils au sens médical (insuline : 0 et 94 avec les zéros, 90 et 165 sans) ; en FCA l'absence d'attribut exprime naturellement l'absence d'information ; pas d'attribut « manquant » qui créerait des facteurs reflétant la collecte des données plutôt que la médecine.
- **Option pour plus tard :** une version de Pima sans les objets à valeur manquante sera créée pour mesurer l'impact de ce choix.

## 2026-10-22 — M3 : définitions des classifieurs factoriels
- **Accuracy d'une règle :** accuracy(f, c) = (tp + tn) / |S|, la règle étant vue comme un classifieur binaire « c si couvert, pas c sinon » (Makhalova & Trnecka 2019, §3.1). Test : sur les 10 personnes, F3 {Normal} → N, accuracy 0,70, précision 0,75.
- **Classe d'un facteur :** toujours la classe majoritaire de son extension sur l'apprentissage ; égalité → facteur écarté. La validation ne sert qu'à recalculer le poids.
- **Poids sur la validation :** une règle qui ne couvre aucun objet de validation est écartée (pour la précision comme pour l'accuracy) et comptée à part.
- **Nombre de facteurs :** par défaut tous les facteurs jusqu'à 100 % de couverture, paramètre k pour en utiliser moins ; le nombre de facteurs est noté pour chaque algorithme.
- **x couvert seulement par des facteurs écartés :** compté comme non couvert (aucune règle ne vote).
- **Égalité de scores :** au moins deux classes au score maximal (égalité exacte) → classe majoritaire de l'apprentissage, x marqué.
- **Tableau par facteur :** intention, taille de l'extension, classe, objets couverts en validation, précision et accuracy sur l'apprentissage et la validation, drapeau « écarté » et raison (égalité de classe, ou aucun objet couvert en validation).
- **Raison :** décisions de l'étudiant, d'après Makhalova & Trnecka (2019).

## 2026-10-22 — Modèles classiques de comparaison
- **Choix :** hyperparamètres par défaut de sklearn (aucun réglage), `random_state=42` ; MLP à une couche cachée de 16 neurones, `max_iter=3000`. Données brutes : `Pipeline(StandardScaler, modèle)`, zéros manquants laissés tels quels. Données binarisées : contextes de M1, sans standardisation.
- **Raison :** comparaison simple et reproductible, sans avantage de réglage par rapport aux classifieurs factoriels (non réglés eux non plus). Le réglage des hyperparamètres et l'imputation des zéros pourront être testés plus tard. Asymétrie assumée : les zéros sont des valeurs pour les modèles bruts, et une absence d'information (option b) pour les données binarisées.

## 2026-10-22 — MLP : plafond d'itérations
- **Choix :** `max_iter=3000` au lieu de 2000.
- **Raison :** sur les données binarisées, le MLP n'avait pas convergé en 2000 itérations (ConvergenceWarning) ; il converge en 2344. Seul le plafond change, les autres hyperparamètres restent par défaut. Accuracy de 0,95 sur l'apprentissage binarisé : surapprentissage probable, à surveiller.

## 2026-10-22 — Tableau de résultats sur le test (étape 9)
- **Choix :** 16 classifieurs factoriels = {GreCon, GreConD} × {all-votes, best-vote} × {poids sur apprentissage, sur validation} × {précision, accuracy} ; 10 modèles classiques (5 × {brutes, binarisées}), entraînés sur l'apprentissage seul. Taux d'accord des classifieurs factoriels avec la forêt aléatoire et le MLP, en version brute et binarisée (4 colonnes). Deux colonnes de diagnostic ajoutées : `accuracy_decides` (accuracy sur les x couverts et sans égalité) et `predits_classe_1`.
- **Raison :** la variante accuracy change fortement les poids (étape 7) ; l'accord avec les modèles bruts prépare M5, celui avec les modèles binarisés compare à information égale ; les colonnes de diagnostic séparent l'effet de la classe par défaut et révèlent le déséquilibre de prédiction, utiles pour la phase 2.

## 2026-10-22 — Zéros dans les modèles classiques « bruts » : limite de la comparaison
- **Constat :** dans les modèles classiques sur données brutes, les zéros de glucose, pression, pli_cutane, insuline et imc ont été traités comme des valeurs ordinaires (aucune imputation, standardisés comme les autres valeurs ; décision du 2026-10-22, « Modèles classiques de comparaison »).
- **Limite :** M3 et les modèles sur données binarisées voient ces zéros comme une absence d'information (option b), alors que les modèles bruts voient insuline = 0 comme une valeur réelle et peuvent l'exploiter comme indicateur de donnée manquante. La comparaison M3 / modèles bruts ne se fait donc pas à traitement des données manquantes égal. La comparaison M3 / modèles binarisés, elle, l'est.

## 2026-10-22 — Phase 2 : hypothèses et critères fixés AVANT toute expérience
Ces hypothèses et critères ne seront plus modifiés. Une hypothèse rejetée est un résultat, rapporté tel quel.

- **H1 — L'échelle interordinale produit des facteurs à intentions plus longues.** Critère : avec GreConD à 100 % de couverture sur l'apprentissage de la phase 1 (460 patientes), échelle interordinale, la part de facteurs à un seul attribut est inférieure à 50 % (92 % en phase 1, échelle nominale).
- **H2 — Des facteurs plus longs améliorent M3 sur Pima.** Configuration principale fixée à l'avance, sans sélection sur les plis : best-vote + poids précision (schéma recommandé par Makhalova & Trnecka). Critère : en validation croisée à 10 plis, l'échelle interordinale a un F1 macro strictement supérieur à l'échelle nominale dans au moins 8 plis sur 10 ; une égalité exacte ne compte pas comme une victoire. Les 5 autres combinaisons vote × poids sont rapportées pli par pli, à titre descriptif.
- **H3 — Le lift corrige le biais vers la classe 0.** Critère, à vérifier pour chacune des 4 combinaisons échelle × vote : (i) la moyenne sur les plis de |prédits en classe 1 − réels en classe 1| est strictement plus petite avec le lift qu'avec la précision, ET (ii) l'accuracy moyenne avec le lift est ≥ l'accuracy moyenne de la règle « toujours la classe majoritaire de la partie d'apprentissage du pli », mesurée sur les mêmes plis. H3 est confirmée si les 4 combinaisons satisfont (i) et (ii). Le seuil de 0,656 (test de la phase 1) est abandonné.
- **H4 — Notre M3 reproduit l'article sur mushroom.** Critère : accuracy ≥ 0,90 avec best-vote pondéré par la précision (moyenne sur les 10 plis). L'article rapporte 0,99 ; c'est un ordre de grandeur, son découpage et sa binarisation diffèrent.

## 2026-10-22 — Phase 2 : protocole
- **Choix :** validation croisée stratifiée à 10 plis (`StratifiedKFold`, `shuffle=True`, `random_state=42`) sur les 614 patientes apprentissage + validation de la phase 1, plis tirés une fois et sauvegardés dans `donnees/decoupages/cv10_pima.csv`. Dans chaque pli, seuils, facteurs, classes et poids, modèles sont réappris sur la partie d'apprentissage du pli ; option (b) conservée pour les valeurs manquantes ; règle majoritaire calculée sur la partie d'apprentissage du pli ; nombre de facteurs noté dans chaque pli. Variante « poids sur la validation » abandonnée. Écart-type : pandas, ddof = 1.
- **Mushroom :** miroir UCI accepté si OpenML reste inaccessible. Vérifications : 8124 lignes, 22 variables + la classe, 4208 comestibles / 3916 vénéneux, 2480 « ? » toutes dans stalk-root ; tout écart est signalé, rien n'est corrigé.
- **Raison :** décisions de l'étudiant (instructions de phase 2 et précisions du 2026-10-22).

## 2026-10-24 — M1 : échelle interordinale
- **Choix :** paramètre `echelle` (`"nominale"` par défaut, ou `"interordinale"`) dans `binariser`, `contextes_pima` et `contextes_pli`. Mêmes seuils (terciles appris sur l'apprentissage, ou sur la partie d'apprentissage du pli). Quatre attributs par variable, dans l'ordre `v<=t1`, `v<=t2`, `v>t1`, `v>t2` ; valeur manquante (option b) : aucun des quatre.
- **Source d'arbitraire connue :** cet ordre des colonnes fixe le choix de GreConD en cas d'égalité (premier attribut dans l'ordre des colonnes). À l'étape 12, le nombre de choix de GreConD faits sur une égalité sera compté grâce à la trace.
- **Raison :** instructions de la phase 2 ; ordre conservé tel quel, sans optimisation.

## 2026-10-24 — Étape 13 : poids lift et « facteurs qui votent effectivement »
- **Lift :** lift(f, c) = précision(f, c) / P(c), P(c) = proportion de c dans la partie d'apprentissage (du pli). Remplace la précision dans all-votes et best-vote, sans autre changement.
- **Facteurs qui votent effectivement :** all-votes : toutes les règles qui couvrent x ; best-vote : la seule règle décisive (celle qui donne le score maximal de la classe prédite). Moyenne sur les couples (x, règle). Si plusieurs règles de la classe prédite ont le même poids maximal, la règle décisive est la première dans l'ordre des facteurs. Un x non couvert ou à égalité de scores n'a aucune règle décisive et n'entre pas dans la moyenne.
- **Indicateurs :** longueur moyenne d'intention (en attributs) et nombre moyen de variables distinctes de ces règles (décision de l'étape 12), avec les mêmes définitions.
- **Références :** Naive Bayes de Bernoulli, régression logistique et forêt aléatoire sur chaque binarisation ; régression logistique et forêt aléatoire sur les données brutes standardisées ; hyperparamètres par défaut, `random_state=42`.
- **Raison :** décisions de l'étudiant (plan de l'étape 13).

## 2026-10-28 — Étape 14 : mushroom
- **Source :** OpenML (`fetch_openml(name="mushroom", version=1)`), à défaut le fichier UCI `agaricus-lepiota.data` ; téléchargement unique, copie figée `donnees/mushroom.csv` (« ? » conservé tel quel). Vérifications : 8124 lignes, 22 variables + la classe, 4208 comestibles / 3916 vénéneux, 2480 « ? » toutes dans stalk-root ; tout écart est signalé, rien n'est corrigé.
- **Classe :** 1 = vénéneux, 0 = comestible.
- **Découpages :** 60/20/20 stratifié figé (`random_state=42`), test scellé ; 10 plis stratifiés (`random_state=42`) sur apprentissage + validation.
- **Binarisation nominale :** un attribut par valeur de chaque variable, valeurs apprises sur la partie d'apprentissage du pli. « ? » ne reçoit aucun attribut (comme l'option b) ; une valeur absente de la partie d'apprentissage ne reçoit aucun attribut.
- **Attributs constants (option a) :** un attribut présent chez tous les objets de la partie d'apprentissage du pli est retiré (appris sur l'apprentissage, donc sans fuite). Raison : il n'apporte aucune information et la fermeture l'ajouterait à chaque intention (cas de veil-type, à valeur unique), ce qui fausserait la part de facteurs à un seul attribut.
- **Mesures :** GreConD seulement ; temps de GreConD mesuré par pli ; arrêt si un pli dépasse 30 minutes. H4 : accuracy moyenne sur les 10 plis, best-vote + précision, ≥ 0,90.

## 2026-10-28 — Choix du jeu de la phase 3 (fixé avant l'étape 14)
- **Règle :** mushroom avec B = 10 sacs si le meilleur M3 reste nettement sous 0,99 et si GreConD prend moins d'environ 30 s par pli ; sinon congressional voting (OpenML « vote » : votes y/n/?, « ? » sans attribut, codage nominal ; vérifier 435 lignes, 16 variables et la répartition des classes).
- Sur un jeu catégoriel, une seule échelle : les mentions « pour chaque échelle » et la comparaison nominale / interordinale sont ignorées. H5, H6 et D1 restent identiques. Le « meilleur M3 » de référence est la meilleure configuration de M3 sur ce jeu, choisie AVANT de lancer la phase 3 et écrite dans ce fichier.
- **Raison :** décisions de l'étudiant.

## 2026-10-28 — Phase 3 : jeu de données
- **Choix :** congressional voting (OpenML « vote », version 1), conformément à la règle fixée avant l'étape 14 (meilleur M3 sur mushroom : 0,998, pas nettement sous 0,99). Le fichier `docs/instructions_phase3_ensembles.md` prévoyait Pima et les deux échelles : il a été écrit avant cette règle, **la règle l'emporte**.
- **Données :** copie figée `donnees/vote.csv` (libellés d'origine, « ? » conservé). Vérifié : 435 lignes, 16 variables, 267 démocrates / 168 républicains, valeurs y / n / ?, 392 « ? » sur 203 lignes. Découpage 60/20/20 stratifié figé (261 / 87 / 87, `random_state=42`), test scellé ; 10 plis stratifiés sur apprentissage + validation (348 représentants, 34 ou 35 évalués par pli).
- **Classe :** 1 = républicain, 0 = démocrate (classe minoritaire codée 1, comme pour Pima et mushroom ; sans effet sur le F1 macro des critères).
- **Binarisation :** nominale (catégorielle) avec `apprendre_modalites` / `binariser_categoriel`, apprise sur la partie d'apprentissage du pli, attributs constants retirés. **« ? » = abstention réelle, sans attribut (option b)** : choix gardé par cohérence avec Pima et mushroom, et noté comme **limite** (une abstention peut porter une information politique).
- Une seule échelle : les mentions « pour chaque échelle » et la comparaison nominale / interordinale du fichier de phase 3 sont ignorées.

## 2026-10-28 — Phase 3 : M3 de référence et hypothèses H5 à H7, fixés AVANT toute expérience
- **M3 de référence, fixé à l'avance sans grille préalable :** best-vote + précision (schéma recommandé par Makhalova & Trnecka, et le meilleur sur mushroom). GreConD à 100 % de couverture, classes et poids sur la partie d'apprentissage du pli.
- **H5 — Le bagging améliore M3.** Critère : le F1 macro de M3 (best-vote + précision) avec bagging dépasse strictement celui de la même configuration sans bagging dans au moins 8 plis sur 10.
- **H6 — Le stacking améliore M3.** Critère : le F1 macro du stacking dépasse strictement celui de M3 seul (best-vote + précision) dans au moins 8 plis sur 10.
- **H7 — Non-infériorité.** Critère, pour le stacking et pour le bagging, séparément : F1 macro moyen sur les 10 plis ≥ (F1 macro moyen de la meilleure des références classiques — régression logistique, forêt aléatoire, Naive Bayes de Bernoulli, sur les mêmes attributs binaires) − 0,02. La forêt aléatoire est ajoutée au tableau de l'étape 18.
- Une égalité exacte sur un pli ne compte pas comme une victoire. **D1** (descriptive, sans critère) : pli par pli, stacking contre régression logistique sur les attributs.
- **Stacking, absence de fuite :** en stacking classique, il faut des prédictions hors pli des classifieurs de base, puisqu'ils ont vu la classe. Ici, la matrice A (objets × facteurs) est calculée **sans la classe** (GreConD sur les attributs seuls) : seule la régression logistique utilise y_app.
- **Raison :** décisions de l'étudiant du 2026-10-28.

## 2026-10-28 — Étape 17 : bagging, choix non fixés par les instructions
- **Binarisation dans les sacs :** la binarisation du pli (modalités apprises sur sa partie d'apprentissage) est réutilisée telle quelle dans chaque sac, sans réapprentissage ; les M3 des sacs travaillent ainsi sur les mêmes attributs que le M3 seul.
- **x non couvert dans un sac :** il reçoit la classe majoritaire de la partie d'apprentissage du pli, comme pour le M3 seul, et il est compté dans les non-couverts de ce sac.
- **Tirage :** sac b = `np.random.default_rng(42 + b).integers(0, n_app, n_app)`, avec remise ; configuration best-vote + précision (M3 de référence) ; agrégation par vote majoritaire, égalité → classe majoritaire du pli (impossible avec B = 25 impair).
- **Étape 18 :** pour H5 et H6, à titre descriptif, victoires, défaites, égalités et p-valeur bilatérale du test du signe (égalités exclues).
- **Raison :** décisions de l'étudiant (plan de l'étape 17).

## 2026-11-16 — Campagne 1, étape 2 : jeux de données
- **Jeux exclus (règle fixée avant tout résultat : moins de 100 objets) :** contact-lenses (24 objets), weather numeric et weather symbolic (14), labor (57), lupus (87) ; iris-2D, doublon d'iris.
- **Copies existantes :** le catalogue pointe vers les copies figées de Pima (`donnees/pima.csv`, miroir GitHub UCI de J. Brownlee), mushroom (`donnees/mushroom.csv`) et vote (`donnees/vote.csv`), sans nouveau téléchargement. Les 16 autres jeux sont figés dans `donnees/brutes/`.
- **Zéros de Pima :** toujours traités comme manquants (`COLONNES_ZERO_MANQUANT`) : exception déclarée, propre à ce jeu.
- **Horse colic :** version retenue = celle dont la classe correspond à la Table 1 de Makhalova & Trnecka (2 classes, 0,63 / 0,37 : `surgical_lesion`). Les versions 1 (OpenML 25) et 2 (OpenML 27) ont toutes deux cette classe (232 / 136) ; la version 2 est retenue, parce que la version 1 contient `site_of_lesion`, `type_of_lesion` et `subtype_of_lesion`, qui décrivent la lésion elle-même (fuite vers la classe). Choix de Claude, à confirmer par l'étudiant.
- **Répartition des classes :** notée dans le catalogue pour chaque jeu, et comparée à la Table 1 de Makhalova & Trnecka pour anneal, breast, hepatitis, horse colic, iris, mushroom, nursery, page blocks, pima et wine. Les écarts sont signalés, rien n'est corrigé (nursery : 3 classes dans l'article, 5 dans le jeu complet).
- **Colonnes retirées au chargement, jamais dans la copie figée.** Règle : « identifiant ou marqueur de découpage ». Retirées : le nom de l'animal (zoo), Train_or_Test et Speaker_Number (vowel). Sex (vowel) est gardé. Toute autre colonne qui relèverait de cette règle est signalée.
- **Classes rares :** toutes les classes sont gardées. Le F1 macro est calculé sur les classes présentes dans le pli évalué ou dans les prédictions (comportement par défaut de sklearn). Le catalogue liste, pour chaque jeu, les classes de moins de 10 objets.
- **Raison :** décisions de l'étudiant du 2026-11-16 (plan de l'étape 2).

## 2026-11-16 — Campagne 1, étape 2 : décisions complémentaires (fixées avant tout résultat)
- **Horse colic :** version 2 (OpenML 27) confirmée. Vérifié : cible `surgical_lesion`, 232 « yes » / 136 « no » (0,630 / 0,370), conforme à la Table 1 (0,63 / 0,37).
- **Règle des colonnes retirées, élargie :** identifiant, marqueur de découpage, ou variable observée après la cible (fuite de cible). Retirées au chargement, jamais dans la copie figée : `animal` (zoo, identifiant), `Speaker_Number` (vowel, identifiant ; `Train_or_Test`, marqueur de découpage, est absente de la version 2 d'OpenML), `outcome` (colic, observée après la cible). Rien d'autre n'est retiré sans accord de l'étudiant.
- **Numériques à peu de valeurs :** une variable numérique qui a au plus 5 valeurs distinctes sur la partie d'apprentissage du pli est traitée comme catégorielle (un attribut par valeur). Le catalogue liste, à titre indicatif, celles qui ont au plus 5 valeurs sur le jeu entier.
- **Licence :** la valeur d'OpenML est gardée (« Public »). Les instructions disaient CC BY 4.0 à tort.
- **Table 1 de Makhalova & Trnecka :** recopiée par l'étudiant dans `donnees/table1_makhalova_trnecka.csv` (référence en en-tête ; le PDF n'est pas commité). Comparaison dans le catalogue : objets, nombre de classes, répartition triée. Tolérance d'arrondi : 0,005, puisque la Table 1 arrondit à 2 décimales (choix de Claude). Les écarts sont signalés, rien n'est corrigé.
- **Tests du catalogue :** marqués `lent` (`pytest.ini`), exclus de la suite courante ; à lancer avec `python -m pytest -q -m lent`.
- **Raison :** décisions de l'étudiant du 2026-11-16.

## 2026-11-16 — Campagne 1, étape 2 : décisions après le catalogue
- **colic, `surgery` gardée :** la cible `surgical_lesion` est établie rétrospectivement (après opération ou autopsie) ; la décision d'opérer la précède, la règle « observée après la cible » ne s'applique pas. **Limite :** la variable reflète le jugement du vétérinaire sur la même question.
- **page-blocks :** écart max de 0,01 avec la Table 1 sur les répartitions triées, même nombre d'objets. Écart mineur (arrondi ou coquille probable), aucune action.
- **led7 :** non comparé, faute d'une répartition lisible dans l'article.
- **« Au plus 5 valeurs → catégorielle » appliquée sans exception.** **Limite :** l'ordre des valeurs est perdu (balance-scale entièrement catégoriel, slope, number_of_major_vessels…). La classe de balance-scale dépend d'un produit poids × distance, que ni les terciles ni les catégories ne représentent bien : résultat à ne pas sur-interpréter.
- **Raison :** décisions de l'étudiant du 2026-11-16.

## 2026-11-16 — Campagne 1, étape 3 : plusieurs classes et binarisation (fixées avant tout résultat)
- **Égalité de vote (M3 et bagging) :** parmi les classes à égalité, la plus fréquente sur la partie d'apprentissage. `predire` et `agreger` prennent `classe_par_defaut` si elle est parmi les gagnantes, sinon la première des gagnantes dans l'ordre de `classes` ; la campagne passe `classes` triées par effectif décroissant sur l'apprentissage, puis par libellé (`classes_par_frequence`), et `classe_par_defaut` = la première, ce qui donne exactement la règle. Un x non couvert reçoit la classe majoritaire. À 2 classes, la règle coïncide avec la précédente (égalité → classe majoritaire) : les résultats des phases 1 à 3 ne changent pas. L'égalité reste comptée et rapportée à part.
- **Binarisation de la campagne :** catégorielle → un attribut par valeur ; numérique à au plus 5 valeurs distinctes sur l'apprentissage → catégorielle ; autre numérique → échelle interordinale sur les terciles de l'apprentissage ; manquant → aucun attribut. Tout est appris sur la partie d'apprentissage du pli.
- **Attributs constants** sur la partie d'apprentissage (toujours vrais ou toujours faux) : retirés.
- **Attributs identiques** sur la partie d'apprentissage : fusionnés, on garde le premier dans l'ordre des colonnes. Couvre t1 = t2 (`v<=t1` ≡ `v<=t2`, `v>t1` ≡ `v>t2`) et tout autre doublon. Le nombre d'attributs retirés comme constants et celui des fusions sont rapportés par jeu et par pli. **Raisons :** Naive Bayes compterait deux fois la même information, et la longueur des intentions serait gonflée.
- **Raison :** décisions de l'étudiant du 2026-11-16 (plan de l'étape 3).

## 2026-11-16 — Campagne 1 : hypothèses H8 à H10 et règles d'analyse, fixées AVANT toute exécution
- **Ce qui est connu au moment de fixer les hypothèses :** les résultats des phases 1 à 3 sur pima, mushroom et vote, obtenus avec un autre protocole (60/20/20, 10 plis sur 80 % des données) ; sur iris, la vérification du pli 0 de l'étape 3 (14 iris bien classés sur 15 pour toutes les méthodes factorielles). Aucun autre résultat de la campagne n'a été vu.
- **Unité d'analyse :** un jeu = pour chaque méthode, la moyenne de son F1 macro sur ses 10 plis (F1 macro sur la réunion des classes réelles et prédites du pli). Tous les tests portent sur ces valeurs par jeu ; aucun test sur les plis. Les moyennes ne sont pas arrondies avant les tests.
- **Jeux retenus :** un jeu est « terminé » si les 8 méthodes ont un résultat sur ses 10 plis. Les jeux abandonnés sont exclus de tous les tests (même ensemble de jeux pour H8, H9, H10 et Friedman) et listés avec leur raison.
- **Nombre minimal :** au moins 15 jeux terminés sur 19. En dessous, la campagne est déclarée **non concluante** : H8 à H10 ne reçoivent pas de verdict, seuls les résultats descriptifs sont rapportés.
- **H8 — Le stacking améliore M3-BV.** d = F1(STACK) − F1(M3-BV) par jeu. Test de Wilcoxon signé, bilatéral : `scipy.stats.wilcoxon(d)` avec les réglages par défaut. Différences nulles retirées (`zero_method="wilcox"`). Méthode du p `"auto"` : exacte si le nombre de différences non nulles est au plus 50 et sans ex-aequo ni zéro ; en présence d'ex-aequo ou de zéros, permutations exhaustives si len(d) ≤ 13, approximation normale ajustée sinon. Le p brut est corrigé par Holm avec celui de H9. **Confirmée** si p corrigé < 0,05 **et** médiane des d (tous les jeux retenus, nulles comprises) > 0. **Rejetée** sinon ; si p corrigé < 0,05 avec une médiane < 0, c'est rapporté comme une différence significative dans le sens contraire.
- **H9 — Le bagging améliore M3-BV.** Même test sur d = F1(BAG) − F1(M3-BV), même règle de verdict. Prédiction faite à l'avance : non significatif (H9 rejetée).
- **Correction de Holm (H8 et H9, α = 0,05) :** p(1) ≤ p(2) les deux p bruts triés ; p corrigé de p(1) = min(1, 2·p(1)) ; p corrigé de p(2) = min(1, max(2·p(1), p(2))).
- **H10 — Le stacking n'est pas inférieur à la forêt aléatoire.** d = F1(STACK) − F1(RF) par jeu ; statistique : moyenne des d. Intervalle de confiance bootstrap percentile à 95 % : 10 000 tirages avec remise des jeux (rééchantillonnage des paires), `np.random.default_rng(42)`, bornes = percentiles 2,5 et 97,5 (`np.percentile`, interpolation linéaire par défaut). **Confirmée** si la borne basse > −0,02 ; **rejetée** sinon. H10 n'entre pas dans la correction de Holm (critère de non-infériorité par intervalle, pas test de nullité).
- **Rapporté pour chaque hypothèse :** nombre de jeux retenus, nombre de jeux effectifs (d non nulles), W, p brut et p corrigé, médiane et moyenne des d, victoires / défaites / égalités par jeu ; pour H10, l'intervalle bootstrap.
- **Descriptif, sans verdict :** test de Friedman (`scipy.stats.friedmanchisquare`) sur les 8 méthodes ; rangs moyens (1 = meilleur F1, rangs moyens en cas d'ex-aequo) ; Nemenyi : CD = q·√(k(k+1)/(6N)), k = 8, q(0,05) = 3,031 (Demšar 2006, table 5), N = nombre de jeux retenus ; diagramme de la différence critique ; taux de non-couverts et d'égalités de M3-AV et M3-BV par jeu, rapportés à part ; pour iris, mushroom, pima et wine, accuracies de M3-AV et M3-BV à côté de la Table 3 de Makhalova & Trnecka (binarisations différentes : ordre de grandeur).
- **Script d'analyse :** le script d'analyse (`experiences/analyse_campagne1.py`) est écrit et testé sur les sorties de l'essai local (iris, wine, zoo), puis commité AVANT le lancement de la campagne sur Kaggle. Après la campagne, il est exécuté sans modification. Toute modification ultérieure sera datée, justifiée dans ce fichier, et les deux versions des résultats seront rapportées.
- **Raison :** décisions de l'étudiant du 2026-11-16.

## 2026-11-16 — Campagne 1, étape 5 : script de campagne
- **Plis figés :** `StratifiedKFold(10, shuffle=True, random_state=42)` sur chaque jeu entier, appliqué une seule fois ; `donnees/decoupages/campagne1/<jeu>.csv` (colonnes `indice`, `pli`, `classe`), commités. `charger_plis` vérifie le nombre de lignes et que la classe stockée correspond à y[indice], sinon erreur explicite.
- **Ordre dans un pli :** binarisation, GreConD principal, puis MAJ, M3-AV, M3-BV, STACK, LR, RF, NB, et BAG en dernier.
- **Limite de temps (1 200 s), vérifiée après chaque facteur de GreConD (`delai_max_s`) :** si le GreConD principal dépasse, le jeu entier est abandonné (`<jeu>/abandon.csv`), les plis déjà calculés sont gardés, le jeu sort des tests. Si le GreConD d'un sac dépasse, le pli est écrit avec les 7 autres méthodes et BAG marqué `abandonne` (colonne `statut` par ligne : `ok` / `abandonne`) ; `<jeu>/abandon_bag.csv` (pli, sac, durée) ; les plis suivants du jeu ne calculent plus BAG.
- **Statuts d'un jeu dans `campagne1_par_jeu.csv` :** `termine` (10 plis, 8 méthodes), `termine_sans_bag` (10 plis, BAG abandonné), `abandonne`, `incomplet`. Seuls les jeux `termine` entrent dans les tests (règle pré-inscrite) ; `termine_sans_bag` reste dans les tableaux descriptifs. La moyenne d'une méthode sur un jeu n'est donnée que si ses 10 plis sont `ok` (sinon vide, avec le nombre de plis).
- **La limite de temps dépend de la machine :** l'ensemble des jeux terminés peut donc en dépendre. La machine (processeur, plateforme), les versions de Python, numpy, pandas et scikit-learn, et le commit sont enregistrés dans chaque pli.
- **Avertissements de convergence** de LR et STACK : comptés par pli et par méthode, jamais masqués.
- **Fichiers de sortie** sans date dans le nom : `resultats/campagne1/<jeu>/pli_<k>.csv`, `campagne1_par_pli.csv`, `campagne1_par_jeu.csv` (la campagne peut s'étaler sur plusieurs sessions). Écriture atomique (fichier temporaire puis renommage) : une coupure ne laisse jamais un pli pris à tort pour terminé.
- **Raison :** décisions de l'étudiant du 2026-11-16 (plan de l'étape 5).

## 2026-11-17 — Campagne 1, étape 6 : drapeau `modifications_non_commitees`
- **Calcul :** `git status --porcelain --untracked-files=no` (fonction `modifications_non_commitees`) : le drapeau ne regarde que les fichiers suivis par Git. Avant, les fichiers non suivis comptaient aussi.
- **Raison :** sur Kaggle, une reprise trouve dans le clone les résultats des sessions précédentes, non suivis ; avec l'ancienne commande, tous les plis repris auraient porté le drapeau alors que le code n'avait pas changé. Observé localement à l'étape 6 : le premier chronométrage, lancé juste après l'essai, portait le drapeau à cause de `resultats/essai_local/` (refait sur un dépôt propre, commit f8b590e).
- **Limite :** un nouveau fichier de code non suivi n'est pas détecté. Risque faible : Kaggle part d'un clone propre du dépôt.
- **Les plis de l'essai local** (commit 0191db7) ont été calculés avec l'ancienne commande, sur un dépôt propre : leur drapeau (False) reste valable.
- **Raison du choix :** décision de l'étudiant du 2026-11-17.

## 2026-11-18 — Campagne 1, étape 6 bis : précisions de mise en œuvre de l'analyse (critères inchangés)
- **Tirage du bootstrap (H10) :** `rng = np.random.default_rng(42)`, puis `rng.integers(0, N, size=(10_000, N))` en un seul appel (une ligne par tirage, N = nombre de jeux retenus) ; moyennes par ligne ; bornes `np.percentile(moyennes, [2.5, 97.5])`. Ce détail fixe les nombres exacts de l'intervalle.
- **Mode `auto` de Wilcoxon dans scipy 1.18.1 (vérifié dans le code source) :** approximation normale si len(d) > 50 ; sinon calcul exact s'il n'y a ni ex-aequo ni d nulle ; sinon permutations exhaustives si len(d) ≤ 13, approximation normale au-delà. Avec 15 à 19 jeux, un seul ex-aequo ou une seule d nulle fait donc passer à l'approximation normale. Version de scipy fixée dans `requirements.txt` et écrite dans le rapport.
- **Toutes les d nulles :** scipy renvoie p = NaN ; rapporté « p non défini, hypothèse rejetée (aucune différence) » ; ce p reste non défini dans la correction de Holm.
- **Égalité d'un jeu (victoires / défaites / égalités) :** d exactement nulle, comme pour le retrait des zéros par scipy.
- **Cohérence des fichiers :** les F1 par jeu sont recalculées depuis `campagne1_par_pli.csv` ; un écart de plus de 1e-12 avec `campagne1_par_jeu.csv` arrête l'analyse.
- **Anomalies de traçabilité** (pli `modifications_non_commitees = True`, plusieurs commits, plusieurs versions de Python, numpy, pandas ou scikit-learn) : signalées en tête du rapport, non bloquantes, aucun pli exclu. Processeurs et plateformes : listés.
- **Table 3 :** iris, mushroom, pima, wine ; seules les cases de même configuration que la campagne (poids par précision, accuracy, all-votes → M3-AV, best-vote → M3-BV) sont comparées ; comparaison indicative (protocole et binarisation différents). Fichier absent : le rapport le dit et continue.
- **Raison :** décisions de l'étudiant du 2026-11-18 (plan de l'étape 6 bis).

## 2026-11-18 — Campagne 1, étape 7 : lancement sur Kaggle (avant le lancement)
- **Ordre des jeux dans `experiences/campagne1.yaml` :** les 14 petits jeux par n × p croissant (iris, zoo, glass, wine, balance-scale, breast-cancer, hepatitis, heart-statlog, pima, breast-w, vote, colic, credit-approval, vowel), puis les cinq grands par temps de GreConD chronométré à l'étape 6 (led7, nursery, anneal, page-blocks, mushroom). Mêmes 19 jeux, mushroom en dernier (testé). L'ordre ne change aucun résultat : graines locales à chaque appel (`random_state=42` pour LR et RF, 42 + numéro du sac pour le bagging), plis figés, jeux calculés indépendamment. Raison : une session interrompue laisse la plupart des jeux terminés ; la reprise ne recalcule que la fin.
- **Test de configuration de l'étape 5 modifié en conséquence :** `tests/test_campagne1.py` exigeait l'ordre du catalogue (`config.jeux == [jeu.nom for jeu in JEUX]`) ; il vérifie désormais les mêmes jeux (`sorted(config.jeux) == sorted(jeu.nom for jeu in JEUX)`), l'ordre étant vérifié par `tests/test_session_kaggle.py`. Modification décidée par l'étudiant le 2026-11-18, suite au changement d'ordre, et non pour faire passer un test.
- **Dépendances séparées :** `requirements.txt` ne contient que le calcul (numpy, pandas, scikit-learn, scipy, matplotlib, PyYAML) ; `requirements-dev.txt` commence par `-r requirements.txt` et ajoute les outils de test (pytest, fcapy). Kaggle n'installe que `requirements.txt`, et la vérification des versions de session ne compare qu'à ce fichier. Raison : fcapy et ses dépendances ne servent qu'aux tests et pourraient échouer à l'installation sur l'image Kaggle. README et CLAUDE.md mis à jour.
- **Notebook `kaggle/campagne1.ipynb` :** clone du dépôt public sans jeton, `git checkout` du commit `COMMIT_ATTENDU` (le même pour toutes les sessions d'une campagne, sinon l'analyse signale un écart de commit) ; installation de `requirements.txt` et arrêt si une version installée diffère ; fichier de configuration choisi dans une variable en tête (`experiences/essai_kaggle.yaml` pour l'essai, puis `experiences/campagne1.yaml`).
- **Description de chaque session :** `<dossier_resultats>/sessions/<horodatage>.txt` (date, configuration, commit, drapeau, `os.cpu_count()`, modèle du processeur et mémoire lus dans `/proc`, plateforme, versions installées, écarts de versions). Le nom de la machine n'y est pas écrit. Aucune colonne ajoutée aux plis. `assembler` et l'analyse ne lisent que les dossiers des jeux et des fichiers nommés : le dossier `sessions/` est ignoré (testé).
- **Durée :** `timeout 11h` autour de la campagne ; lancement par « Save Version → Save & Run All », jamais en session interactive. Raison : selon des sources secondaires, une session CPU est limitée à 12 h, et une version doit se terminer dans la limite pour que sa sortie soit sauvegardée. Le code 124 de `timeout` (coupure) est un arrêt normal : l'assemblage et l'archive s'exécutent ensuite. Tout autre code non nul est une erreur qui arrête le notebook (testé avec un sous-processus simulé).
- **Reprise :** la sortie de la version précédente est ajoutée en entrée (Add Input) ; ses fichiers sont copiés dans le nouveau clone sans rien écraser, sauf les fichiers temporaires (`*.tmp`) ; refus si un pli vient d'un autre commit. La campagne saute les plis déjà présents.
- **Essai Kaggle :** `experiences/essai_kaggle.yaml` (iris, wine et zoo, les jeux de l'essai local ; mêmes réglages ; sorties dans `resultats/essai_kaggle/`) : d'abord une session courte coupée à 1 min (essai A), puis une reprise par Add Input (essai B), pour tester l'installation, les chemins, l'interruption, la récupération de la sortie et la reprise.
- **Contrôle descriptif de reproductibilité :** à l'étape 8, un petit script séparé compare les F1 macro d'iris, wine et zoo (par pli et moyennes, 8 méthodes) entre `resultats/essai_local/` (Windows, commit 0191db7) et Kaggle (l'essai Kaggle et la campagne). Les écarts sont rapportés ; rien n'est modifié en conséquence. Le script d'analyse de l'étape 6 bis n'est pas changé.
- **Raison :** décisions de l'étudiant du 2026-11-18 (plan de l'étape 7).

## 2026-11-19 — Campagne 1, étape 8 : lecture des flottants par `assembler` (limite constatée, code inchangé)
- **Constat :** `assembler` (`experiences/campagne1.py`) et `experiences/analyse_campagne1.py` lisent les CSV avec le lecteur par défaut de pandas, qui peut s'écarter d'un ulp du flottant écrit. `campagne1_par_pli.csv` diffère ainsi des `pli_k.csv` de 1,1e-16 au plus (350 F1 et 213 accuracies sur 1 520).
- **Décision :** aucun des deux scripts n'est modifié (l'analyse est figée et a été exécutée sans modification). Les comparaisons exactes (`experiences/descriptif_campagne1.py`) lisent les `pli_k.csv` avec `float_precision="round_trip"`.
- **Raison :** un écart de 1e-16 ne peut changer aucun verdict : les différences testées sont de l'ordre de 1e-2, la cohérence entre fichiers est vérifiée à 1e-12, et les égalités de H9 et H10 portent sur des chaînes identiques, toujours relues de la même façon. Pour un prochain script : lire avec `float_precision="round_trip"`.
- **Raison du choix :** décision de l'étudiant du 2026-11-19.

## 2026-11-21 — Campagne 2 : découpage, modèles, score et références (fixés AVANT tout code de calcul)
- **Question :** le score structurel classe-t-il en tête les erreurs d'un modèle figé (MLP, forêt aléatoire) mieux que les méthodes existantes ? Détection d'erreurs sur des données de même distribution ; le décalage de distribution est hors périmètre. Instructions : `docs/instructions_campagne2.md`, dont le §4 (signature, forme générale, S4, valeurs de test) et les mentions de S4 aux §6 et §7 intègrent les décisions ci-dessous.
- **Jeux et découpage :** les 19 jeux du catalogue (`charger_jeu`) et leurs 10 plis figés de la campagne 1 (`charger_plis`), sans nouveau tirage. Pour le pli k : test = pli k ; validation V = plis (k+1) mod 10 et (k+2) mod 10 ; apprentissage = les 7 autres plis. Chaque objet est testé une seule fois. Binarisation, facteurs, classes des facteurs, prétraitement, modèles et trust score sont appris sur l'apprentissage seul ; V ne sert que d'ensemble de référence (preuves du score, poids de S4, k-NN évidentiel) ; le test ne sert qu'à l'évaluation.
- **Prétraitement des modèles :** `ColumnTransformer` ajusté sur l'apprentissage. Numériques : `SimpleImputer(strategy="median")` puis `StandardScaler` ; catégorielles : `SimpleImputer(strategy="most_frequent")` puis `OneHotEncoder(handle_unknown="ignore")`. Types lus dans `variables.csv`, sans la règle « au plus 5 valeurs → catégorielle » (propre à M1). Pima : les zéros de `COLONNES_ZERO_MANQUANT` sont manquants (NaN à la lecture), donc imputés ; contrairement aux modèles « bruts » des phases 1 à 3, les modèles de la campagne 2 voient ces zéros comme manquants.
- **Modèles :** `MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, early_stopping=True, random_state=42)` ; l'arrêt précoce prend ses 10 % internes dans l'apprentissage, V n'est jamais vu. `RandomForestClassifier(n_estimators=100, random_state=42)`. Entraînés sur l'apprentissage seul, puis figés : le score ne les modifie jamais. ŷ = `predict`. Les `ConvergenceWarning` sont comptés par pli et par modèle, jamais masqués.
- **Facteurs :** binarisation de la campagne 1 (`apprendre_binarisation`) apprise sur l'apprentissage ; GreConD à 100 % de couverture, sans la classe, limite de 1 200 s. Si GreConD dépasse la limite, le jeu est abandonné pour les deux modèles, exclu des tests et listé avec sa raison.
- **Score, pour un objet x (attributs binarisés x') et la prédiction ŷ du modèle :**
  - Reconstruction, avec tous les facteurs : x̂ = réunion des intentions B_l telles que B_l ⊆ x' ; D(x) = |x̂| / |x'|, et D = 0 si x' est vide.
  - Signature, avec tous les facteurs : S(x) = { l : B_l ⊆ x' } ; même définition pour les objets de V.
  - Similarité de Jaccard : s_J(x, g) = |S(x) ∩ S(g)| / |S(x) ∪ S(g)|, et 0 si la réunion est vide.
  - Preuves, avec les vraies classes y_g des objets g de V et l'exposant η : r_η(x) = Σ_g s_J(x, g)^η·𝟙[y_g = ŷ] ; s_η(x) = Σ_g s_J(x, g)^η·𝟙[y_g ≠ ŷ] ; n_η = r_η + s_η.
  - Forme générale : E'(a, η, κ) = a + D^κ·(r_η − a·n_η) / (n_η + 2) ; u' = 1 − D^κ·n_η / (n_η + 2). La lettre η remplace γ, déjà employée par le k-NN évidentiel.
  - S1 = E'(1/2, 1, 1) = 1/2 + D·(r − s) / (2(n + 2)) (score proposé) ; S2 = E'(1/2, 1, 0) = 1/2 + (r − s) / (2(n + 2)) (ablation de D) ; S3 = E'(π(ŷ), 1, 1) − π(ŷ) = D·(r − π(ŷ)·n) / (n + 2), π(ŷ) = fréquence de ŷ dans l'apprentissage. Aucun réglage.
  - Enregistrés à titre descriptif : u' (η = κ = 1), D, r et s.
- **Aucun facteur exclu de la signature :** l'exclusion des facteurs à égalité de classe, prévue dans la première version des instructions, est supprimée. Raisons : c'est un reste de M3 ; un facteur à égalité signale une ambiguïté que les voisins doivent pouvoir montrer ; les facteurs de S1, S2 et S3 sont ainsi appris sans aucune étiquette, et les classes n'entrent que par V.
- **Variante descriptive S4 (vote pondéré des facteurs), sans hypothèse et hors de la famille de Holm :** c_l = classe majoritaire de l'extension A_l dans l'apprentissage ; égalité → le facteur ne vote pas. w_l = précision de la règle B_l → c_l sur V (parmi les g de V tels que B_l ⊆ g', la part de classe c_l) ; aucun objet de V couvert → w_l = 0, le facteur ne vote pas. S_c(x) = Σ_l 𝟙[B_l ⊆ x']·𝟙[c_l = c]·w_l ; S4 = S_ŷ / Σ_c S_c, et S4 = 1/2 si aucun facteur ne vote. La classe des facteurs ne sert qu'à S4.
- **Test de référence du score :** l'exemple des 10 personnes avec les classes du fichier d'instructions (P1, P2, P5, P8 « non » ; les autres « oui »), écrites dans le test. Ces classes diffèrent de `donnees/exemple_10_personnes.csv` (P5, P6, P10), qui n'est pas modifié. Valeurs attendues : le tableau du §4 des instructions (V = apprentissage = les 10, ŷ = oui), retrouvées à l'identique avec le GreConD du projet par un calcul en fractions exactes, avant tout code.
- **Références**, toutes sur les variables prétraitées, avec la distance euclidienne :
  - MSP : max de `predict_proba`.
  - Trust score (Jiang et al., 2018) : TS(x) = d(x, H_c') / (d(x, H_ŷ) + 1e-12), où H_c = objets d'apprentissage de classe c, d(x, H) = distance au plus proche objet de H, et c' = la classe la plus proche autre que ŷ. Sans filtrage de densité (α = 0). **Écart avec le code de référence** (vérifié le 2026-11-20 sur le dépôt google/TrustScore (trustscore.py) ; défauts k = 10, alpha = 0.0, filtering = "none", min_dist = 1e-12) : ce code prend la distance au 2e plus proche voisin de chaque classe (`query(X, k=2)[0][:, -1]`). On suit l'article (plus proche voisin), puisque les objets de test ne sont jamais dans l'apprentissage ; seul `min_dist` est repris du code, pour les doublons exacts (distance nulle).
  - k-NN évidentiel (Denœux, 1995), référence de mise en œuvre : le paquet R `evclass` de Denœux (`EkNNinit`). Sur V : pour les k = 10 plus proches voisins i de x dans V, s_i = α·exp(−γ_{y_i}·d_i²), α = 0,95 ; γ_q = 1 / (moyenne des distances euclidiennes entre paires d'objets de classe q dans V). `evclass` écrit exp(−(γ'·d)²) avec γ' = √γ_q : même fonction (Zouhal & Denœux, 1998). Si V contient moins de 2 objets de la classe q, la moyenne est prise sur toutes les paires d'objets de V. m_q = 1 − Π_{i : y_i = q}(1 − s_i) ; m({q}) ∝ m_q·Π_{r≠q}(1 − m_r) et m(Ω) ∝ Π_r(1 − m_r), normalisées ; score = BetP(ŷ) = m({ŷ}) + m(Ω)/M, M = nombre de classes du jeu.
- **Orientation :** pour les 7 scores (MSP, trust, eknn, S1, S2, S3, S4), une valeur élevée signifie que ŷ est soutenue.
- **Limite :** les modèles imputent les valeurs manquantes (« ? », zéros de Pima), alors que les facteurs n'y voient aucun attribut : le modèle et le score ne lisent pas les manquants de la même façon.
- **Raison :** décisions de l'étudiant du 2026-11-21 (plan de l'étape 1).

## 2026-11-21 — Campagne 2 : hypothèses H11 à H14 et règles d'analyse, fixées AVANT toute exécution
- **Ce qui est connu au moment de fixer les hypothèses :** aucun résultat de détection d'erreurs. Les valeurs de l'exemple des 10 personnes sont des valeurs de test, pas des résultats. Sont connus : les résultats de la campagne 1 (F1 macro par jeu de M3, STACK, LR, RF, NB, BAG, sur données binarisées et avec 90 % d'apprentissage), qui permettent d'anticiper quels jeux auront assez d'erreurs (mushroom, iris, wine probablement exclus).
- **Unité d'analyse :** par jeu et par modèle, l'AUROC poolée sur les 10 plis (chaque objet de test une fois) de la détection d'erreurs : `roc_auc_score(erreur, -score)`, erreur = 1 si ŷ ≠ y. Aucun test sur les plis.
- **Jeux terminés :** un jeu entre dans l'analyse d'un modèle si ses 10 plis sont calculés pour ce modèle ; les jeux abandonnés ou incomplets sont listés avec leur raison.
- **Jeux retenus, par modèle :** au moins 30 erreurs et au moins 30 prédictions correctes sur les 10 plis réunis. Même ensemble de jeux pour H11 à H14 et pour Friedman, pour un même modèle.
- **Nombre minimal :** au moins 10 jeux retenus pour un modèle. En dessous, la campagne est déclarée non concluante pour ce modèle : ses quatre hypothèses ne reçoivent pas de verdict, seuls les résultats descriptifs sont rapportés.
- **Hypothèses**, pour chaque modèle (MLP, RF), avec d = AUROC(A) − AUROC(B) par jeu retenu :
  - **H11 — S1 détecte mieux les erreurs que la MSP.** d = AUROC(S1) − AUROC(MSP).
  - **H12 — D(x) est utile.** d = AUROC(S1) − AUROC(S2). S1 et S2 ne se classent différemment que sur les objets où D < 1 ; sur un jeu où D = 1 pour tous les objets de test, d = 0 exactement.
  - **H13 — S1 détecte mieux que le k-NN évidentiel, calculé sur le même ensemble de référence V.** d = AUROC(S1) − AUROC(eknn). Les deux scores diffèrent par la représentation (signatures de facteurs contre variables prétraitées) et par l'agrégation (tout V pondéré par Jaccard contre 10 voisins combinés par Dempster) : H13 ne sépare pas ces deux effets.
  - **H14 — La correction par la fréquence de ŷ est utile.** d = AUROC(S3) − AUROC(S1).
- **Test :** Wilcoxon signé bilatéral, `scipy.stats.wilcoxon(d)` avec les réglages par défaut (différences nulles retirées ; mode `auto` décrit le 2026-11-18 pour scipy 1.18.1). Toutes les d nulles : p non défini, hypothèse rejetée (aucune différence).
- **Correction de Holm sur les 8 tests** (4 hypothèses × 2 modèles), α = 0,05, m = 8 dans tous les cas, même si un modèle est non concluant ou si un p n'est pas défini : p(1) ≤ … ≤ p(j) les p définis triés ; p corrigé de p(i) = min(1, max_{l ≤ i} (8 − l + 1)·p(l)).
- **Verdict :** confirmée si p corrigé < 0,05 et médiane des d (tous les jeux retenus, nulles comprises) > 0 ; rejetée sinon ; si p corrigé < 0,05 avec une médiane < 0, c'est rapporté comme une différence significative dans le sens contraire.
- **Rapporté pour chaque hypothèse et chaque modèle :** nombre de jeux retenus, nombre de jeux effectifs (d non nulles), W, p brut et p corrigé, médiane et moyenne des d, victoires, défaites et égalités par jeu (égalité = d exactement nulle).
- **Descriptif, sans verdict :**
  - AUROC et AURC de S4, à côté des six autres scores.
  - AURC par jeu, par modèle et par score. Les objets sont rangés par score décroissant ; le risque (taux d'erreur parmi les objets acceptés) est évalué à chaque seuil distinct, et l'AURC est la somme des risques pondérés par le gain de couverture, de sorte que l'ordre des ex-aequo ne compte pas.
  - Friedman et rangs moyens des 7 scores par modèle.
  - Distribution de u' (quartiles) pour les erreurs et pour les prédictions correctes.
  - Part des objets de test avec D < 1, par jeu.
  - Nombre de facteurs par pli, et nombre de facteurs à égalité de classe (sans vote dans S4) ; avertissements de convergence.
- **Lecture des CSV :** `float_precision="round_trip"` dans l'assemblage et l'analyse.
- **Script d'analyse :** `experiences/analyse_campagne2.py`, testé sur l'essai local (iris, wine, zoo : il doit conclure « non concluant ») et sur des données synthétiques, puis commité AVANT le lancement sur Kaggle et exécuté sans modification. Toute modification ultérieure est datée et justifiée ici, et les deux versions des résultats sont rapportées.
- **Étape 5, déjà décidé :** `session_kaggle.py` et le notebook sont généralisés par la configuration, au plus simple ; ordre des jeux de `campagne1.yaml`.
- **Limites notées dès la pré-inscription :** le MLP sur données tabulaires n'est qu'une première validation (pas d'images) ; l'AUROC poolée mélange les scores de modèles de plis différents (le trust score n'est pas borné, son échelle varie d'un pli à l'autre) ; a, η et κ fixés sans réglage.
- **Raison :** décisions de l'étudiant du 2026-11-21.

## 2026-11-21 — Campagne 2, étape 2 : modèles contrôlés
- **Prétraitement commun aux deux modèles :** un seul `ColumnTransformer`, ajusté sur l'apprentissage du pli ; MLP et RF sont entraînés sur la même matrice prétraitée. L'étape 4 (trust score, k-NN évidentiel) réutilise ce prétraitement : les deux modèles et les références partagent exactement le même espace.
- **Sortie dense :** `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`, pour les distances euclidiennes de l'étape 4.
- **Colonne entièrement manquante dans un apprentissage :** aucun traitement fixé à l'avance. Un test lent vérifie qu'il n'y en a aucune sur les 19 jeux × 10 plis ; si le cas existe, le travail s'arrête et la décision revient à l'étudiant.
- **Découpage :** `decouper_campagne2` (`donnees/catalogue.py`) construit apprentissage, V et test à partir des plis figés de `charger_plis`, sans aucun aléa ; indices triés.
- **Raison :** décisions de l'étudiant du 2026-11-21 (plan de l'étape 2).
- **Colonnes entièrement manquantes (complément du même jour, après le test lent) :** il en existe, toutes dans anneal : m, marvi, corr, jurofm, s et p (aucune valeur connue sur les 898 objets, vides dans les 10 apprentissages), bc (1 valeur connue, vide dans les apprentissages des plis 7 à 9) et exptl (2 valeurs connues, plis 8 et 9). sklearn les retirait d'office, avec un simple avertissement. **Choix (option a) :** `ajuster_pretraitement` retire explicitement de `X_app` les colonnes entièrement manquantes avant d'ajuster le prétraitement (appris sur l'apprentissage seul, sans fuite) ; elles sont enregistrées dans `ModelesControles.colonnes_vides` et seront rapportées par pli à l'étape 5. Cohérent avec M1, où une colonne vide ne donne aucun attribut. Rien n'est fait pour bc et exptl quand leur unique modalité est connue en apprentissage : l'imputation par la modalité la plus fréquente rend la colonne constante, donc sans effet. Le test lent vérifie, sur les 19 jeux × 10 plis, que sklearn n'émet jamais l'avertissement « Skipping features without any observed values » et que `colonnes_vides` est renseigné quand une colonne est vide. Décision de l'étudiant du 2026-11-21.

## 2026-11-21 — Campagne 2, étape 3 : score structurel
- **Emplacement :** `m5_confrontation/score_structurel.py` (M5 : confrontation de ŷ aux facteurs). La partie facteurs (couverture, D, similarités de Jaccard, règles de S4) est calculée une fois par pli et partagée par les deux modèles ; seuls r, s et les scores dépendent de ŷ.
- **η :** paramètre de `calculer_scores`, 1 par défaut ; la campagne n'utilise que η = 1. Testé à la main avec η = 2 sur l'exemple des 10 personnes.
- **S4, réutilisation de M3 :** classes et poids des facteurs par `construire_regles(facteurs, y_app, I_V, y_V, mesure="precision")`, qui applique exactement la définition décidée (majorité de l'extension en apprentissage, égalité → écarté ; précision sur V, aucun objet de V couvert → écarté).
- **S4 = 1/2 quand Σ_c S_c = 0**, y compris quand des facteurs couvrent x mais ont tous une précision nulle sur V (même valeur que lorsqu'aucun facteur ne vote).
- **Raison :** décisions de l'étudiant du 2026-11-21 (plan de l'étape 3).

## 2026-11-23 — Campagne 2, étape 4 : références (MSP, trust score, k-NN évidentiel)
- **Emplacement :** `m5_confrontation/references.py`. Les trois scores travaillent dans l'espace du prétraitement commun (étape 2) ; aucune fonction ne reçoit les classes du test.
- **Lecture d'evclass 2.0.2** (miroir CRAN `cran/evclass`, `R/EkNNinit.R` et `R/EkNNval.R`, lus le 2026-11-23) :
  - `EkNNinit` : γ'_k = 1 / √(moyenne des distances euclidiennes `dist` entre objets de la classe k), paires non ordonnées ; α = 0,95. `EkNNval` utilise exp(−γ'²·d²) avec d² = distance euclidienne au carré : c'est exactement s_i = α·exp(−γ_q·d_i²) avec γ_q = 1 / distance moyenne, comme décidé à l'étape 1.
  - `EkNNval` combine les k voisins un par un par la règle de Dempster (masses simples m({y_i}) = s_i, m(Ω) = 1 − s_i), en normalisant après chaque voisin. Par associativité de la règle de Dempster, c'est la forme fermée retenue (m_q = 1 − Π(1 − s_i) par classe, puis m({q}) ∝ m_q·Π_{r≠q}(1 − m_r), m(Ω) ∝ Π_r(1 − m_r)). Un test compare les deux calculs.
- **Écarts avec evclass, notés :**
  - Ensemble de référence : V (décision de l'étape 1), au lieu de l'apprentissage.
  - Ω : les classes du jeu entier (M = nombre de classes du jeu, décision de l'étape 1) ; evclass prend les classes présentes dans l'ensemble de référence.
  - Score : BetP(ŷ) = m({ŷ}) + m(Ω)/M (instructions) ; evclass renvoie les masses et la classe de masse maximale.
  - γ_q : valeur initiale d'`EkNNinit`, sans l'optimisation d'`EkNNfit` (Zouhal & Denœux, 1998) : aucun réglage, comme pour le score structurel.
  - Classe à moins de 2 objets dans V : evclass donne NaN, sans repli ; ici, repli sur la moyenne de toutes les paires de V (étape 1).
  - Voisins : evclass passe par `FNN::get.knnx`, sans règle d'égalité écrite ; ici, tri stable (ci-dessous).
- **Distance moyenne nulle dans une classe** (objets identiques) : même repli que pour moins de 2 objets, la moyenne de toutes les paires de V (sinon γ = ∞, et exp(−∞·0) n'est pas défini).
- **Égalité de distance au k-ième voisin :** tri stable (`np.argsort(kind="stable")`), donc les premiers dans l'ordre des indices de V sont gardés.
- **k et α en paramètres**, défauts 10 et 0,95 ; la campagne n'utilise que les défauts. k = 1 et k = 2 servent aux tests à la main.
- **Trust score :** distances exactes (`scipy.spatial.distance.cdist`) au plus proche objet de chaque classe de l'apprentissage ; c' parmi les classes de l'apprentissage autres que ŷ.
- **Raison :** décisions de l'étudiant du 2026-11-23 (plan de l'étape 4).

## 2026-12-04 — Campagne 2, étape 5 : script de campagne et session Kaggle
- **Script :** `experiences/campagne2.py` (`lire_config`, `lancer`, `calculer_pli`, `assembler`), configurations `experiences/campagne2.yaml` (19 jeux, ordre de `campagne1.yaml`) et `experiences/essai_local_c2.yaml` (iris, wine, zoo ; `resultats/essai_local_c2/`). Liste des modèles fermée (`[MLP, RF]`) et graine égale à celle de `modeles_ml/modeles_controles.py` (42), sinon refus. Outils de la campagne 1 importés sans modifier `campagne1.py` (écriture atomique, description de la machine, traçabilité).
- **Un pli :** binarisation et GreConD sur l'apprentissage (limite 1 200 s, sinon jeu abandonné, `abandon.csv`), `preparer_score` une fois, `entrainer_modeles`, puis pour chaque modèle ŷ, S1 à S4, u', MSP, trust score (apprentissage) et BetP (V). Ω = classes triées du jeu entier ; π(ŷ) lu dans l'apprentissage. Les classes du test ne servent qu'aux colonnes `y` et `erreur` (testé : classes du test décalées → toutes les autres colonnes identiques).
- **Sorties :** `resultats/campagne2/<jeu>/pli_<k>.csv`, une ligne par objet de test et par modèle : `jeu, pli, modele, indice, y, y_pred, erreur, msp, trust, eknn, S1, S2, S3, S4, u_prime, D, r, s` (u' s'appelle `u_prime`), puis les colonnes du pli (`n_app, n_val, n_test, nb_attributs, nb_constants, nb_fusions, nb_facteurs, nb_facteurs_egalite, nb_colonnes_vides, colonnes_vides, nb_variables_pretraitees, n_iter_mlp, avertissements_convergence`), les temps (`temps_binarisation_s, temps_grecond_s, temps_modeles_s` ; `temps_score_s` = partie facteurs commune + `calculer_scores` du modèle ; `temps_references_s`) et la traçabilité de la campagne 1. `campagne2_par_objet.csv` (tous les plis, relus avec `float_precision="round_trip"`, `y` et `y_pred` en texte) et `campagne2_par_jeu.csv` (par jeu et modèle : statut `termine` / `abandonne` / `incomplet`, plis, objets, erreurs, prédictions correctes, objets avec D < 1 et D = 0, nombre moyen de facteurs). Les AUROC et les tests sont laissés au script d'analyse (étape 6 bis).
- **Session Kaggle, clé `module` facultative :** `session_kaggle.py` lit le module de campagne dans la clé `module` du YAML ; **clé absente → `experiences.campagne1`**. Les trois YAML de la campagne 1 (`campagne1.yaml`, `essai_kaggle.yaml`, `essai_local.yaml`) ne sont pas modifiés ; seuls `campagne2.yaml` et `essai_local_c2.yaml` portent `module: experiences.campagne2`. Un test de non-régression vérifie que chacun des trois YAML de la campagne 1, sans clé `module`, est envoyé vers `experiences.campagne1`. Nouvelle action `assembler` (`--assembler` du module, puis plis écrits par jeu) : le notebook ne lit plus `campagne1_par_jeu.csv`.
- **Notebook renommé** `kaggle/campagne1.ipynb` → `kaggle/campagne.ipynb` (`git mv`) ; `CONFIG = "experiences/campagne2.yaml"` en tête. Les mentions de l'ancien nom dans `docs/instructions_campagne1.md`, `JOURNAL.md` et l'entrée du 2026-11-18 de ce fichier sont historiques et restent telles quelles.
- **Tests modifiés en conséquence** (décision de l'étudiant, et non pour faire passer un test) : `test_notebook_kaggle` lit `kaggle/campagne.ipynb`, attend `CONFIG = "experiences/campagne2.yaml"` et l'action `"assembler"` au lieu de `"--assembler"`, et vérifie que le notebook ne cite plus `experiences.campagne1` ni `campagne1_par_jeu`.
- **Raison :** décisions de l'étudiant (plan de l'étape 5, et précisions du 2026-12-04 : clé `module` facultative, `u_prime`, renommage du notebook).

## 2026-12-04 — Campagne 2, étape 6 : MLP sans arrêt précoce (défaut de fonctionnement)
- **Défaut constaté sur l'essai local** (`resultats/essai_local_c2_early_stopping/`, chemin corrigé le 2026-12-04 après renommage du dossier ; configuration du 2026-11-21) : MLP sur zoo, plis 1, 3, 4, 7 et 9 : arrêt à 12–13 itérations, une seule classe prédite (mammal) pour tout le test, MSP entre 0,18 et 0,32 (≈ 1/7, 7 classes). Cause : la validation interne d'`early_stopping` (10 % de l'apprentissage) ne compte qu'environ 7 objets sur zoo ; son score ne s'améliore pas pendant 10 itérations et l'apprentissage s'arrête presque au départ. Aucun avertissement de convergence sur l'essai ; iris et wine prédisent les 3 classes dans chaque pli.
- **Changement :** `MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, early_stopping=False, random_state=42)`. Tout le reste est inchangé : 100 neurones, graine 42, autres paramètres par défaut de scikit-learn ; l'arrêt se fait sur la perte d'apprentissage (`tol`, `n_iter_no_change` par défaut). Remplace la ligne MLP de l'entrée du 2026-11-21 (campagne 2) et du §3 de `docs/instructions_campagne2.md`.
- **Justification :** défaut de fonctionnement (modèle constant sur certains plis), décidé AVANT toute AUROC ; ce n'est pas un réglage sur les performances. Les nombres d'erreurs de l'essai ont été vus (filtre d'inclusion seulement). H11 à H14 et leurs critères sont inchangés.
- **Risque noté :** un MLP sans arrêt précoce peut être plus confiant (probabilités plus proches de 1), ce qui peut affaiblir le MSP et donc favoriser H11. Limite à discuter dans le mémoire.
- **Critère de défaut, fixé maintenant :** un pli est défectueux pour un modèle s'il ne prédit qu'une seule classe alors que le test en contient plusieurs, ou s'il atteint `max_iter` (avertissement de convergence). Ne pas prédire une classe rare n'est pas un défaut.
- **Raison :** décision de l'étudiant du 2026-12-04 (option b), après l'essai local de l'étape 6.
- **Complément du même jour, vérification à `max_iter=500` :** pli 0 des 19 jeux, MLP sans arrêt précoce (classes prédites, n_iter, MSP ; aucun nombre d'erreurs, aucune AUROC). Aucune classe unique prédite. `max_iter` atteint (avec avertissement de convergence) sur 8 jeux : iris, pima, balance-scale, breast-cancer, credit-approval, glass, heart-statlog, vowel.
- **Correction du critère :** atteindre `max_iter` n'est pas le défaut visé (un modèle non entraîné) ; on exige en revanche la convergence de la perte d'apprentissage. D'où **`max_iter=3000`** (précédent : phase 1, entrée du 2026-10-22). Configuration en vigueur : `MLPClassifier(hidden_layer_sizes=(100,), max_iter=3000, early_stopping=False, random_state=42)` ; §3 de `docs/instructions_campagne2.md` mis à jour.
- **Règle fixée AVANT la relance :** si des jeux atteignent encore 3000 itérations, on garde 3000, on note l'avertissement par jeu, et rien d'autre n'est modifié. Seul défaut bloquant : une seule classe prédite alors que le test en contient plusieurs.
- **Risque :** un MLP plus confiant rend le MSP moins informatif, ce qui peut favoriser H11. **Élément de lecture fixé maintenant :** on regardera si H11 tient aussi pour la RF, que ce changement ne touche pas.

## 2026-12-04 — Campagne 2, étape 6 bis : script d'analyse
- **Script :** `experiences/analyse_campagne2.py` (`analyser`, `verifier_coherence`, `selectionner_jeux`, `auroc`, `aurc`, `tableau_auroc`, `wilcoxon_pre_inscrit`, `holm`, `tester_hypotheses`, `friedman_par_modele`, `quartiles_u_prime`, `descriptif_par_jeu`, `ecrire_rapport`). Réutilise de `analyse_campagne1.py`, sans le modifier : `verifier_tracabilite`, `verdict_superiorite`, `_resume`, `_raison`, `_tableau_md`, `_chemin_relatif`, `ResultatsIncoherents`. Les deux CSV sont lus avec `float_precision="round_trip"`.
- **Sens des scores** (constante `SENS`, testée) : une erreur est signalée par msp, trust, eknn, S1, S2, S3 ou S4 bas, et par u' haut. AUROC = `roc_auc_score(erreur, sens · score)` (ex-aequo comptés 1/2) ; AURC selon la définition pré-inscrite.
- **Wilcoxon :** réglages pré-inscrits passés explicitement : `zero_method="wilcox"`, `method="auto"` (ligne « Test : » de l'entrée du 2026-11-21, campagne 2 : « réglages par défaut (différences nulles retirées ; mode `auto` décrit le 2026-11-18 pour scipy 1.18.1) » ; ligne H8 du 2026-11-18 : « Différences nulles retirées (`zero_method="wilcox"`). Méthode du p `"auto"` »).
- **Toutes les d nulles :** la règle pré-inscrite est appliquée explicitement, sans appeler scipy : W et p non définis, hypothèse rejetée (aucune différence). Dans Holm, ce test compte dans m = 8, est placé après les p définis, et son p corrigé reste non défini ; les autres p corrigés sont ceux qu'ils seraient s'il valait 1 (testé).
- **Constat sur scipy 1.18.1** (version de l'analyse, déjà fixée dans `requirements.txt`) : `wilcoxon(d)` avec d toutes nulles renvoie p = 1 jusqu'à 13 d (permutations exhaustives) et NaN à partir de 14. La docstring d'`appliquer_wilcoxon` (`analyse_campagne1.py`) et l'entrée du 2026-11-18 (« scipy renvoie p = NaN ») sont donc inexactes en dessous de 14 jeux. `analyse_campagne1.py` n'est pas modifié ; les résultats de la campagne 1 ne sont pas touchés (aucune hypothèse n'y avait toutes ses d nulles).
- **Ajouts descriptifs, hors pré-inscription :** AUROC et AURC de u' (les quartiles de u' sont pré-inscrits) ; AUROC et AURC des jeux terminés non retenus, quand elles sont définies (au moins une erreur et une prédiction correcte), avec une colonne `retenu`. Les tests et Friedman n'utilisent que les jeux retenus.
- **Friedman :** calculé à partir de 2 jeux retenus, même pour un modèle non concluant (descriptif) ; sinon « non calculé ».
- **Trust score :** seulement par des statistiques de rang (AUROC, AURC, rangs de Friedman) ; aucune moyenne, aucun quantile, aucune figure (testé par invariance à une transformation croissante).
- **Défauts du MLP :** `plis_defectueux` (une seule classe prédite alors que le test en contient plusieurs) et `avertissements` (plis avec un avertissement de convergence), rapportés par jeu et par modèle ; aucune exclusion.
- **Raison :** décisions de l'étudiant du 2026-12-04 (plan de l'étape 6 bis).

## 2026-12-04 — Campagne 2, étape 7 : essai sur Kaggle avant la campagne
- **But :** vérifier l'environnement Kaggle avec le commit de la campagne : clé `module` (envoi vers `experiences.campagne2`), action `assembler`, archive, versions installées (`ecarts_versions: aucun`), nombre de cœurs, temps par pli (comparés à l'essai local et au majorant d'environ 3 h). **Ce n'est pas un lancement de la campagne** : la campagne reste lancée une seule fois (instructions, §8).
- **Configuration :** `experiences/essai_kaggle_c2.yaml`, réglages identiques à `campagne2.yaml` (module, modèles, graine, délai GreConD), sauf les jeux (iris, wine, zoo) et le dossier (`resultats/essai_kaggle_c2/`). Testé contre `campagne2.yaml` et `essai_local_c2.yaml`.
- **Aucun verdict n'en sort :** iris, wine et zoo sont exclus par le filtre d'inclusion (moins de 30 erreurs pour chaque modèle sur l'essai local).
- **Même commit** (`COMMIT_ATTENDU`) pour l'essai Kaggle et pour la campagne.
- **Dossiers non suivis par git :** `resultats/campagne2/` et `resultats/essai_kaggle_c2/` ne doivent contenir aucun fichier suivi ; sinon le clone Kaggle les contiendrait et la reprise sauterait les plis. Testé (`git ls-files`). C'est pourquoi `essai_local_c2.yaml`, dont le dossier est commité, ne peut pas servir d'essai Kaggle.
- **Raison :** décision de l'étudiant du 2026-12-04.

## 2026-12-04 — Campagne 2, étape 8 : analyse et test des dossiers de Kaggle
- **Analyse :** `experiences/analyse_campagne2.py` exécuté sans modification (aucune différence avec le commit 9189274) sur `resultats/campagne2/` ; sorties dans `resultats/campagne2/analyse/`.
- **Test modifié, par décision de l'étudiant** (et non pour faire passer un test) : `test_dossiers_de_kaggle_non_suivis_par_git` vérifiait l'état courant du dépôt (`git ls-files`), utile avant le lancement. Une fois les résultats commités, il échoue par construction. Il devient `test_dossiers_de_kaggle_absents_du_commit_execute` : `resultats/campagne2/` et `resultats/essai_kaggle_c2/` sont absents du commit exécuté sur Kaggle, 9189274f100e988ec3d864e4f7a54f17ed340ea5 (`git ls-tree -r`), avec un contrôle positif (`experiences/campagne2.yaml` présent dans ce commit). La garantie utile (la reprise sur Kaggle n'a sauté aucun pli) reste vérifiée ; le log confirme « sautés : 0 ».
- **Raison :** décision de l'étudiant du 2026-12-04.

## 2026-12-07 — Campagne 3 : choix des jeux (fixé avant les résultats de l'ablation exploratoire)
- **Fixé avant la lecture des résultats de l'ablation exploratoire de la campagne 2**, ni calculée ni lue à cette date. Aucun modèle entraîné, aucune AUROC, aucun nombre d'erreurs sur ces jeux. Seuls ont été mesurés, sur un pli provisoire (non figé), la binarisation, GreConD et la mémoire : GreConD a tourné sur krkopt, magic-telescope, satimage, optdigits, waveform-5000, spambase et splice, jamais sur car ni monks-2.
- **Critères a priori :**
  - aucun des 19 jeux des campagnes 1 et 2, ni quasi-doublon ;
  - au plus 20 000 objets, sauf krkopt (28 056), exception nommée : pic de mémoire mesuré à 550 Mo sur un pli ;
  - au moins 10 objets par classe ;
  - groupe C : toutes les variables nominales ou binaires ; groupe N : toutes numériques. Le type est celui d'OpenML. Un jeu mixte est exclu ;
  - filtre d'inclusion de la campagne 2 (au moins 30 erreurs et au moins 30 prédictions correctes), appliqué de la même façon.
- **Version :** la plus ancienne version active d'origine (ni variante binarisée, ni sous-échantillon). Identifiants et versions dans `experiences/campagne3_jeux.yaml`. Colonnes retirées : identifiants marqués par OpenML (`Instance_name` pour splice, `ID` pour magic-telescope) et `id` pour monks-2.
- **Groupe C (7) :** car, tic-tac-toe, kr-vs-kp, splice, SPECT, monks-2, krkopt.
- **Groupe N (10) :** segment, vehicle, waveform-5000, spambase, satimage, optdigits, magic-telescope, wall-robot-navigation, phoneme, blood-transfusion.
- **Exclus par les critères :** soybean (classe de 8 objets) ; haberman (mixte : année d'opération nominale dans OpenML ; le type de la source n'est pas corrigé).
- **monks-2 :** jeu complet = `monks-2.test` de l'archive UCI (432 combinaisons), égal à OpenML 334 v1 dédoublonné.
- **Parentés notées, non exclusives :** car et nursery (DEX), kr-vs-kp et krkopt (échecs), waveform et led7 (générateurs de Breiman).
- **Produits cartésiens complets :** car (4×4×4×3×3×3 = 1 728) et monks-2 (3×3×2×3×4×2 = 432). krkopt n'en est pas un : 28 056 combinaisons sur 4×4×8×8×8×8 = 65 536, il en manque 37 480 (roi blanc limité à 10 cases, le triangle a1-d1-d4, par symétrie ; positions légales seulement). Attendu avant toute exécution : facteurs GreConD réduits en grande partie à des attributs isolés sur car et monks-2, donc score sans structure factorielle sur ces jeux.
- **Descripteurs pré-inscrits**, calculés par jeu et par pli, rapportés dans l'analyse : part de facteurs à 1 attribut ; indicateur « produit cartésien complet » ; part des variables découpées par seuils (contre traitées comme catégorielles par M1).
- **Comparaison des groupes C et N :** test secondaire (Mann-Whitney sur les d), précisé avec les hypothèses de la campagne 3 ; descriptive seulement si un groupe compte moins de 5 jeux retenus pour un modèle. Seuil fixé le 2026-12-07, avant l'ablation.
- **Copies figées** (`donnees/brutes/campagne3/`, `donnees/catalogue_campagne3.py`) : fichier ARFF de chaque version OpenML, somme MD5 contrôlée contre la description OpenML, lu une fois par le lecteur liac-arff de scikit-learn 1.9.0, version de `requirements.txt` (`sklearn.externals._arff`, liac-arff 2.4.0, module interne, utilisé seulement pour figer ; le lecteur de scipy échoue sur l'en-tête de krkopt) et écrit en CSV avec toutes ses colonnes ; contrôlé identique à `fetch_openml` sur les 16 jeux OpenML. monks-2 : `monks-2.test` copié tel quel. Sommes SHA-256 dans `sources.csv`.
- **Plis :** 10 plis stratifiés par jeu (`StratifiedKFold`, `shuffle=True`, `random_state=42`, comme en campagne 1), sur le jeu entier, dans `donnees/decoupages/campagne3/`, jamais régénérés. Leur usage (apprentissage, V, test) est fixé avec les hypothèses de la campagne 3.
- **Raison :** jeux indépendants des campagnes 1 et 2 pour confirmer tout correctif issu de l'ablation exploratoire ; deux groupes pour tester l'effet de la discrétisation.

## 2026-12-19 — Campagne 3 : copies figées en fins de ligne LF, `.gitattributes`
- **Constat :** pandas, sous Windows, avait écrit les 16 CSV OpenML, les 17 fichiers de plis, `variables.csv` et `sources.csv` en fins de ligne CRLF ; git (`core.autocrlf=true`) les stockait en LF. Les SHA-256 de `sources.csv`, calculées sur les fichiers CRLF, auraient échoué sur un clone Linux (Kaggle). Valeurs inchangées.
- **Correction :** écriture avec `lineterminator="\n"` dans `donnees/catalogue_campagne3.py` ; les 35 fichiers convertis en LF ; les 16 SHA-256 concernées recalculées (monks-2, déjà en LF, inchangée) ; test « aucun `\r` » dans les copies et les plis de la campagne 3.
- **`.gitattributes` : `donnees/** -text`** (aucune conversion de fins de ligne sous `donnees/`) : avec `core.autocrlf=true`, un checkout Windows reconvertirait LF → CRLF et casserait les SHA-256.
- **Campagne 1, défaut présent depuis a930e91 (2026-11-16) :** les SHA-256 de pima, mushroom et vote dans `donnees/catalogue.csv` avaient été calculées sur des copies en CRLF (checkout Windows), alors que git suit ces fichiers en LF. Corrigé : les 39 fichiers suivis sous `donnees/` en CRLF sur le disque réécrits depuis leur objet git (contenu identique une fois les `\r` retirés ; aucun `renormalize`), puis `ecrire_catalogue()` relancé sans internet : seules ces 3 sommes changent. Seuls les tests lents lisent ces sommes (aucun chargement ne les vérifie). Les résultats des campagnes 1 et 2 ne sont pas touchés : Kaggle a lu les octets suivis par git (LF), et pandas lit CRLF et LF de la même façon (essai Kaggle de la campagne 2 identique à l'essai local).
- **Raison :** décision de l'étudiant du 2026-12-19.
