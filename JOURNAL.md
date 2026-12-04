# Journal

## 2026-10-21 — Étape 0 : mise en place
- **Fait :** dépôt git, structure des dossiers, `README.md`, `requirements.txt` (numpy 2.5.0, pandas 3.0.3, scikit-learn 1.9.0, pytest 9.1.1), instructions copiées dans `docs/instructions_phase1.md`, `exemple_10_personnes.csv` placé dans `donnees/`.
- **Résultats :** exemple vérifié : 10 objets, 8 attributs, 30 croix. `pytest` s'exécute (aucun test pour l'instant).
- **Questions ouvertes :** aucune.

## 2026-10-21 — Étape 1 : outils FCA de base
- **Fait :** `m2_facteurs/fca.py` (`extension`, `intention`, `est_concept`, `enumerer_concepts` par Close-by-One), chargeur `donnees/exemple.py`, 9 tests dans `tests/test_fca.py`.
- **Résultats :** 22 concepts sur l'exemple des 10 personnes (haut, bas, 20 non triviaux), tous fermés, identiques à ceux de `fcapy`.
- **Questions ouvertes :** `fcapy` dépend de `skmine`, qui utilise des API numpy dépréciées (avertissements avec numpy 2.5) ; à surveiller si numpy est mis à jour.

## 2026-10-21 — Étape 2 : GreCon
- **Fait :** `m2_facteurs/grecon.py` (GreCon glouton sur tous les concepts, arrêts par couverture cible ou nombre maximal), `m2_facteurs/factorisation.py` (résultat commun, produit booléen), 10 tests dans `tests/test_grecon.py`.
- **Résultats :** F1 à F4 conformes (8, 6, 4, 4 croix ; 22/30 avec 4 facteurs) ; 8 facteurs pour 30/30 ; A ∘ B = I et A ∘ B ≤ I à chaque k. Les règles d'égalité servent dès l'exemple : F6 {Adult, Male, Overweight} est préféré à {Female, Obese} par l'ordre lexicographique ; F8 {Male} par la plus grande extension.
- **Questions ouvertes :** aucune.

## 2026-10-21 — Étape 3 : GreConD
- **Fait :** `m2_facteurs/grecond.py` (construction attribut par attribut, égalité → premier attribut dans l'ordre des colonnes, option `trace`), type `PasTrace` dans `factorisation.py`, 10 tests dans `tests/test_grecond.py`, script `experiences/comparer_pybmf.py`.
- **Résultats :** F1 à F3 identiques à GreCon ; F4 = {P6, P10} × {Elderly, Underweight}, 3 croix, 21/30 avec 4 facteurs ; 8 facteurs pour 30/30 ; reconstruction exacte. La trace montre l'égalité Adult / Overweight (6) au premier pas, résolue en faveur d'Adult. GreConD manque {Adult, Female} (4 croix) en F4 parce qu'aucun des deux attributs seul ne domine : c'est le prix du glouton attribut par attribut.
- **Comparaison PyBMF (commit 03c9b43) :** 7 facteurs, 28/30 croix. Deux écarts de PyBMF : (1) le dernier facteur est perdu (`early_stop(k=k)` au lieu de `k+1`) ; (2) `best_u` est mis à jour au milieu du parcours des attributs, donc les candidats ne sont pas tous évalués depuis le même D, contrairement à l'article (F2 = {Adult, Female} avant {Elderly, Female}, contraire au résultat attendu). *Corrigé à l'étape 6 : les scores non décroissants de PyBMF (8, 4, 6) avaient d'abord été cités comme preuve ; ce n'en est pas une, car un GreConD fidèle à l'article peut aussi produire des scores non décroissants (voir étape 6).*. Règle d'égalité identique à la nôtre ; tous ses facteurs sont des concepts.
- **Questions ouvertes :** mentionner ces écarts de PyBMF dans le mémoire ?

## 2026-10-21 — Étape 4 : Pima Indians Diabetes
- **Fait :** `donnees/pima.py` (téléchargement unique, chargement, découpages figés), copie figée `donnees/pima.csv`, indices dans `donnees/decoupages/`, script `experiences/decrire_pima.py`, 8 tests dans `tests/test_pima.py`.
- **Source :** OpenML inaccessible depuis notre réseau ; CSV UCI via le miroir GitHub de J. Brownlee (voir DECISIONS.md, avec SHA-256).
- **Résultats :** 768 objets, 500 négatifs / 268 positifs (34,9 %). Découpages 460 / 154 / 154, proportion de positifs 35,0 / 35,1 / 34,4 %. Zéros : glucose 5, pression 35, pli_cutane 227 (29,6 %), insuline 374 (48,7 %), imc 11 ; grossesses 111 (vraies valeurs).
- **Questions ouvertes :** traitement des zéros-manquants avant la binarisation (étape 5), surtout insuline et pli_cutane.

## 2026-10-21 — Étape 5 : M1 binarisation
- **Fait :** `m1_binarisation/binarisation.py` (`apprendre_seuils`, `binariser`), constante `COLONNES_ZERO_MANQUANT` dans `donnees/pima.py`, script `experiences/binariser_pima.py`, 7 tests dans `tests/test_binarisation.py`.
- **Résultats :** terciles appris sur l'apprentissage seul, zéros manquants exclus (option b). Seuils : glucose 105 / 129, insuline 90 / 165, pli_cutane 25 / 33, imc 29,5 / 34,6, age 25 / 37… Contextes 460 / 154 / 154 × 24 attributs, densités 0,298 / 0,298 / 0,297 (maximum 1/3 sans valeur manquante). Fichiers dans `resultats/pima_m1_*_2026-10-21.csv`.
- **Questions ouvertes :** version de Pima sans valeurs manquantes, reportée : supprimer les patientes incomplètes (392 restantes) ou les colonnes insuline et pli_cutane ? Restreindre les découpages existants ou en créer de nouveaux ?

## 2026-10-21 — Étape 6 : GreCon et GreConD sur Pima
- **Fait :** `nb_facteurs_pour_couverture` dans `factorisation.py` (+ 2 tests), `experiences/contextes_pima.py` (point d'entrée commun vers M1, réutilisé par `binariser_pima.py`), script `experiences/factoriser_pima.py`.
- **Résultats (apprentissage, 460 × 24, 3292 croix, sans la classe) :** GreCon et GreConD : 17 / 21 / 26 facteurs pour 80 / 90 / 100 %. GreCon 17,8 s (7 212 concepts, énumération 1,5 à 2,2 s), GreConD 0,2 s. Reconstruction exacte, aucune croix hors de I. F1 commun {grossesses<=2, age<=25} ; le F2 de GreCon {grossesses>5, age>37} (188 croix) n'arrive qu'en F14 chez GreConD, avec un score supérieur à F2–F13 : les scores de GreConD ne sont pas forcément décroissants. Les facteurs sont surtout des attributs seuls (terciles mutuellement exclusifs, ~150 objets par colonne). 26 facteurs alors que 24 suffisent (un concept-attribut par colonne) : le glouton n'est pas optimal.
- **Questions ouvertes :** des facteurs à un seul attribut donneront des règles M3 très simples ; à surveiller dans le diagnostic des erreurs (phase 2).

## 2026-10-22 — Étape 7 : M3 facteurs → classifieurs
- **Fait :** `m3_classifieurs/classifieur_factoriel.py` (`construire_regles`, `predire` all-votes / best-vote, `compter`, `decrire_facteurs`), 13 tests dans `tests/test_classifieur_factoriel.py`, script `experiences/regles_pima.py`.
- **Résultats :** valeurs attendues retrouvées (F3 {Normal} → N, précision 0,75, accuracy 0,70 ; F1 {Adult, Male} écarté). Sur Pima, GreCon et GreConD donnent les mêmes 26 facteurs dans un ordre différent : à 100 % de couverture, leurs classifieurs seront identiques. Aucun facteur écarté. 21 règles votent 0, 5 votent 1 ; précision des règles de classe 1 entre 0,52 et 0,67, contre jusqu'à 0,91 pour la classe 0 ; l'accuracy favorise au contraire les règles de classe 1.
- **Questions ouvertes :** all-votes avec précision risque de ne presque jamais prédire la classe 1 (F1 macro faible) ; GreCon et GreConD ne se distingueront qu'avec k < 26.

## 2026-10-22 — Étape 8 : modèles classiques
- **Fait :** `modeles_ml/modeles_classiques.py` (5 modèles, hyperparamètres par défaut, standardisation dans un Pipeline pour les données brutes), script `experiences/modeles_pima.py` (validation seulement), 10 tests dans `tests/test_modeles_classiques.py`.
- **Résultats (validation, 154 patientes dont 54 de classe 1) :** données brutes : accuracy 0,734 à 0,753, F1 macro 0,701 à 0,727 (meilleur : MLP) ; données binarisées : accuracy 0,695 à 0,747, F1 macro 0,663 à 0,710 (meilleur : régression logistique). La binarisation coûte 1 à 4 points. Régression logistique et arbre (bruts) : mêmes scores par coïncidence, 26 désaccords. MLP binarisé : 0,95 sur l'apprentissage, surapprentissage.
- **Incident :** MLP non convergé en 2000 itérations sur les données binarisées ; `max_iter=3000` (converge en 2344), test de non-convergence ajouté. Tests réorganisés (106 s → 24 s).
- **Questions ouvertes :** réglage des hyperparamètres et imputation des zéros, reportés.

## 2026-10-22 — Étape 9 : tableau de résultats sur le test
- **Fait :** `experiences/evaluation.py` (`metriques`, `taux_accord`, `accuracy_decides`, 4 tests), script `experiences/tableau_resultats_pima.py`, tableau `resultats/pima_resultats_test_2026-10-22.csv` (16 classifieurs factoriels, 10 modèles classiques).
- **Résultats (test, 154 patientes dont 53 de classe 1 ; « toujours 0 » = 0,656) :**
  - GreCon et GreConD identiques ligne à ligne (mêmes 26 facteurs).
  - Poids = précision : classe 1 presque jamais prédite (0 à 6 fois) ; accuracy 0,656 à 0,688, F1 macro 0,40 à 0,49. best-vote / précision / validation prédit toujours 0.
  - Poids = accuracy : all-votes 0,669 / F1 0,533 (18 prédits en 1) ; best-vote 0,62–0,63 / F1 0,62–0,63 (90–95 prédits en 1, surprédiction). Poids apprentissage et validation : écart moyen 0,033, aucune prédiction changée en all-votes.
  - Aucun x non couvert, aucune égalité (≈ 7 règles à un attribut par patiente) ; `accuracy_decides` = accuracy.
  - Modèles classiques : meilleurs 0,740 (régression logistique brute et binarisée, forêt brute), F1 macro ≈ 0,70.
  - La régression logistique sur les données binarisées est elle aussi un vote pondéré des 24 attributs. Avec ses poids appris, elle atteint 0,740, contre environ 0,68 pour M3 : les poids comptent. Mais si les 26 facteurs sont presque tous des attributs isolés, les facteurs n'apportent aucune structure au-delà des attributs. La limite vient alors de l'association binarisation + BMF, pas seulement du vote.
  - Accord des classifieurs factoriels avec forêt et MLP : 0,64 à 0,75.
  - Erreur type d'une accuracy ≈ ±0,037 sur 154 patientes : seuls l'écart M3 / meilleurs modèles et l'effondrement du F1 macro avec la précision sont nets.
  - Makhalova & Trnecka obtiennent 0,66 sur Pima (all-votes, précision), pour une classe majoritaire de 0,650. Notre résultat reproduit le leur.
- **Vérifications sur l'apprentissage (sans le test) :**
  - a. 24 facteurs sur 26 n'ont qu'un attribut ; les deux autres, F1 {grossesses<=2, age<=25} et F2 {grossesses>5, age>37}, relient grossesses et âge, les deux variables les plus corrélées.
  - b. Densité 0,2982 = 3292 / (460 × 24), avec 3292 = 460 × 8 − 388 valeurs manquantes (3 + 19 + 136 + 222 + 8) ; 236 patientes sur 460 ont leurs 8 attributs. La valeur attendue de 8/24 = 0,333 n'est atteinte qu'avec l'option (a) : elle était fausse, car elle ignorait le choix de l'étape 5 (option b, conservée).
  - c. Zéros : glucose 3, pression 19, pli_cutane 136, insuline 222, imc 8 ; 224 patientes ont au moins un zéro. Imbrication complète : les 136 patientes à pli_cutane = 0 ont toutes insuline = 0.
  - d. Aucun facteur ne correspond aux zéros (impossible avec l'option b : un zéro ne donne aucun attribut). Effet indirect seulement : les colonnes de l'insuline ne comptent qu'environ 80 patientes (238 insulines connues), d'où F21 à F23 en fin de liste.
  - Correction : à l'étape 5, « 227 patientes avec insuline et pli cutané manquants » avait été avancé sans vérification ; 227 est le nombre de pli_cutane = 0 sur les 768 patientes. L'imbrication est maintenant vérifiée sur l'apprentissage (136/136).
- **Règle à partir de maintenant :** le test n'est plus utilisé avant le tableau final.
- **Questions ouvertes (phase 2) :** normaliser les votes par classe (21 règles votent 0, 5 votent 1) ; nombre de facteurs k < 26 ; règles en conflit ; facteurs plus riches (autre binarisation, intentions plus longues) ; l'accord modéré avec les modèles signale-t-il leurs erreurs ou la faiblesse de M3 ?

## 2026-10-22 — Étape 10 : protocole de validation croisée et référence
- **Fait :** plis `donnees/decoupages/cv10_pima.csv` (10 plis stratifiés sur les 614 patientes apprentissage + validation, test scellé), `creer_plis_cv10` / `charger_plis_cv10` dans `donnees/pima.py`, `contextes_pli` (seuils réappris par pli, option b), script `experiences/cv_reference_pima.py`, 8 tests dans `tests/test_plis.py`. `metriques` : `zero_division=0` explicite (même valeur, sans avertissement).
- **Résultats (moyenne ± écart-type, 61 patientes évaluées par pli dont 21,5 de classe 1) :** règle majoritaire 0,650 ± 0,006 (F1 macro 0,394) ; all-votes précision 0,689 ± 0,025 (F1 0,533, 4,8 prédits en 1) ; best-vote précision 0,656 ± 0,015 (F1 0,432, 1,4 prédits en 1) ; all-votes accuracy 0,686 ± 0,067 (F1 0,605) ; best-vote accuracy 0,617 ± 0,070 (F1 0,615, 42 prédits en 1). 26 facteurs dans chaque pli ; aucun non-couvert ni égalité. Conforme à l'attendu (0,65 à 0,69, F1 faible avec la précision).
- **Notes d'interprétation (les critères restent figés) :**
  1. La configuration principale de H2 (best-vote + précision, nominale) a un F1 macro de 0,432, presque celui de la règle majoritaire (0,394). H2 pourrait être confirmée simplement parce que l'interordinale prédit plus souvent la classe 1. Si H2 est confirmée, il faudra vérifier que le gain va de pair avec des intentions plus longues parmi les facteurs qui votent (colonne de l'étape 13).
  2. Les parties d'apprentissage des plis se recouvrent à environ 89 % : les écarts-types sous-estiment l'incertitude. On ne conclut pas sur de petits écarts de moyennes.
- **Questions ouvertes :** aucune.

## 2026-10-24 — Étape 11 : M1, échelle interordinale
- **Fait :** paramètre `echelle` dans `binariser`, `contextes_pima` et `contextes_pli` ; 4 attributs par variable (`v<=t1`, `v<=t2`, `v>t1`, `v>t2`), mêmes seuils ; 6 tests ajoutés dans `tests/test_binarisation.py`.
- **Résultats :** tableau des instructions reproduit ; 32 attributs ; densité de l'apprentissage 6584 / 14720 = 0,4473 (= 2 × 3292 croix nominales) ; t1 < t2 strictement pour chaque variable, sur l'apprentissage complet et dans les 10 plis ; échelle nominale inchangée (fichiers de la phase 1 identiques octet par octet).
- **Prédiction écrite avant l'étape 12 :** « En interordinale, une colonne couvre environ 2/3 des patientes (≈ 307 croix). Une conjonction de 2 ou 3 attributs larges de variables indépendantes couvre ≈ 408 croix. H1 devrait donc être confirmée même sans corrélation entre les variables. Des intentions longues ne prouvent pas une structure liée à la classe : c'est H2 qui le dira. »
- **Questions ouvertes :** aucune.

## 2026-10-24 — Étape 12 : structure des facteurs selon l'échelle
- **Fait :** `enumerer_concepts(I, nb_max)` et `TropDeConcepts` (fca.py), `choix_sur_egalite` (grecond.py), 3 tests ajoutés ; scripts `experiences/structure_facteurs_pima.py` et `experiences/grecon_interordinale_pima.py`.
- **Résultats (GreConD, apprentissage de la phase 1, 460 patientes) :**
  - Nominale : 24 attributs, densité 0,2982, 17 / 21 / 26 facteurs pour 80 / 90 / 100 %, 92,3 % de facteurs à un seul attribut, longueur moyenne 1,08.
  - Interordinale : 32 attributs, densité 0,4473, 20 / 26 / 45 facteurs, **2,2 % de facteurs à un seul attribut → H1 confirmée** (critère < 50 %), longueur moyenne 2,76 ; longueurs 1 : 1, 2 : 15, 3 : 24, 4 : 4, 5 : 1.
  - Réserve : la fermeture ajoute les attributs impliqués (`grossesses<=2` implique `grossesses<=5`), ce qui gonfle les longueurs. En variables distinctes, 26,7 % des facteurs interordinaux ne portent que sur une variable (1,89 variable en moyenne) ; H1 resterait confirmée avec ce décompte.
  - Choix de GreConD sur une égalité : 5 en nominale, 12 en interordinale, tous avec des fermetures différentes (l'ordre des colonnes change réellement les facteurs).
  - Proportion de classe 1 par facteur (descriptif) : médiane 0,340 / 0,373, part < 0,2 : 0,231 / 0,267, part > 0,5 : 0,192 / 0,178. Les facteurs sont plus longs, pas plus purs vis-à-vis de la classe (conforme à la prédiction de l'étape 11).
  - GreCon interordinal : 150 555 concepts (énumération 35 s, sous la limite de 200 000), 39 facteurs en 309 s (total 369 s, sous 10 minutes). Facteurs différents de GreConD : 14 communs, 25 propres à GreCon, 31 propres à GreConD (identiques en phase 1). Chiffres relevés à l'écran, sans CSV.
- **Décision de priorité :** l'étape 13 se fait telle que prévue (elle clôt H2 et H3), puis l'étape 14 (mushroom) devient prioritaire. La piste binarisation de Pima s'arrête après l'étape 13. Elle devient une limite documentée et une perspective.

## 2026-10-24 — Étape 13 : M3 en validation croisée (clôt H2 et H3)
- **Fait :** poids `lift` dans `construire_regles`, `regles_qui_votent` (règles qui votent effectivement), 5 tests ajoutés ; script `experiences/cv_grille_pima.py` (12 configurations factorielles, règle majoritaire, Naive Bayes de Bernoulli, régression logistique et forêt aléatoire sur chaque binarisation et sur les données brutes).
- **H2 rejetée :** best-vote + précision, l'interordinale bat la nominale en F1 macro dans 7 plis sur 10 (seuil 8 ; pli 7 à égalité exacte). F1 macro moyen 0,432 → 0,496, prédits en classe 1 : 1,4 → 3,2 (21,5 réels).
- **H3 rejetée :** critères (i) et (ii) satisfaits pour all-votes (nominale et interordinale), pas pour best-vote (2 combinaisons sur 4). best-vote + lift surprédit la classe 1 (42 à 44 pour 21,5) et passe sous la règle majoritaire (0,617 et 0,585 contre 0,650).
- **Résultat principal :** le Naive Bayes de Bernoulli (vote d'attributs isolés) dépasse le meilleur M3 (interordinale, all-votes, lift : accuracy 0,715, F1 macro 0,617) d'environ 0,10 de F1 macro (0,71). Les conjonctions de la BMF n'apportent rien de plus que des attributs isolés bien pondérés. Deux défauts se cumulent : des facteurs non liés à la classe (étape 12) et des poids heuristiques au lieu de poids appris. Références : régression logistique 0,756 / 0,724 sur chaque binarisation, 0,782 / 0,745 sur les données brutes.
- **best-vote + lift :** le lift d'une règle de classe 0 vaut au plus 1/0,65 ≈ 1,54, celui d'une règle de classe 1 au moins 0,5/0,35 ≈ 1,43. Presque toute règle de classe 1 l'emporte donc (« presque toujours », pas « toujours » : explication plausible, non vérifiée). En nominale, best-vote + lift et best-vote + accuracy donnent les mêmes prédictions dans les 10 plis.
- **Structure des votants :** interordinale, all-votes : 2,48 attributs (1,70 variable) ; best-vote + précision : 2,82 attributs (1,85 variable) ; nominale ≈ 1,06 à 1,14. Aucun non-couvert, aucune égalité.
- **Conclusion :** la piste Pima est close. Le meilleur M3 (0,715) est cohérent avec l'article (0,73).
- **Question ouverte (après le 29 octobre) :** stacking = régression logistique sur la matrice A des facteurs, comparée à une régression logistique sur les attributs d'origine.

## 2026-10-28 — Étape 14 : mushroom (H4)
- **Fait :** `donnees/mushroom.py` (téléchargement unique depuis OpenML, copie figée `donnees/mushroom.csv`, découpage 60/20/20 et 10 plis figés, test scellé), `apprendre_modalites` / `binariser_categoriel` dans M1 (« ? » et valeurs absentes de l'apprentissage sans attribut, attributs constants retirés), script `experiences/cv_mushroom.py`, 8 tests dans `tests/test_mushroom.py`.
- **Vérifications :** 8124 lignes, 22 variables + la classe, 4208 comestibles / 3916 vénéneux, 2480 « ? » toutes dans stalk-root : conforme. veil-type à valeur unique, retiré (115 attributs par pli).
- **Résultats (10 plis, 649 ou 650 champignons évalués dont 313,3 vénéneux) :** **H4 confirmée** : best-vote + précision 0,998 ± 0,002 (F1 0,998 ; article 0,99). all-votes + précision 0,897 (article 0,93) ; best-vote + lift 0,971 ; best-vote + accuracy 0,921 ; règle majoritaire 0,518. Aucun non-couvert, aucune égalité. 118 à 123 facteurs par pli, 1,7 à 4,2 % à un seul attribut, longueur moyenne ≈ 8,4 ; GreConD 8,5 à 20,6 s par pli.
- **Références sur les mêmes 115 attributs :** régression logistique 1,000 ± 0,000, forêt aléatoire 1,000 ± 0,000, Naive Bayes de Bernoulli 0,941 (F1 0,940). Sur mushroom, M3 (0,998) est à 0,002 de la régression logistique et de la forêt aléatoire (1,000), et bat le Naive Bayes (0,940). Observation faite après coup (H7 n'existait pas encore) : M3 serait non inférieur avec une marge de 0,02.
- **Conséquence (règle de DECISIONS.md) :** le meilleur M3 n'est pas nettement sous 0,99 : la phase 3 se fera sur congressional voting.

## 2026-10-28 — Étape 16 : stacking sur congressional voting
- **Fait :** `m3_classifieurs/empilement.py` (`matrice_facteurs`, `empiler`), 3 tests dans `tests/test_empilement.py` ; 5 tests du jeu dans `tests/test_vote.py` ; script `experiences/cv_ensembles_vote.py` (10 plis, 20 s au total).
- **Résultats (34 ou 35 représentants évalués par pli, dont 13,5 républicains ; 68,3 facteurs par pli) :** stacking = régression logistique = forêt aléatoire (F1 macro 0,955) ; M3 seul (best-vote + précision) 0,923 ; Naive Bayes de Bernoulli 0,889 ; règle majoritaire 0,380. M3 : 0,9 % de non-couverts, aucune égalité.
- **D1 :** même moyenne que la régression logistique sur les attributs (0,955), avec des écarts pli par pli. Les facteurs ne prédisent pas mieux, mais restent lisibles (ex. F45 : 142 représentants, 0 % de républicains). Coefficients individuels peu fiables quand les facteurs se recouvrent (F20 : 66 % de républicains, coefficient négatif).
- **H6 (verdict officiel à l'étape 18) :** lecture provisoire à 3 décimales, 7 victoires. Avec 34 ou 35 objets par pli, un représentant ≈ 0,03 d'accuracy. Leçon : un critère pli par pli doit tenir compte de la taille des plis. Le critère n'est pas modifié.

## 2026-10-28 — Étape 17 : bagging du M3 de référence sur congressional voting
- **Fait :** `m3_classifieurs/ensachage.py` (`tirer_sac`, `agreger`, `bagging_m3`), 4 tests dans `tests/test_ensachage.py` ; bagging ajouté à `experiences/cv_ensembles_vote.py` ; proportions de sacs prédisant « républicain » par représentant et non-couverts par sac sauvegardés dans `resultats/`.
- **Coût :** un sac 0,52 s, total prévu 2,2 min pour B = 25 (sous 30 min) : B = 25 conservé ; 8 à 14 s par pli.
- **Résultats (10 plis) :** M3 + bagging F1 macro 0,936 ± 0,049 (accuracy 0,940), contre 0,923 pour M3 seul ; stacking, régression logistique et forêt aléatoire 0,955 ; Naive Bayes 0,889. Lecture provisoire de H5 à 3 décimales : 6 victoires, 2 défaites (plis 1 et 4, dont 0,939 → 0,844), 2 égalités ; verdict officiel à l'étape 18. Non-couverts par sac : 0,28 en moyenne, 1 au maximum.

## 2026-10-28 — Étape 18 : synthèse de la phase 3 (congressional voting, 10 plis, test scellé)
- **Fait :** script `experiences/synthese_vote.py` ; export unique `resultats/vote_synthese_2026-10-28.csv` (tableau final, H5, H6, H7, D1) et `resultats/vote_stacking_facteurs_pli0_2026-10-28.csv` ; `scipy==1.18.1` ajouté à `requirements.txt` (test du signe).
- **Tableau final (F1 macro moyen ± écart-type) :** règle majoritaire 0,380 ; M3 seul (best-vote + précision) 0,923 ± 0,049 ; M3 + bagging (B = 25) 0,936 ± 0,049 ; stacking 0,955 ± 0,025 ; régression logistique 0,955 ± 0,029 ; forêt aléatoire 0,955 ± 0,035 ; Naive Bayes de Bernoulli 0,889 ± 0,055.
- **H5 rejetée :** bagging contre M3 seul, 6 victoires, 2 défaites, 2 égalités (seuil 8) ; test du signe bilatéral p = 0,289 ; écart moyen +0,013.
- **H6 rejetée :** stacking contre M3 seul, 7 victoires, 2 défaites, 1 égalité exacte (pli 1) ; p = 0,180 ; écart moyen +0,032. Avec 34 ou 35 représentants par pli, un représentant ≈ 0,03 : le critère pli par pli est sévère pour de si petits plis (critère non modifié).
- **H7 confirmée pour les deux :** meilleure référence = forêt aléatoire, F1 moyen 0,9552, seuil 0,9352 ; stacking 0,9548 (confirmée nettement) ; bagging 0,9355 (confirmée **à la limite**, 0,0003 au-dessus du seuil).
- **D1 :** stacking contre régression logistique sur les attributs : 3 victoires, 3 défaites, 4 égalités, écart moyen −0,0002 : les facteurs n'apportent rien de plus en tant que représentation, mais restent lisibles (F45 : 142 représentants, 0 % de républicains ; F20 rappelle que les coefficients de facteurs qui se recouvrent ne se lisent pas isolément).
- **Pour l'axe ensembliste :** une combinaison apprise des facteurs (stacking) amène M3 au niveau des meilleures références sans perdre la lisibilité des règles, alors que le bagging ne corrige qu'une partie de l'écart, ce qui est cohérent avec notre interprétation (le bagging réduit la variance, alors que M3 souffre surtout d'un biais), sur un seul jeu. Aucune amélioration n'est significative pli par pli sur des plis de 35 représentants. La suite naturelle est de tester le stacking sur des jeux plus grands, et d'exploiter la proportion de sacs du bagging comme signal d'incertitude pour M5.

## 2026-11-16 — Campagne 1, étape 1 : règles Git et Kaggle
- **Fait :** dans `CLAUDE.md`, règle Git (Claude ne commite plus, ne pousse plus, aucune mention de Claude dans le dépôt), paragraphe GitHub et Kaggle (aucun secret dans le code ni dans un notebook), étape 7 du cycle reformulée en conséquence, campagne 1 ajoutée à « Phase en cours ». Instructions copiées dans `docs/instructions_campagne1.md`.

## 2026-11-16 — Campagne 1, étape 2 : catalogue et copies figées des 19 jeux
- **Fait :** `donnees/catalogue.py` (`figer_jeux` : téléchargement unique du CSV complet et des types depuis OpenML ; `charger_jeu` : lecture hors ligne, colonnes retirées au chargement, manquant = NaN ; `ecrire_catalogue`), `donnees/brutes/` (16 CSV, `variables.csv`, `sources.csv`), `donnees/catalogue.csv`, `donnees/table1_makhalova_trnecka.csv` (recopiée par l'étudiant), 44 tests marqués `lent` dans `tests/test_catalogue.py`, `pytest.ini`. Pima, mushroom et vote : copies existantes.
- **Vérifications :** les 19 tailles correspondent aux instructions ; les 16 copies OpenML redonnent exactement les valeurs de `fetch_openml` (vérification hors dépôt) ; un second téléchargement donne les mêmes octets (SHA-256).
- **Table 1 de Makhalova & Trnecka :** conforme à l'arrondi près pour anneal, breast-w, hepatitis, colic, iris, mushroom, pima, wine ; page-blocks : écart max 0,01 ; nursery : 12 960 objets et 5 classes contre 1 000 et 3 ; led7 non comparé.
- **Signalés :** licence « Public » sur OpenML (pas CC BY 4.0) ; `Train_or_Test` absente de vowel v2 ; anneal : 22 175 valeurs manquantes, tous les objets touchés ; classes rares (anneal 1:8, nursery recommend:2, glass tableware:9, zoo insect:8, reptile:5, amphibian:4) ; numériques à au plus 5 valeurs : heart-statlog (8 variables), balance-scale (les 4).
- **Colonnes retirées :** `animal` (zoo), `Speaker_Number` (vowel), `outcome` (colic). `surgery` (colic) gardée, avec sa limite.

## 2026-11-16 — Campagne 1, étape 3 : plusieurs classes dans M3, le bagging et le stacking
- **Fait :** M1 : `apprendre_binarisation` / `binariser_jeu` (catégorielle ou numérique à au plus 5 valeurs → un attribut par valeur ; interordinale sur les terciles sinon ; manquant sans attribut ; attributs constants retirés et attributs identiques fusionnés sur l'apprentissage, comptés). M3 : `departager` (égalité → classe par défaut si elle est parmi les gagnantes, sinon la première dans l'ordre de `classes`) et `classes_par_frequence`. Bagging : `agreger` et `bagging_m3` pour toutes les classes (`proportions` par classe). Stacking inchangé (régression multinomiale par défaut dans sklearn 1.9). 15 tests ajoutés, dont `tests/test_iris_multiclasse.py` ; les 3 tests existants du bagging n'ont changé que de signature.
- **Vérifications :** suite courante 130 tests, suite `-m lent` 44 tests. Non-régression : `cv_ensembles_vote` relancé, CSV par pli, proportions et non-couverts identiques à ceux du 2026-10-28 (temps exclus).
- **Iris, pli 0 (15 iris évalués) :** 14 attributs, 0 constant, 2 fusions ; 20 facteurs ; M3-AV, M3-BV, bagging (B = 25) et stacking donnent les mêmes prédictions, 14 sur 15 (un versicolor prédit virginica), les 3 classes apparaissent ; ni non-couvert ni égalité.
- **Limite :** la fusion des colonnes identiques sur l'apprentissage est une petite sélection d'attributs. Sur iris, `petalwidth<=0.6` est absorbée par `petallength<=2.633` ; un objet évalué ne verra que le premier critère.

## 2026-11-16 — Campagne 1, étape 4 : hypothèses H8 à H10
- **Fait :** H8 (stacking contre M3-BV), H9 (bagging contre M3-BV), H10 (non-infériorité du stacking face à la forêt aléatoire) et les règles d'analyse (unité = jeu, au moins 15 jeux terminés, Wilcoxon scipy par défaut, Holm sur H8 et H9, bootstrap pour H10, Friedman et Nemenyi descriptifs) écrits dans `DECISIONS.md`, avant toute exécution de la campagne.
- **Ordre des étapes modifié :** 5 (script de campagne), 6 (essai local sur iris, wine, zoo), 6 bis (script d'analyse, testé sur l'essai local et commité avant le lancement), 7 (notebook Kaggle et lancement), 8 (exécution de l'analyse sans modification et tableau final).

## 2026-11-16 — Campagne 1, étape 5 : script de campagne, reprise et plis figés
- **Fait :** `experiences/campagne1.py` (`lancer`, `calculer_pli`, `assembler`) et `experiences/campagne1.yaml` ; `delai_max_s` et `DelaiDepasse` dans GreConD, transmis par le bagging avec le numéro du sac ; `figer_plis_campagne1` et `charger_plis` (vérification du nombre de lignes, des indices et des classes) ; plis figés des 19 jeux dans `donnees/decoupages/campagne1/` ; PyYAML 6.0.3 ajouté à `requirements.txt`. 2 tests ajoutés à `tests/test_grecond.py`, 9 dans `tests/test_campagne1.py` (marqués `lent`).
- **Vérifications :** suite courante 132 tests, suite `-m lent` 53 tests (3 min 25 s). Reprise testée (arrêt après 2 plis, relance : 8 calculés, 2 sautés, fichiers inchangés) ; abandon du jeu, abandon de BAG seul, statuts et traçabilité testés.
- **Signalé :** à la création des plis, sklearn avertit que la plus petite classe a moins de 10 objets pour anneal (8), nursery (2), glass (9) et zoo (4) ; rien n'est changé.
- **Déjà vu, à déclarer :** en démonstration de la commande, iris pli 0 avec les 8 méthodes : MAJ 0,167 de F1 macro ; M3-AV, M3-BV, STACK, RF, NB et BAG 0,933 ; LR 1,000. À l'étape 3, seules les méthodes factorielles avaient été vues sur ce pli.
- **Noté pour l'étape 6 bis :** le script d'analyse signalera tout pli marqué `modifications_non_commitees = True`, et tout écart de commit ou de versions entre les plis.

## 2026-11-18 — Campagne 1, étape 6 : essai local et chronométrage de GreConD
- **Fait :** `experiences/essai_local.yaml` (iris, wine, zoo, mêmes réglages que la campagne, sorties dans `resultats/essai_local/`) ; `experiences/chrono_grecond.py` (GreConD principal du pli 0 de mushroom, nursery, page-blocks, led7, anneal ; estimation × 26 × 10 ; jeu à risque au-delà de 600 s ; vérification du facteur 26 sur l'essai) ; 5 tests lents dans `tests/test_chrono_grecond.py`. Drapeau `modifications_non_commitees` limité aux fichiers suivis (`--untracked-files=no`), test dans `tests/test_trace_git.py`, décision dans `DECISIONS.md`.
- **Vérifications :** suite courante 133 tests, suite `-m lent` 58 tests. Essai : 30 plis sur 30, les 3 jeux `termine`, tous au commit 0191db7 avec `modifications_non_commitees = False`, aucun avertissement de convergence.
- **Essai, F1 macro moyenne sur 10 plis (iris / wine / zoo) :** MAJ 0,167 / 0,190 / 0,102 ; M3-AV 0,901 / 0,939 / 0,495 ; M3-BV 0,910 / 0,912 / 0,547 ; STACK 0,966 / 0,963 / 0,816 ; LR 0,946 / 0,951 / 0,891 ; RF 0,946 / 0,956 / 0,911 ; NB 0,933 / 0,957 / 0,891 ; BAG 0,945 / 0,939 / 0,673. Détail (écarts-types, accuracy, non-couverts, égalités) dans `resultats/essai_local/`.
- **Déjà vu, à déclarer :** ces résultats d'iris, wine et zoo sont connus. Le calcul étant déterministe (plis figés, graine 42), la campagne redonnera exactement ces valeurs. H8 à H10 étaient figées avant (étape 4).
- **zoo, écart entre F1 macro et accuracy de M3 :** M3 ne prédit une classe que si un facteur l'a pour classe majoritaire. Sur les 10 plis, M3-BV n'a qu'une règle pour reptile (5 animaux) et deux pour amphibian (4) : reptile n'est jamais prédit, amphibian une fois et à tort ; mammal absorbe les erreurs (55 prédits pour 41). Limite de M3 sur les classes rares, pas un bug.
- **F1 « réunie » et F1 par pli :** sur zoo, la F1 macro de M3-BV calculée sur les prédictions des 10 plis réunies vaut 0,507, la moyenne des F1 par pli 0,547. Elles diffèrent parce qu'une classe absente d'un pli ne compte pas dans la F1 de ce pli. L'unité pré-inscrite reste la moyenne par pli.
- **Chronométrage (pli 0, commit f8b590e) :** GreConD principal mushroom 35,1 s (118 facteurs), page-blocks 11,1 s (79), anneal 5,6 s (78), nursery 1,0 s (27), led7 1,0 s (26). Aucun jeu à risque (seuil 600 s).
- **Incident :** le premier chronométrage (lancé juste après l'essai) portait le drapeau à cause de `resultats/essai_local/` non suivi ; refait sur un dépôt propre. La première relance a échoué (allocation mémoire d'OpenBLAS refusée, 292 Mo libres sur 8 Go) ; la seconde a abouti. Mêmes nombres de facteurs dans les deux séries, temps 2 à 4 fois plus longs dans la série commitée (machine chargée) : la limite de temps dépend bien de la charge de la machine.
- **Facteur 26 :** facteur observé (pli complet / GreConD principal) de 15 à 45 : iris 45,4 (GreConD très court, coût fixe de RF et LR), wine 23,0, zoo 14,7. Pire cas recalculé avec 45 : mushroom ≈ 4,4 h, page-blocks ≈ 1,4 h, anneal ≈ 42 min, nursery et led7 ≈ 8 min chacun. La campagne devrait tenir en une ou deux sessions Kaggle.
- **Pour l'étape 7 :** jeux dans l'ordre du plus petit au plus grand, mushroom en dernier : une session interrompue laisse la plupart des résultats, la reprise ne recalcule que la fin.

## 2026-11-18 — Campagne 1, étape 6 bis : script d'analyse
- **Fait :** `experiences/analyse_campagne1.py`, commité avant le lancement Kaggle et destiné à être exécuté sans modification à l'étape 8. Il lit un dossier de résultats et produit `rapport.md`, des CSV (`f1_par_jeu`, `rangs`, `jeux_exclus`, `tracabilite`, `hypotheses` si la campagne est concluante, `table3` si la table est fournie) et `diagramme_cd.png`.
- **Contenu :** contrôle de traçabilité (plis marqués `modifications_non_commitees`, écarts de commit ou de versions, machines utilisées), signalé sans exclure de pli ; moyennes par jeu recalculées depuis les plis, refus (`ResultatsIncoherents`) si elles diffèrent du fichier par jeu de plus de 1e-12 ; sélection des jeux `termine`, jeux exclus listés avec leur raison ; au moins 15 jeux, sinon campagne non concluante et résultats descriptifs seuls ; H8 et H9 par Wilcoxon (scipy, mode `auto`) et Holm, verdict « confirmée » si p de Holm < 0,05 et médiane des différences > 0 ; H10 par bootstrap de la moyenne (10 000 tirages, graine 42) contre la marge −0,02 ; Friedman, rangs moyens, Nemenyi (CD) et groupes non distincts, à titre descriptif ; Table 3 de Makhalova et Trnecka (poids précision seulement, indicative), ou mention de son absence. Détails d'implémentation dans `DECISIONS.md` (2026-11-18).
- **Tests :** 12 dans `tests/test_analyse_campagne1.py` (4 dans la suite courante, 8 marqués `lent`). En particulier : 19 différences distinctes et positives donnent p = 2/2¹⁹ (calcul exact) et H8 confirmée ; des différences symétriques (`np.arange(-9, 10) / 100`) donnent une médiane nulle et H8 rejetée ; Holm à la main ; toutes les différences nulles donnent « p non défini, hypothèse rejetée (aucune différence) ». Suite courante 137 tests, suite `-m lent` 66 tests.
- **Versions :** scipy 1.18.1 (déjà fixé) et matplotlib 3.11.2 (ajouté) dans `requirements.txt` ; la version de scipy est écrite dans le rapport.
- **Essai local :** `resultats/essai_local/analyse/`. Campagne non concluante (3 jeux terminés < 15), aucune anomalie, une seule machine (30 plis). Friedman chi2 = 18,17, p = 0,011 ; rangs moyens STACK 2,00, RF 2,17, LR 3,00, NB 3,17, BAG 4,67, M3-BV 6,33, M3-AV 6,67, MAJ 8,00 ; CD = 6,06 avec N = 3, donc un seul groupe : la figure ne sert qu'à vérifier le tracé.
- **Incident :** le premier rapport contenait le chemin absolu du dossier analysé, donc le nom d'utilisateur de la machine. Corrigé (chemin relatif à la racine du dépôt, test ajouté). Les champs de traçabilité des plis (processeur, plateforme) ne contiennent ni le nom d'utilisateur ni le nom de la machine.
- **Ouvert :** la Table 3 (`donnees/table3_makhalova_trnecka.csv`) reste à fournir, de préférence avant le lancement Kaggle.

## 2026-11-18 — Campagne 1, étape 7 : notebook Kaggle et lancement
- **Fait :** `kaggle/campagne1.ipynb` (clone du dépôt public sans jeton, `git checkout` de `COMMIT_ATTENDU`, installation de `requirements.txt` avec arrêt sur écart de version, description de la session, reprise, campagne sous `timeout 11h`, assemblage, archive) ; `experiences/session_kaggle.py` (`decrire`, `reprendre`, `lancer` : le code 124 de `timeout` est un arrêt normal, tout autre code non nul une erreur) ; `experiences/essai_kaggle.yaml` (iris, wine, zoo) ; `campagne1.yaml` réordonné (petits jeux d'abord, mushroom en dernier) ; dépendances séparées (`requirements.txt` pour le calcul, `requirements-dev.txt` pour les tests). Décisions dans `DECISIONS.md` (2026-11-18, étape 7).
- **Tests :** 10 dans `tests/test_session_kaggle.py` (dont 1 lent) ; test de configuration de l'étape 5 ramené aux mêmes jeux sans l'ordre (décision de l'étudiant). Suite courante 148 tests, suite `-m lent` 67 tests.
- **Écart au plan :** les essais A (interruption à 1 min) et B (reprise par Add Input) sur Kaggle n'ont pas été faits, pour gagner du temps ; `essai_kaggle.yaml` n'a pas servi. La campagne a été lancée directement, au commit 9c85570, et s'est terminée en une seule session, sans reprise : l'interruption par `timeout` et la reprise n'ont donc jamais été exercées sur Kaggle (seulement par les tests locaux).
- **Reproductibilité Windows / Kaggle :** vérifiée à part (étape 8, comparaison pli par pli d'iris, wine et zoo entre l'essai local et la campagne).

## 2026-11-19 — Campagne 1, étape 8 : campagne sur Kaggle et analyse
- **Campagne :** une seule session Kaggle, sans reprise (`resultats/campagne1/sessions/20261118T121607.txt`) : commit 9c85570, drapeau `False` sur les 190 plis, plis calculés du 2026-11-18 12:16 au 13:18 ; 4 cœurs (Intel Xeon 2,20 GHz), 32 Go, Linux, Python 3.13.18, versions conformes à `requirements.txt`. GreConD principal le plus long : mushroom, 6,7 s. Les 19 jeux sont `termine` : aucun abandon, aucun `termine_sans_bag`, 1 520 lignes `ok`.
- **Assemblage local :** `--assembler` redonne exactement les mêmes valeurs que les fichiers de Kaggle (`assert_frame_equal` exact) ; seules les fins de ligne diffèrent (CRLF sous Windows, LF sur Kaggle). Les fichiers de Kaggle sont gardés tels quels.
- **Analyse** (`experiences/analyse_campagne1.py`, sans modification) : campagne concluante, 19 jeux retenus, aucune anomalie de traçabilité.
  - **H8 confirmée** (STACK − M3-BV) : 19 victoires sur 19, médiane 0,231, p = 3,8e-6 (calcul exact), p Holm = 7,6e-6.
  - **H9 confirmée** (BAG − M3-BV) : 13 victoires, 2 défaites, 4 égalités (hepatitis, nursery, anneal, page-blocks), médiane 0,015 ; n effectif 15, approximation normale (règle de scipy) ; p = p Holm = 0,0031.
  - **H10 rejetée** (STACK − RF, non-infériorité à −0,02) : moyenne −0,013, intervalle bootstrap à 95 % [−0,033 ; 0,004], borne basse sous la marge ; 8 victoires, 10 défaites, 1 égalité (mushroom).
  - **Descriptif :** Friedman chi2 = 102,7, p = 3,0e-19 ; rangs moyens LR 2,29, STACK 2,37, RF 2,47, NB 3,40, BAG 5,26, M3-BV 6,16, M3-AV 6,34, MAJ 7,71 ; CD = 2,41 ; groupes {LR, STACK, RF, NB}, {NB, BAG}, {BAG, M3-BV, M3-AV}, {M3-BV, M3-AV, MAJ}.
- **Signalé :** M3 a exactement la F1 de MAJ sur plusieurs jeux (M3-AV : breast-cancer, hepatitis, anneal, page-blocks ; M3-BV : hepatitis, page-blocks ; BAG : breast-cancer, hepatitis, page-blocks). Vérification descriptive à faire (classes prédites) ; aucun verdict ne change.
- **Table 3 de Makhalova et Trnecka** (`donnees/table3_makhalova_trnecka.csv`, recopiée du PDF) : « a/b » lu comme apprentissage/test, par déduction de la légende de la Table 2 ; algorithme de factorisation non précisé. Le fichier a d'abord été écrit sans la colonne `valeur` attendue par le script (format de l'étape 6 bis) : le script, non modifié, a échoué ; la colonne `valeur` = `valeur_test` a été ajoutée (signalée dans l'en-tête) et l'analyse relancée sans modification du script.
  - Poids par précision, accuracy, valeur de test de l'article contre notre accuracy moyenne sur 10 plis : mushroom et pima proches de l'article (écarts de −0,028 à +0,006) ; iris et wine au-dessus (+0,09 à +0,19).
  - Causes des écarts non identifiables : binarisation, algorithme de factorisation et couverture non précisés dans l'article ; protocole différent.
  - Sur ces quatre jeux, notre M3 n'est donc pas plus faible que celui de l'article, ce qui écarte l'hypothèse d'une référence affaiblie pour H8. Limite : la comparaison ne couvre que 4 des 19 jeux ; elle ne dit rien des jeux où M3 égale MAJ.
- **Ouvert :** vérifications descriptives (script séparé `experiences/descriptif_campagne1.py`) : classes prédites par M3 et BAG sur les jeux où ils égalent MAJ ; entrées de LR, RF et NB ; comparaison pli par pli d'iris, wine et zoo entre l'essai local (Windows) et la campagne (Kaggle).

## 2026-11-19 — Campagne 1, étape 8 (suite) : vérifications descriptives
- **Fait :** `experiences/descriptif_campagne1.py` (7 tests dans `tests/test_descriptif_campagne1.py`, dont 1 lent) ; sorties dans `resultats/campagne1/descriptif/` (`classes_predites.csv`, `regles_principales.csv`, `controle_m3.csv`, `essai_local_contre_kaggle.csv`). Aucun verdict ne change ; le script d'analyse n'est pas touché. Suite courante 154 tests, suite `-m lent` 68 tests.
- **Reproductibilité Windows / Kaggle :** iris, wine et zoo, 10 plis × 8 méthodes : les 240 F1 macro et les 240 accuracies de l'essai local (Windows, Python 3.12, commit 0191db7) et de la campagne (Kaggle, Linux, Python 3.13, commit 9c85570) sont identiques bit à bit (lecture exacte des `pli_k.csv`).
- **Contrôle du recalcul :** M3-AV et M3-BV recalculés sous Windows (GreConD principal, règles pondérées par la précision) sur breast-cancer, hepatitis, anneal, page-blocks et nursery : accuracy et F1 égales exactement aux `pli_k.csv` de Kaggle sur les 100 lignes.
- **M3 et la classe dominante :** sur hepatitis et page-blocks, M3-AV et M3-BV prédisent la classe dominante pour tous les objets (d'où une F1 égale à celle de MAJ) ; sur breast-cancer et anneal, M3-AV aussi, M3-BV s'en écarte un peu (1 prédiction autre sur 286 pour breast-cancer, 10 % pour anneal). nursery n'égale pas MAJ : son égalité dans H9 est BAG = M3-BV ; very_recom et recommend n'y sont jamais prédites.
- **Part des règles portant la classe dominante** (GreConD principal, moyenne sur 10 plis) supérieure à sa fréquence réelle : hepatitis 0,92 contre 0,79 ; page-blocks 0,98 contre 0,90 ; anneal 0,86 contre 0,76 ; breast-cancer 0,87 contre 0,70 ; nursery fait exception (0,13 contre 0,33).
- **Interprétation (à défendre comme telle) :** la classe d'une règle étant la classe majoritaire de l'extension de son facteur, la classe fréquente l'emporte dans presque toutes les extensions sur un jeu déséquilibré : M3 amplifie le déséquilibre des classes. Même limite que sur zoo (étape 6).
- **Entrées des références :** LR, RF et NB sont entraînés sur `I_app`, la matrice binarisée du pli, entrée du GreConD principal ; STACK seul est entraîné sur la matrice des facteurs (`calculer_pli`). H8 et H10 comparent donc des méthodes qui voient la même information binaire.
- **Limite découverte :** le lecteur par défaut de `pd.read_csv` peut relire un flottant à un ulp près (14/15 relu 0,9333333333333332). `assembler` relit ainsi les `pli_k.csv` : dans `campagne1_par_pli.csv`, 350 F1 et 213 accuracies sur 1 520 s'écartent d'un ulp au plus (1,1e-16) des valeurs calculées ; les `pli_k.csv` sont exacts. Sans effet sur les verdicts (voir `DECISIONS.md`) ; `assembler` et le script d'analyse ne sont pas modifiés.
- **La campagne 1 est close.**

## 2026-11-21 — Campagne 2, étape 1 : pré-inscription
- **Fait :** `docs/instructions_campagne2.md` (instructions de l'étudiant, §4 mis à jour après les décisions de l'étape) ; deux entrées dans `DECISIONS.md` (2026-11-21) : découpage, modèles, score et références, puis hypothèses H11 à H14 et règles d'analyse ; « Phase en cours » de `CLAUDE.md`. Aucun code de calcul.
- **Points soulevés à la lecture, et décisions :**
  - Les classes de l'exemple des 10 personnes dans les instructions diffèrent de `donnees/exemple_10_personnes.csv` (P5, P6, P10) : celles des instructions sont écrites dans le test, le CSV reste intact.
  - Trust score : le code de référence prend le 2e plus proche voisin (vérifié par l'étudiant sur google/TrustScore) ; on suit l'article (plus proche voisin) avec `min_dist = 1e-12` au dénominateur, écart noté.
  - k-NN évidentiel : référence `evclass` (`EkNNinit`) ; γ_q = 1 / distance moyenne entre objets de la classe q dans V ; repli sur toutes les paires de V si moins de 2 objets de la classe ; M = nombre de classes du jeu.
  - Forme générale du score écrite (a, η, κ ; η remplace γ, déjà pris par le k-NN évidentiel).
  - Plus aucun facteur exclu de la signature : les facteurs de S1, S2, S3 sont appris sans étiquette, les classes n'entrent que par V.
  - Ajout de S4 (vote des facteurs pondéré par la précision sur V), descriptive, hors de la famille de Holm ; Friedman sur 7 scores.
  - H12 peut être nulle par construction (D = 1 partout) : part des objets avec D < 1 rapportée ; H13 ne sépare pas représentation et agrégation ; Holm avec m = 8 dans tous les cas ; jeu abandonné si GreConD dépasse 1 200 s ; « déjà connu » complété (F1 de la campagne 1) ; AURC indépendante de l'ordre des ex-aequo ; limite des manquants (imputés par les modèles, sans attribut pour les facteurs) et changement pour Pima (zéros imputés).
- **Vérification :** valeurs attendues de l'exemple (D, r, s, S1 à S4, u' pour les trois objets ; classes et poids des 8 facteurs) recalculées en fractions exactes avec le GreConD du projet, par un script jetable hors du dépôt : identiques au tableau du §4. Les valeurs de la première version des instructions (avec exclusion de F6 et F7) avaient aussi été retrouvées.
- **Ouvert :** à l'étape 5, `session_kaggle.py` et le notebook sont à généraliser par la configuration (ils appellent `experiences.campagne1`).

## 2026-11-21 — Campagne 2, étape 2 : modèles contrôlés
- **Fait :** `decouper_campagne2` et `Decoupage` dans `donnees/catalogue.py` (pli k : test = pli k, V = plis k+1 et k+2 modulo 10, apprentissage = les 7 autres, à partir des plis figés de la campagne 1) ; `modeles_ml/modeles_controles.py` (`creer_pretraitement`, `ajuster_pretraitement`, `creer_modele`, `entrainer_modeles`, `predire`) : un prétraitement commun ajusté sur l'apprentissage (médiane + standardisation, modalité la plus fréquente + one-hot dense), MLP (100 neurones, arrêt précoce) et RF (100 arbres), graine 42. `modeles_ml/modeles_classiques.py` (phases 1 à 3) n'est pas touché. Décisions dans `DECISIONS.md` (2026-11-21, étape 2).
- **Tests :** `tests/test_decoupage_campagne2.py` (5 rapides, 19 lents) et `tests/test_modeles_controles.py` (10 rapides, 2 lents). Entre autres : médiane, moyenne et écart-type appris sur X_app, avec une différence vérifiée dans le test par rapport à X_app ∪ V ; modalités apprises sur X_app seul ; probabilités identiques bit à bit quand V et le test sont remplacés par du bruit (zoo, pli 0) ; déterminisme ; ŷ = classe de probabilité maximale. Suite courante 169 tests, suite `-m lent` 89 tests.
- **Colonnes entièrement manquantes :** le premier test lent a trouvé 8 colonnes d'anneal vides dans au moins un apprentissage (m, marvi, corr, jurofm, s et p dans tous les plis ; bc dans les plis 7 à 9, exptl dans les plis 8 et 9). sklearn les retirait d'office avec un simple avertissement. Arrêt, puis décision de l'étudiant : retrait explicite avant l'ajustement (`colonnes_vides`, rapporté par pli à l'étape 5) ; le test lent vérifie que sklearn n'émet plus jamais cet avertissement.
- **Pli 0 des 19 jeux :** entraînement des deux modèles en 0,4 à 7 s (nursery) ; aucun `ConvergenceWarning` ; l'arrêt précoce arrête le MLP entre 13 et 83 itérations ; de 4 (iris, balance-scale) à 115 (mushroom) variables prétraitées.

## 2026-11-21 — Campagne 2, étape 3 : score structurel
- **Fait :** `m5_confrontation/score_structurel.py` (nouveau paquet M5) : `couverture`, `taux_reconstruction`, `similarites_jaccard`, `preparer_score` (partie facteurs, une fois par pli, commune aux deux modèles), `score_general` (forme E'(a, η, κ)), `calculer_scores` (S1, S2, S3, S4, u', D, r, s). S4 réutilise `construire_regles` de M3 (classe majoritaire de l'extension, précision sur V). Décisions dans `DECISIONS.md` (2026-11-21, étape 3) : η en paramètre (défaut 1), S4 = 1/2 quand Σ_c S_c = 0.
- **Tests :** 8 dans `tests/test_score_structurel.py`. Exemple des 10 personnes (classes des instructions) : intentions, classes et poids des facteurs, D, r, s exacts, S1, u', S2, S3, S4 du tableau à 5e-7 ; propriétés sur iris pli 0 (D = 1 sur l'apprentissage, Jaccard symétrique, r + s = n, bornes, S1 = S2 si D = 1, S1 = 1/2 si D = 0) ; objet sans attribut ; η = 2 calculé à la main (S1 = 0,7) ; étiquettes d'apprentissage et de V sans effet sur D et les similarités ; ŷ absente de V ; cas particuliers de S4 ; ordre de V sans effet. Suite courante 177 tests, suite `-m lent` 89 tests.

## 2026-11-23 — Campagne 2, étape 4 : références
- **Fait :** `m5_confrontation/references.py` : `msp`, `trust_score` (plus proche voisin, `min_dist` = 1e-12 au dénominateur), `gammas_eknn`, `masses_eknn` (forme fermée de la combinaison de Dempster), `eknn_betp`. Décisions et écarts dans `DECISIONS.md` (2026-11-23).
- **Lecture d'evclass 2.0.2** (`EkNNinit.R`, `EkNNval.R`, miroir CRAN) : γ'_k = 1/√(distance moyenne dans la classe) et exp(−γ'²·d²), donc γ_q = 1 / distance moyenne, conforme à la décision de l'étape 1 ; combinaison des voisins un par un par la règle de Dempster, égale à la forme fermée (testé à 1e-12 contre une transcription de la boucle d'`EkNNval`). Écarts notés : référence V, Ω = classes du jeu, BetP, γ non optimisé, replis absents d'evclass, tri stable des voisins.
- **Tests :** 9 dans `tests/test_references.py` : MSP ; trust score en 1D (c' = classe la plus proche autre que ŷ) et doublons ; γ et replis (classe à un objet, distance moyenne nulle) ; k-NN évidentiel à la main (k = 2, M = 2 et M = 3) ; égalité au k-ième voisin ; équivalence avec evclass ; ordre de V sans effet ; propriétés sur iris pli 0. Le test « classes du test sans effet » est reporté à l'étape 5 : aucune fonction de l'étape 4 ne reçoit ces classes. Suite courante 186 tests, suite `-m lent` 89 tests.

## 2026-12-04 — Campagne 2, étape 5 : script de campagne
- **Fait :** `experiences/campagne2.py` (`lire_config`, `lancer`, `calculer_pli`, `assembler`, `main` avec `--config`, `--arreter-apres`, `--assembler`) ; `experiences/campagne2.yaml` (19 jeux, ordre de `campagne1.yaml`, `resultats/campagne2/`) et `experiences/essai_local_c2.yaml` (iris, wine, zoo, `resultats/essai_local_c2/`), tous deux avec `module: experiences.campagne2`. `session_kaggle.py` lit la clé `module` (absente → `experiences.campagne1`) et gagne l'action `assembler` ; notebook renommé `kaggle/campagne.ipynb` (`git mv`), `CONFIG = "experiences/campagne2.yaml"`. Les trois YAML de la campagne 1 ne sont pas modifiés. Décisions dans `DECISIONS.md` (2026-12-04, étape 5).
- **Tests :** `tests/test_campagne2.py` (11 tests, dont 6 lents) : configuration et refus (modèles, graine), relecture exacte des flottants, contenu d'un pli (colonnes, 2 × 15 lignes, D et facteurs identiques pour MLP et RF, bornes), aucune fuite des classes du test (classes du test décalées → toutes les autres colonnes identiques bit à bit), déterminisme, reprise sans recalcul, abandon sur GreConD trop long, assemblage et statuts. `tests/test_session_kaggle.py` : non-régression des trois YAML de la campagne 1 vers `experiences.campagne1`, YAML de la campagne 2 vers `experiences.campagne2`, `resumer_plis` ; `test_notebook_kaggle` adapté (décision de l'étudiant). Suite courante 197 tests, suite `-m lent` 95 tests.

## 2026-12-04 — Campagne 2, étape 6 : essai local (iris, wine, zoo)
- **Première passe** (commit 0761e60, MLP pré-inscrit : `early_stopping=True` et `max_iter=500`), conservée dans `resultats/essai_local_c2_early_stopping/` : 30 plis `termine`, contrôles tous satisfaits. **Défaut du MLP** : sur zoo, plis 1, 3, 4, 7 et 9, arrêt à 12–13 itérations, une seule classe prédite (mammal), MSP 0,18–0,32 (≈ 1/7) ; cause : validation interne d'`early_stopping` d'environ 7 objets. Diagnostic sur l'apprentissage seul : accuracy d'apprentissage du MLP 0,69–0,74 (iris), 0,39–0,85 (zoo), contre 1,000 pour la RF. Aucun avertissement de convergence.
- **Décision de l'étudiant (option b), avant toute AUROC :** `early_stopping=False`. Vérification au pli 0 des 19 jeux (classes prédites, n_iter, MSP ; aucun nombre d'erreurs) : aucune classe unique, mais `max_iter=500` atteint sur 8 jeux (iris, pima, balance-scale, breast-cancer, credit-approval, glass, heart-statlog, vowel). D'où `max_iter=3000` (commit cb3f7cf ; à ce commit, suite courante 197 tests et suite `-m lent` 95 tests, toutes passées). Au pli 0 des 19 jeux : n_iter de 32 (mushroom) à 2052 (pima), aucun avertissement, aucune classe unique (nursery 4 classes prédites sur 5, classe rare : pas un défaut), entraînement des deux modèles en 1,1 à 16,2 s (page-blocks). Détails, critère de défaut, règle si 3000 est atteint et élément de lecture (H11 aussi pour la RF) : `DECISIONS.md` (2026-12-04, étape 6).
- **Seconde passe** (commit cb3f7cf, `modifications_non_commitees` False), `resultats/essai_local_c2/` : 30 plis `termine` ; indices 0..n−1 une fois par modèle ; aucune valeur manquante ; critère de défaut : 0 pli défectueux sur 60 ; n_iter_mlp 485–554 (iris), 264–293 (wine), 296–338 (zoo) ; aucun avertissement de convergence ; aucune colonne vide. Facteurs (inchangés par rapport à la première passe) : iris 14–18 (0–2 à égalité), wine 77–83 (1–6), zoo 31–35 (1–4).
- **Contrôles des formules** (toutes les lignes, tolérance 1e-12) : S1 = 1/2 + D(r−s)/(2(r+s+2)), écart max 1,1e-16 ; u_prime = 1 − D(r+s)/(r+s+2), écart max 0 ; D = 0 (2 lignes) : S1 = 0,5 et u_prime = 1 ; D = 1 (566 lignes) : |S1 − S2| max 0. Bornes : D, S1, S2, u_prime, eknn dans [0, 1], msp dans [1/K, 1], trust ≥ 0 : toutes vraies. Min / max : msp 0,230 / 1,000 ; trust 0,6875 / 3,46e12 (objet confondu avec un objet d'apprentissage de la classe ŷ : d_ŷ = 0, division par `min_dist`) ; eknn 0,033 / 1,000.
- **Nombres d'erreurs — déjà vu (filtre d'inclusion seulement).** Première passe : iris MLP 52 / RF 6, wine MLP 30 / RF 3, zoo MLP 45 / RF 5. Seconde passe : iris MLP 7 / RF 6, wine MLP 3 / RF 3, zoo MLP 5 / RF 5. Aucune AUROC n'a été calculée sur l'essai.
- **Classement des coûts** (objets × attributs binaires de l'apprentissage du pli 0, script jetable hors du dépôt) : il désigne les 5 jeux chronométrés.

  | rang | jeu | n | attributs | n × attributs |
  |---|---|---|---|---|
  | 1 | mushroom | 8124 | 108 | 877 392 |
  | 2 | nursery | 12960 | 27 | 349 920 |
  | 3 | page-blocks | 5473 | 40 | 218 920 |
  | 4 | anneal | 898 | 65 | 58 370 |
  | 5 | led7 | 3200 | 14 | 44 800 |
  | 6 | vowel | 990 | 42 | 41 580 |
  | 7 | credit-approval | 690 | 59 | 40 710 |
  | 8 | colic | 368 | 80 | 29 440 |
  | 9 | pima | 768 | 32 | 24 576 |
  | 10 | breast-w | 699 | 34 | 23 766 |
  | 11 | vote | 435 | 32 | 13 920 |
  | 12 | balance-scale | 625 | 20 | 12 500 |
  | 13 | heart-statlog | 270 | 43 | 11 610 |
  | 14 | breast-cancer | 286 | 40 | 11 440 |
  | 15 | wine | 178 | 52 | 9 256 |
  | 16 | hepatitis | 155 | 50 | 7 750 |
  | 17 | glass | 214 | 32 | 6 848 |
  | 18 | zoo | 101 | 34 | 3 434 |
  | 19 | iris | 150 | 14 | 2 100 |

- **Chronométrage du pli 0 des 5 jeux** (machine locale, 4 cœurs ; un processus par jeu ; MLP de la première passe) :

  | jeu | binarisation | GreConD | modèles | score MLP / RF | références MLP / RF | total du pli | mémoire de pointe |
  |---|---|---|---|---|---|---|---|
  | led7 | 0,08 s | 0,09 s | 0,81 s | 0,05 / 0,09 s | 0,03 / 0,03 s | 1,2 s | 171 Mo |
  | anneal | 0,87 s | 1,99 s | 0,61 s | 0,05 / 0,10 s | 0,01 / 0,01 s | 3,8 s | 167 Mo |
  | page-blocks | 0,08 s | 1,82 s | 1,50 s | 0,21 / 0,25 s | 0,09 / 0,10 s | 4,0 s | 189 Mo |
  | nursery | 0,15 s | 0,37 s | 3,98 s | 1,07 / 0,82 s | 0,60 / 0,64 s | 7,6 s | 280 Mo |
  | mushroom | 1,02 s | 7,31 s | 2,10 s | 0,41 / 0,56 s | 0,94 / 1,21 s | 13,5 s | 213 Mo |

  Aucun GreConD au-delà de 600 s (7,3 s au plus). Processus à vide ≈ 165 Mo. `n_jobs` : RF `None` (1 cœur), `cdist` mono-fil, MLP par OpenBLAS (4 fils) ; Kaggle a aussi 4 cœurs (session de la campagne 1), pas de correction. Repère Kaggle : GreConD sur mushroom 6,7 s au plus en campagne 1 (7 311 objets d'apprentissage). **Majorant :** 190 plis × 13,5 s ≈ 0,71 h, × 3 par prudence ≈ **2,1 h** avec le MLP de la première passe ; avec le MLP corrigé (modèles jusqu'à 16,2 s, pli le plus long ≈ 18,7 s, page-blocks) : 190 × 18,7 s ≈ 1,0 h, × 3 ≈ **3 h**. Sous les 11 h dans les deux cas.
- **Ordre de l'étape 6 bis :** le script d'analyse est testé sur des données synthétiques à réponses connues (au moins 10 jeux avec plus de 30 erreurs, score parfait d'AUROC 1, score aléatoire, cas d'égalité), puis commité ; seulement ensuite, il est lancé sur `resultats/essai_local_c2/` pour vérifier qu'il tourne. Aucune AUROC calculée sur l'essai avant ce commit.
