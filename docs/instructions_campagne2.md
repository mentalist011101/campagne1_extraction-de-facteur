# Campagne 2 : le score d'incertitude structurelle détecte-t-il les erreurs d'un modèle ?

À placer dans `docs/instructions_campagne2.md`. On avance pas à pas : à chaque étape, tu proposes un plan, j'approuve, tu écris les tests puis le code, tu me montres les résultats. Les règles de `CLAUDE.md` (Git, secrets, tests d'abord) restent inchangées.

**Principe de cette campagne : réutiliser, pas reconstruire.** On garde les plis figés, la binarisation, GreConD, le lanceur avec reprise, le notebook Kaggle et le modèle du script d'analyse de la campagne 1. Pas d'essai séparé sur Kaggle : un essai local suffit, puis un seul lancement.

---

## 1. La question

Un modèle déjà entraîné (MLP ou forêt aléatoire) prédit ŷ pour un objet x. Notre score dit si les régularités des données (les facteurs de GreConD) soutiennent cette prédiction. **Est-ce qu'il classe les erreurs du modèle en tête mieux que les méthodes existantes ?**

Tâche évaluée : la **détection d'erreurs** sur des données de même distribution. Le décalage de distribution est hors du périmètre de cette campagne.

## 2. Données et découpage

- Les 19 jeux du catalogue, chargés avec `charger_jeu`, et leurs 10 plis figés (`charger_plis`).
- Pour le pli k (k = 0, …, 9) :
  - **test** = pli k ;
  - **validation V** = plis (k+1) mod 10 et (k+2) mod 10 ;
  - **apprentissage** = les 7 autres plis.
- Ce découpage n'ajoute aucun aléa : les plis sont déjà figés et stratifiés. Chaque objet est testé une seule fois.

## 3. Les deux modèles contrôlés

Entraînés sur l'apprentissage **seulement**, puis figés : le score ne les modifie jamais.

- **Prétraitement** (`ColumnTransformer`, ajusté sur l'apprentissage) :
  - variables numériques : imputation par la médiane, puis `StandardScaler` ;
  - variables catégorielles : imputation par la modalité la plus fréquente, puis `OneHotEncoder(handle_unknown="ignore")` ;
  - types lus dans le catalogue (`variables.csv`), sans la règle « ≤ 5 valeurs » de la binarisation (cette règle ne concerne que M1).
- **MLP** : `MLPClassifier(hidden_layer_sizes=(100,), max_iter=3000, early_stopping=False, random_state=42)`, autres paramètres par défaut ; arrêt sur la perte d'apprentissage. Modifié le 2026-12-04, voir DECISIONS.md (configuration initiale : `max_iter=500, early_stopping=True`).
- **RF** : `RandomForestClassifier(n_estimators=100, random_state=42)`.
- Compter et enregistrer les `ConvergenceWarning`.

## 4. Le score (côté facteurs)

Sur l'apprentissage : binarisation apprise (`apprendre_binarisation`), puis GreConD à 100 % de couverture, sans la classe, avec la limite de temps de la campagne 1. Chaque facteur l a une intention B_l et une extension A_l. Les facteurs sont appris sans aucune étiquette ; dans S1, S2 et S3, les classes n'entrent que par V.

Pour un objet x (attributs binarisés x'), avec ŷ la prédiction du modèle :

- **Reconstruction** (tous les facteurs) : x̂ = réunion des B_l tels que B_l ⊆ x' ; **D(x) = |x̂| / |x'|** (D = 0 si x' est vide).
- **Signature** (tous les facteurs) : S(x) = { l : B_l ⊆ x' }. La même définition s'applique aux objets de V. Aucun facteur n'est exclu : un facteur dont l'extension est partagée entre classes signale une ambiguïté que les voisins doivent pouvoir montrer.
- **Similarité de Jaccard** : s_J(x, g) = |S(x) ∩ S(g)| / |S(x) ∪ S(g)|, et 0 si la réunion est vide.
- **Preuves**, avec les vraies classes y_g des objets de V et l'exposant η :
  - r_η(x) = Σ_{g ∈ V} s_J(x, g)^η · 𝟙[y_g = ŷ]
  - s_η(x) = Σ_{g ∈ V} s_J(x, g)^η · 𝟙[y_g ≠ ŷ]
  - n_η = r_η + s_η

**Forme générale** : E'(a, η, κ) = a + D(x)^κ · (r_η − a · n_η) / (n_η + 2), et u'(x) = 1 − D(x)^κ · n_η / (n_η + 2).

Trois variantes, sans réglage (r, s, n désignent r_1, s_1, n_1) :

| Nom | Paramètres | Formule | Rôle |
|---|---|---|---|
| **S1** (score complet) | a = 1/2, η = κ = 1 | 1/2 + D(x) · (r − s) / (2(n + 2)) | le score proposé |
| **S2** (sans D) | a = 1/2, η = 1, κ = 0 | 1/2 + (r − s) / (2(n + 2)) | ablation : D sert-il ? |
| **S3** (relatif à la fréquence) | E' − a, a = π(ŷ), η = κ = 1 | D(x) · (r − π(ŷ) · n) / (n + 2), avec π(ŷ) = fréquence de ŷ dans l'apprentissage | correction de l'amplification du déséquilibre (campagne 1) |

Enregistrer aussi **u'(x) = 1 − D(x) · n / (n + 2)** (η = κ = 1), D, r et s (descriptif).

**Variante descriptive S4** (vote pondéré des facteurs ; sans hypothèse, hors de la famille de Holm) :

- c_l = classe majoritaire de A_l dans l'apprentissage ; en cas d'égalité, le facteur ne vote pas.
- w_l = précision de la règle B_l → c_l sur V : parmi les objets g de V tels que B_l ⊆ g', la part de classe c_l ; si aucun objet de V n'est couvert, w_l = 0 (le facteur ne vote pas).
- S_c(x) = Σ_l 𝟙[B_l ⊆ x'] · 𝟙[c_l = c] · w_l ; **S4 = S_ŷ / Σ_c S_c**, et S4 = 1/2 si aucun facteur ne vote.

### Test obligatoire sur l'exemple des 10 personnes

Attributs : Adult, Elderly, Male, Female, Underweight, Normal, Overweight, Obese.

| Objet | Attributs | Classe |
|---|---|---|
| P1 | Adult, Male, Normal | non |
| P2 | Adult, Female, Normal | non |
| P3 | Elderly, Female, Normal | oui |
| P4 | Adult, Male, Overweight | oui |
| P5 | Adult, Male, Overweight | non |
| P6 | Elderly, Male, Underweight | oui |
| P7 | Adult, Female, Obese | oui |
| P8 | Adult, Male, Normal | non |
| P9 | Elderly, Female, Obese | oui |
| P10 | Elderly, Female, Underweight | oui |

GreConD (sans la classe) doit donner, dans cet ordre : F1 {Adult, Male}, F2 {Elderly, Female}, F3 {Normal}, F4 {Elderly, Underweight}, F5 {Female, Obese}, F6 {Adult, Female}, F7 {Adult, Male, Overweight}, F8 {Male}. Tous entrent dans la signature. Pour S4 : F1 non 0,75 ; F2 oui 1 ; F3 non 0,75 ; F4 oui 1 ; F5 oui 1 ; F6 et F7 à égalité, sans vote ; F8 non 0,6. Avec V = apprentissage = les 10 personnes et ŷ = oui, π(oui) = 0,6 :

| x' | D | r | s | S1 = E' | u' | S2 | S3 | S4 |
|---|---|---|---|---|---|---|---|---|
| {Elderly, Male, Obese} | 1/3 | 5/6 | 1 | 0,492754 | 0,840580 | 0,478261 | −0,023188 | 0 |
| {Elderly, Female, Underweight} | 1 | 2 | 0 | 0,75 | 0,5 | 0,75 | 0,2 | 1 |
| {Elderly, Female, Normal} | 1 | 5/3 | 5/6 | 0,592593 | 0,444444 | 0,592593 | 0,037037 | 0,571429 |

## 5. Les références

Toutes calculées sur les variables prétraitées du §3 (distance euclidienne).

- **MSP** : la probabilité maximale donnée par le modèle (`predict_proba`).
- **Trust score** (Jiang et al., 2018) : TS(x) = d(x, H_c') / d(x, H_ŷ), où H_c est l'ensemble des objets d'apprentissage de classe c, d(x, H) la distance au plus proche, et c' la classe la plus proche autre que ŷ. Sans filtrage de densité (α = 0), ce qui correspond aux réglages par défaut du code de référence (github.com/google/trustscore) : **à vérifier** dans ce code avant d'implémenter.
- **k-NN évidentiel** (Denœux, 1995), sur **V** (le même ensemble de référence que notre score, pour n'isoler que l'effet de la représentation) : pour les k = 10 plus proches voisins i de x dans V, s_i = α · exp(−γ_{y_i} · d_i²), avec α = 0,95 et γ_q = 1 / (moyenne des carrés des distances entre objets de classe q dans V). Par classe q : m_q = 1 − Π_{i : y_i = q} (1 − s_i). Combinaison : m({q}) ∝ m_q · Π_{r ≠ q} (1 − m_r), m(Ω) ∝ Π_r (1 − m_r), normalisées pour sommer à 1. Score de détection : BetP(ŷ) = m({ŷ}) + m(Ω) / M (M = nombre de classes). **Vérifie ces formules et paramètres dans l'article** avant d'implémenter ; s'il diffère, suis l'article et note l'écart dans `DECISIONS.md`.

Chaque référence a un test sur un petit exemple calculé à la main.

## 6. Sorties

Une ligne **par objet de test et par modèle** dans `resultats/campagne2/<jeu>/pli_<k>.csv` : jeu, pli, modèle, indice, y, ŷ, erreur (0/1), msp, trust, eknn, S1, S2, S3, S4, u', D, r, s ; plus les colonnes du pli (n_app, n_val, n_test, nb_attributs, nb_facteurs, nb_facteurs_egalite (sans vote dans S4), temps, avertissements de convergence) et la traçabilité de la campagne 1 (commit, drapeau, versions, plateforme). Écriture atomique et reprise comme en campagne 1.

## 7. Analyse et hypothèses (pré-inscrites, étape 1)

- **Unité** : par jeu et par modèle, l'**AUROC poolée** sur les 10 plis (chaque objet est testé une fois) de la détection d'erreurs, avec le score orienté pour que « faible soutien = erreur » : `roc_auc_score(erreur, −score)`. Le poolage évite les plis sans erreur, où l'AUROC n'est pas définie (limite notée : les scores de plis différents sont mélangés).
- **Jeux retenus, par modèle** : au moins 30 erreurs **et** au moins 30 prédictions correctes sur les 10 plis réunis. Même ensemble pour tous les tests d'un même modèle. Si moins de 10 jeux sont retenus pour un modèle, la campagne est non concluante pour ce modèle (descriptif seulement).
- **Hypothèses**, pour chaque modèle (MLP, RF), d = AUROC(A) − AUROC(B) par jeu :
  - **H11** : S1 > MSP
  - **H12** : S1 > S2 (D(x) est utile)
  - **H13** : S1 > k-NN évidentiel (la proximité par les facteurs apporte quelque chose)
  - **H14** : S3 > S1 (la correction par la fréquence de ŷ est utile)
- **Test** : Wilcoxon signé bilatéral (scipy, réglages par défaut) ; **Holm sur les 8 tests** (4 hypothèses × 2 modèles) ; confirmée si p_Holm < 0,05 et médiane(d) > 0.
- **Descriptif** : AURC (aire sous la courbe risque-couverture), AUROC et AURC de S4, Friedman et rangs moyens sur les 7 scores par modèle, distribution de u' pour les erreurs et pour les prédictions correctes.
- **Déjà connu au moment de la pré-inscription** : aucun résultat de détection. Les valeurs du §4 sont des valeurs de test d'un exemple jouet, pas des résultats.

## 8. Étapes

1. **Pré-inscription** : écrire le §7 dans `DECISIONS.md` (et les choix des §2 à §5). Commit avant tout code de calcul.
2. **Modèles** (§3) : prétraitement, MLP, RF ; tests (pas de fuite de V ni du test dans l'ajustement).
3. **Score** (§4) : module dédié, tests sur l'exemple des 10 personnes avec les valeurs du tableau.
4. **Références** (§5) : MSP, trust score, k-NN évidentiel ; vérification des formules dans les sources ; tests.
5. **Script de campagne** : `experiences/campagne2.py` et `campagne2.yaml`, en réutilisant le lanceur de la campagne 1 (reprise, limite de temps, traçabilité). Ordre des jeux : du plus petit au plus grand.
6. **Essai local** sur iris, wine et zoo, dans `resultats/essai_local_c2/`, avec les temps par pli.
6 bis. **Script d'analyse** `experiences/analyse_campagne2.py`, testé sur l'essai local (qui doit conclure « non concluant ») et sur des données synthétiques, puis commité **avant** le lancement.
7. **Kaggle** : le même notebook, avec `CONFIG = "experiences/campagne2.yaml"` et le nouveau `COMMIT_ATTENDU`. Un seul lancement.
8. **Analyse** sans modification du script, puis rapport.

## 9. Limites connues, à noter dès maintenant

- Le « modèle de deep learning » est un MLP sur données tabulaires : c'est une première validation, pas encore le cas des images.
- AUROC poolée sur 10 plis : scores de modèles de plis différents mélangés.
- η = κ = 1 et taux de base a = 1/2 fixés sans réglage : les variantes réglées viendront plus tard.
- Certains jeux seront exclus faute d'erreurs (probablement mushroom, iris, wine).
