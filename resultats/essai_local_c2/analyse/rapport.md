# Campagne 2 : analyse (H11 à H14)

Résultats lus dans `resultats/essai_local_c2`.

## Traçabilité

Aucune anomalie.

| processeur | plateforme | nb_plis |
|---|---|---|
| Intel64 Family 6 Model 78 Stepping 3, GenuineIntel | Windows-10-10.0.19045-SP0 | 30 |

## Jeux retenus (au moins 30 erreurs et 30 prédictions correctes, 10 plis)

- **MLP** : 0 jeux, non concluant (0 jeux retenus < 10). 
- **RF** : 0 jeux, non concluant (0 jeux retenus < 10). 

Jeux exclus :

| modele | jeu | statut | raison |
|---|---|---|---|
| MLP | iris | termine | 7 erreurs < 30 |
| RF | iris | termine | 6 erreurs < 30 |
| MLP | wine | termine | 3 erreurs < 30 |
| RF | wine | termine | 3 erreurs < 30 |
| MLP | zoo | termine | 5 erreurs < 30 |
| RF | zoo | termine | 5 erreurs < 30 |

## Hypothèses (Wilcoxon signé bilatéral, Holm avec m = 8, α = 0.05)

Confirmée si p corrigé < 0,05 et médiane des d > 0. d = AUROC(A) − AUROC(B) par jeu retenu.

| modele | hypothese | comparaison | n_jeux | n_effectifs | W | p_brut | p_holm | mediane_d | moyenne_d | victoires | defaites | egalites | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP | H11 | S1 - msp | 0 | 0 |  |  |  |  |  | 0 | 0 | 0 | non concluant (0 jeux retenus < 10) |
| MLP | H12 | S1 - S2 | 0 | 0 |  |  |  |  |  | 0 | 0 | 0 | non concluant (0 jeux retenus < 10) |
| MLP | H13 | S1 - eknn | 0 | 0 |  |  |  |  |  | 0 | 0 | 0 | non concluant (0 jeux retenus < 10) |
| MLP | H14 | S3 - S1 | 0 | 0 |  |  |  |  |  | 0 | 0 | 0 | non concluant (0 jeux retenus < 10) |
| RF | H11 | S1 - msp | 0 | 0 |  |  |  |  |  | 0 | 0 | 0 | non concluant (0 jeux retenus < 10) |
| RF | H12 | S1 - S2 | 0 | 0 |  |  |  |  |  | 0 | 0 | 0 | non concluant (0 jeux retenus < 10) |
| RF | H13 | S1 - eknn | 0 | 0 |  |  |  |  |  | 0 | 0 | 0 | non concluant (0 jeux retenus < 10) |
| RF | H14 | S3 - S1 | 0 | 0 |  |  |  |  |  | 0 | 0 | 0 | non concluant (0 jeux retenus < 10) |

## AUROC poolée des jeux retenus

**MLP**

Aucun jeu retenu.

**RF**

Aucun jeu retenu.

## AURC (descriptif) des jeux retenus

**MLP**

Aucun jeu retenu.

**RF**

Aucun jeu retenu.

Les jeux terminés non retenus figurent, à titre descriptif, dans `auroc_aurc_par_jeu.csv`.

## Friedman et rangs moyens des 7 scores (descriptif)

| modele | n_jeux | statistique | p | calcule |
|---|---|---|---|---|
| MLP | 0 |  |  | non calculé (0 jeux retenus) |
| RF | 0 |  |  | non calculé (0 jeux retenus) |

Aucun rang (moins de 2 jeux retenus).

## u' (incertitude structurelle)

AUROC et AURC de u' (sens : u' haut signale une erreur) : ajout du 2026-12-04, hors pré-inscription ; les quartiles sont pré-inscrits.

| jeu | modele | erreur | n | q1 | mediane | q3 |
|---|---|---|---|---|---|---|
| iris | MLP | 0 | 143 | 0.185 | 0.216 | 0.238 |
| iris | MLP | 1 | 7 | 0.210 | 0.244 | 0.280 |
| iris | RF | 0 | 144 | 0.185 | 0.216 | 0.239 |
| iris | RF | 1 | 6 | 0.208 | 0.242 | 0.284 |
| wine | MLP | 0 | 175 | 0.262 | 0.301 | 0.354 |
| wine | MLP | 1 | 3 | 0.361 | 0.379 | 0.380 |
| wine | RF | 0 | 175 | 0.262 | 0.301 | 0.356 |
| wine | RF | 1 | 3 | 0.307 | 0.343 | 0.369 |
| zoo | MLP | 0 | 96 | 0.288 | 0.349 | 0.438 |
| zoo | MLP | 1 | 5 | 0.413 | 0.500 | 0.787 |
| zoo | RF | 0 | 96 | 0.288 | 0.349 | 0.438 |
| zoo | RF | 1 | 5 | 0.413 | 0.500 | 0.787 |

## Descriptif par jeu

`plis_defectueux` : une seule classe prédite alors que le test en contient plusieurs ; `avertissements` : plis avec un avertissement de convergence. Aucun jeu n'est exclu pour ces raisons.

| jeu | modele | nb_objets | part_D_inf_1 | part_D_nul | nb_facteurs_moyen | nb_facteurs_min | nb_facteurs_max | nb_facteurs_egalite_moyen | avertissements | n_iter_mlp_max | plis_defectueux |
|---|---|---|---|---|---|---|---|---|---|---|---|
| iris | MLP | 150 | 0.033 | 0.007 | 16.500 | 14 | 18 | 0.500 | 0 | 554 | 0 |
| iris | RF | 150 | 0.033 | 0.007 | 16.500 | 14 | 18 | 0.500 | 0 | 554 | 0 |
| wine | MLP | 178 | 0.601 | 0.000 | 79.600 | 77 | 83 | 2.800 | 0 | 293 | 0 |
| wine | RF | 178 | 0.601 | 0.000 | 79.600 | 77 | 83 | 2.800 | 0 | 293 | 0 |
| zoo | MLP | 101 | 0.337 | 0.000 | 33.000 | 31 | 35 | 2.900 | 0 | 338 | 0 |
| zoo | RF | 101 | 0.337 | 0.000 | 33.000 | 31 | 35 | 2.900 | 0 | 338 | 0 |
