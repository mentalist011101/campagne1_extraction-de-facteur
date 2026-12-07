# Campagne 2 : analyse (H11 à H14)

Résultats lus dans `resultats/campagne2`.

## Traçabilité

Aucune anomalie.

| processeur | plateforme | nb_plis |
|---|---|---|
| x86_64 | Linux-6.18.55+-x86_64-with-glibc2.39 | 190 |

## Jeux retenus (au moins 30 erreurs et 30 prédictions correctes, 10 plis)

- **MLP** : 10 jeux, concluant. glass, breast-cancer, heart-statlog, pima, colic, credit-approval, vowel, led7, anneal, page-blocks
- **RF** : 12 jeux, concluant. glass, balance-scale, breast-cancer, heart-statlog, pima, colic, credit-approval, vowel, led7, nursery, anneal, page-blocks

Jeux exclus :

| modele | jeu | statut | raison |
|---|---|---|---|
| MLP | iris | termine | 7 erreurs < 30 |
| RF | iris | termine | 6 erreurs < 30 |
| MLP | zoo | termine | 5 erreurs < 30 |
| RF | zoo | termine | 5 erreurs < 30 |
| MLP | wine | termine | 3 erreurs < 30 |
| RF | wine | termine | 3 erreurs < 30 |
| MLP | balance-scale | termine | 11 erreurs < 30 |
| MLP | hepatitis | termine | 26 erreurs < 30 |
| RF | hepatitis | termine | 24 erreurs < 30 |
| MLP | breast-w | termine | 25 erreurs < 30 |
| RF | breast-w | termine | 25 erreurs < 30 |
| MLP | vote | termine | 20 erreurs < 30 |
| RF | vote | termine | 18 erreurs < 30 |
| MLP | nursery | termine | 3 erreurs < 30 |
| MLP | mushroom | termine | 0 erreurs < 30 |
| RF | mushroom | termine | 0 erreurs < 30 |

## Hypothèses (Wilcoxon signé bilatéral, Holm avec m = 8, α = 0.05)

Confirmée si p corrigé < 0,05 et médiane des d > 0. d = AUROC(A) − AUROC(B) par jeu retenu.

| modele | hypothese | comparaison | n_jeux | n_effectifs | W | p_brut | p_holm | mediane_d | moyenne_d | victoires | defaites | egalites | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP | H11 | S1 - msp | 10 | 10 | 17.0000 | 0.3223 | 1.0000 | -0.0144 | -0.0333 | 4 | 6 | 0 | rejetée |
| MLP | H12 | S1 - S2 | 10 | 10 | 19.0000 | 0.4316 | 1.0000 | -7.221e-05 | -0.0003216 | 3 | 7 | 0 | rejetée |
| MLP | H13 | S1 - eknn | 10 | 10 | 13.0000 | 0.1602 | 0.9609 | -0.0079 | -0.0288 | 2 | 8 | 0 | rejetée |
| MLP | H14 | S3 - S1 | 10 | 10 | 22.0000 | 0.6250 | 1.0000 | -0.0049 | -0.0157 | 4 | 6 | 0 | rejetée |
| RF | H11 | S1 - msp | 12 | 12 | 8.0000 | 0.0122 | 0.0977 | -0.0813 | -0.0976 | 2 | 10 | 0 | rejetée |
| RF | H12 | S1 - S2 | 12 | 10 | 19.0000 | 0.4316 | 1.0000 | -8.18e-05 | -0.0008918 | 4 | 6 | 2 | rejetée |
| RF | H13 | S1 - eknn | 12 | 12 | 19.0000 | 0.1294 | 0.9058 | -0.0177 | -0.0413 | 4 | 8 | 0 | rejetée |
| RF | H14 | S3 - S1 | 12 | 12 | 38.0000 | 0.9697 | 1.0000 | 0.0050 | -0.0152 | 8 | 4 | 0 | rejetée |

## AUROC poolée des jeux retenus

**MLP**

| jeu | msp | trust | eknn | S1 | S2 | S3 | S4 | u_prime |
|---|---|---|---|---|---|---|---|---|
| glass | 0.613 | 0.777 | 0.732 | 0.617 | 0.621 | 0.674 | 0.667 | 0.611 |
| breast-cancer | 0.636 | 0.605 | 0.671 | 0.692 | 0.692 | 0.689 | 0.668 | 0.595 |
| heart-statlog | 0.702 | 0.675 | 0.782 | 0.752 | 0.752 | 0.771 | 0.763 | 0.506 |
| pima | 0.689 | 0.648 | 0.745 | 0.741 | 0.741 | 0.717 | 0.728 | 0.549 |
| colic | 0.673 | 0.657 | 0.692 | 0.670 | 0.670 | 0.658 | 0.649 | 0.537 |
| credit-approval | 0.746 | 0.643 | 0.729 | 0.720 | 0.718 | 0.741 | 0.690 | 0.582 |
| vowel | 0.882 | 0.993 | 0.888 | 0.661 | 0.658 | 0.654 | 0.557 | 0.501 |
| led7 | 0.775 | 0.505 | 0.723 | 0.715 | 0.715 | 0.720 | 0.584 | 0.519 |
| anneal | 0.892 | 0.836 | 0.655 | 0.765 | 0.768 | 0.729 | 0.667 | 0.400 |
| page-blocks | 0.917 | 0.876 | 0.865 | 0.859 | 0.859 | 0.683 | 0.676 | 0.645 |

**RF**

| jeu | msp | trust | eknn | S1 | S2 | S3 | S4 | u_prime |
|---|---|---|---|---|---|---|---|---|
| glass | 0.774 | 0.737 | 0.675 | 0.537 | 0.548 | 0.586 | 0.575 | 0.559 |
| balance-scale | 0.916 | 0.879 | 0.954 | 0.941 | 0.941 | 0.900 | 0.936 | 0.507 |
| breast-cancer | 0.643 | 0.564 | 0.669 | 0.688 | 0.688 | 0.694 | 0.658 | 0.589 |
| heart-statlog | 0.716 | 0.640 | 0.746 | 0.709 | 0.710 | 0.738 | 0.713 | 0.509 |
| pima | 0.705 | 0.611 | 0.695 | 0.696 | 0.697 | 0.671 | 0.687 | 0.540 |
| colic | 0.704 | 0.612 | 0.639 | 0.603 | 0.603 | 0.616 | 0.579 | 0.548 |
| credit-approval | 0.771 | 0.595 | 0.640 | 0.651 | 0.646 | 0.668 | 0.618 | 0.582 |
| vowel | 0.915 | 0.995 | 0.856 | 0.591 | 0.600 | 0.601 | 0.548 | 0.515 |
| led7 | 0.765 | 0.501 | 0.722 | 0.722 | 0.722 | 0.725 | 0.586 | 0.514 |
| nursery | 0.982 | 0.525 | 0.888 | 0.774 | 0.774 | 0.778 | 0.512 | 0.481 |
| anneal | 0.856 | 0.681 | 0.627 | 0.725 | 0.719 | 0.685 | 0.660 | 0.396 |
| page-blocks | 0.933 | 0.805 | 0.893 | 0.872 | 0.872 | 0.666 | 0.726 | 0.645 |

## AURC (descriptif) des jeux retenus

**MLP**

| jeu | msp | trust | eknn | S1 | S2 | S3 | S4 | u_prime |
|---|---|---|---|---|---|---|---|---|
| glass | 0.204 | 0.117 | 0.145 | 0.207 | 0.205 | 0.166 | 0.171 | 0.230 |
| breast-cancer | 0.217 | 0.243 | 0.202 | 0.184 | 0.181 | 0.181 | 0.203 | 0.241 |
| heart-statlog | 0.104 | 0.116 | 0.086 | 0.096 | 0.095 | 0.087 | 0.091 | 0.204 |
| pima | 0.176 | 0.201 | 0.143 | 0.134 | 0.134 | 0.157 | 0.147 | 0.251 |
| colic | 0.110 | 0.114 | 0.114 | 0.133 | 0.133 | 0.126 | 0.147 | 0.179 |
| credit-approval | 0.077 | 0.128 | 0.103 | 0.102 | 0.104 | 0.091 | 0.105 | 0.138 |
| vowel | 0.006 | 0.000843 | 0.005 | 0.019 | 0.020 | 0.020 | 0.026 | 0.034 |
| led7 | 0.124 | 0.265 | 0.157 | 0.151 | 0.151 | 0.149 | 0.214 | 0.260 |
| anneal | 0.019 | 0.031 | 0.072 | 0.038 | 0.038 | 0.048 | 0.071 | 0.118 |
| page-blocks | 0.004 | 0.010 | 0.005 | 0.005 | 0.005 | 0.021 | 0.017 | 0.016 |

**RF**

| jeu | msp | trust | eknn | S1 | S2 | S3 | S4 | u_prime |
|---|---|---|---|---|---|---|---|---|
| glass | 0.093 | 0.099 | 0.128 | 0.209 | 0.206 | 0.163 | 0.174 | 0.195 |
| balance-scale | 0.029 | 0.035 | 0.022 | 0.025 | 0.025 | 0.032 | 0.028 | 0.140 |
| breast-cancer | 0.198 | 0.262 | 0.199 | 0.184 | 0.179 | 0.178 | 0.205 | 0.230 |
| heart-statlog | 0.081 | 0.111 | 0.082 | 0.091 | 0.091 | 0.080 | 0.090 | 0.159 |
| pima | 0.127 | 0.177 | 0.130 | 0.119 | 0.119 | 0.140 | 0.129 | 0.206 |
| colic | 0.094 | 0.105 | 0.107 | 0.127 | 0.127 | 0.117 | 0.141 | 0.145 |
| credit-approval | 0.054 | 0.108 | 0.098 | 0.094 | 0.101 | 0.085 | 0.099 | 0.103 |
| vowel | 0.005 | 0.001 | 0.009 | 0.031 | 0.030 | 0.030 | 0.035 | 0.043 |
| led7 | 0.130 | 0.266 | 0.157 | 0.148 | 0.148 | 0.147 | 0.212 | 0.262 |
| nursery | 0.000358 | 0.013 | 0.002 | 0.004 | 0.004 | 0.004 | 0.020 | 0.015 |
| anneal | 0.011 | 0.026 | 0.033 | 0.021 | 0.022 | 0.026 | 0.033 | 0.062 |
| page-blocks | 0.003 | 0.018 | 0.004 | 0.004 | 0.004 | 0.020 | 0.014 | 0.015 |

Les jeux terminés non retenus figurent, à titre descriptif, dans `auroc_aurc_par_jeu.csv`.

## Friedman et rangs moyens des 7 scores (descriptif)

| modele | n_jeux | statistique | p | calcule |
|---|---|---|---|---|
| MLP | 10 | 11.057 | 0.087 | oui |
| RF | 12 | 25.182 | 0.000316 | oui |

| modele | n_jeux | score | rang_moyen | auroc_mediane |
|---|---|---|---|---|
| MLP | 10 | msp | 3.400 | 0.724 |
| MLP | 10 | trust | 4.700 | 0.666 |
| MLP | 10 | eknn | 2.600 | 0.730 |
| MLP | 10 | S1 | 4.100 | 0.718 |
| MLP | 10 | S2 | 3.700 | 0.717 |
| MLP | 10 | S3 | 4.000 | 0.703 |
| MLP | 10 | S4 | 5.500 | 0.668 |
| RF | 12 | msp | 2.000 | 0.773 |
| RF | 12 | trust | 5.417 | 0.626 |
| RF | 12 | eknn | 3.083 | 0.709 |
| RF | 12 | S1 | 4.167 | 0.703 |
| RF | 12 | S2 | 4.000 | 0.703 |
| RF | 12 | S3 | 3.667 | 0.678 |
| RF | 12 | S4 | 5.667 | 0.638 |

## u' (incertitude structurelle)

AUROC et AURC de u' (sens : u' haut signale une erreur) : ajout du 2026-12-04, hors pré-inscription ; les quartiles sont pré-inscrits.

| jeu | modele | erreur | n | q1 | mediane | q3 |
|---|---|---|---|---|---|---|
| iris | MLP | 0 | 143 | 0.185 | 0.216 | 0.238 |
| iris | MLP | 1 | 7 | 0.210 | 0.244 | 0.280 |
| iris | RF | 0 | 144 | 0.185 | 0.216 | 0.239 |
| iris | RF | 1 | 6 | 0.208 | 0.242 | 0.284 |
| zoo | MLP | 0 | 96 | 0.288 | 0.349 | 0.438 |
| zoo | MLP | 1 | 5 | 0.413 | 0.500 | 0.787 |
| zoo | RF | 0 | 96 | 0.288 | 0.349 | 0.438 |
| zoo | RF | 1 | 5 | 0.413 | 0.500 | 0.787 |
| glass | MLP | 0 | 155 | 0.187 | 0.219 | 0.247 |
| glass | MLP | 1 | 59 | 0.209 | 0.239 | 0.293 |
| glass | RF | 0 | 168 | 0.188 | 0.224 | 0.249 |
| glass | RF | 1 | 46 | 0.196 | 0.233 | 0.277 |
| wine | MLP | 0 | 175 | 0.262 | 0.301 | 0.354 |
| wine | MLP | 1 | 3 | 0.361 | 0.379 | 0.380 |
| wine | RF | 0 | 175 | 0.262 | 0.301 | 0.356 |
| wine | RF | 1 | 3 | 0.307 | 0.343 | 0.369 |
| balance-scale | MLP | 0 | 614 | 0.107 | 0.112 | 0.119 |
| balance-scale | MLP | 1 | 11 | 0.110 | 0.114 | 0.118 |
| balance-scale | RF | 0 | 523 | 0.107 | 0.112 | 0.119 |
| balance-scale | RF | 1 | 102 | 0.109 | 0.112 | 0.118 |
| breast-cancer | MLP | 0 | 204 | 0.099 | 0.110 | 0.147 |
| breast-cancer | MLP | 1 | 82 | 0.102 | 0.124 | 0.180 |
| breast-cancer | RF | 0 | 205 | 0.099 | 0.110 | 0.151 |
| breast-cancer | RF | 1 | 81 | 0.104 | 0.121 | 0.167 |
| hepatitis | MLP | 0 | 129 | 0.254 | 0.307 | 0.361 |
| hepatitis | MLP | 1 | 26 | 0.316 | 0.364 | 0.419 |
| hepatitis | RF | 0 | 131 | 0.255 | 0.307 | 0.361 |
| hepatitis | RF | 1 | 24 | 0.319 | 0.364 | 0.449 |
| heart-statlog | MLP | 0 | 216 | 0.159 | 0.175 | 0.201 |
| heart-statlog | MLP | 1 | 54 | 0.155 | 0.181 | 0.207 |
| heart-statlog | RF | 0 | 223 | 0.159 | 0.176 | 0.202 |
| heart-statlog | RF | 1 | 47 | 0.157 | 0.179 | 0.204 |
| pima | MLP | 0 | 549 | 0.060 | 0.066 | 0.075 |
| pima | MLP | 1 | 219 | 0.063 | 0.068 | 0.075 |
| pima | RF | 0 | 589 | 0.060 | 0.067 | 0.075 |
| pima | RF | 1 | 179 | 0.063 | 0.068 | 0.075 |
| breast-w | MLP | 0 | 674 | 0.038 | 0.053 | 0.078 |
| breast-w | MLP | 1 | 25 | 0.086 | 0.092 | 0.124 |
| breast-w | RF | 0 | 674 | 0.038 | 0.053 | 0.078 |
| breast-w | RF | 1 | 25 | 0.086 | 0.097 | 0.115 |
| vote | MLP | 0 | 415 | 0.084 | 0.096 | 0.114 |
| vote | MLP | 1 | 20 | 0.099 | 0.108 | 0.165 |
| vote | RF | 0 | 417 | 0.084 | 0.096 | 0.114 |
| vote | RF | 1 | 18 | 0.100 | 0.110 | 0.163 |
| colic | MLP | 0 | 298 | 0.123 | 0.140 | 0.170 |
| colic | MLP | 1 | 70 | 0.129 | 0.145 | 0.171 |
| colic | RF | 0 | 310 | 0.123 | 0.140 | 0.169 |
| colic | RF | 1 | 58 | 0.131 | 0.147 | 0.174 |
| credit-approval | MLP | 0 | 573 | 0.069 | 0.076 | 0.084 |
| credit-approval | MLP | 1 | 117 | 0.072 | 0.078 | 0.090 |
| credit-approval | RF | 0 | 601 | 0.069 | 0.076 | 0.084 |
| credit-approval | RF | 1 | 89 | 0.072 | 0.078 | 0.090 |
| vowel | MLP | 0 | 956 | 0.052 | 0.057 | 0.062 |
| vowel | MLP | 1 | 34 | 0.052 | 0.056 | 0.062 |
| vowel | RF | 0 | 946 | 0.052 | 0.056 | 0.062 |
| vowel | RF | 1 | 44 | 0.052 | 0.057 | 0.062 |
| led7 | MLP | 0 | 2339 | 0.010 | 0.012 | 0.014 |
| led7 | MLP | 1 | 861 | 0.010 | 0.012 | 0.014 |
| led7 | RF | 0 | 2341 | 0.010 | 0.012 | 0.014 |
| led7 | RF | 1 | 859 | 0.010 | 0.012 | 0.014 |
| nursery | MLP | 0 | 12957 | 0.004 | 0.004 | 0.004 |
| nursery | MLP | 1 | 3 | 0.004 | 0.004 | 0.004 |
| nursery | RF | 0 | 12789 | 0.004 | 0.004 | 0.004 |
| nursery | RF | 1 | 171 | 0.004 | 0.004 | 0.004 |
| anneal | MLP | 0 | 804 | 0.048 | 0.060 | 0.076 |
| anneal | MLP | 1 | 94 | 0.047 | 0.053 | 0.061 |
| anneal | RF | 0 | 853 | 0.048 | 0.059 | 0.076 |
| anneal | RF | 1 | 45 | 0.046 | 0.054 | 0.061 |
| page-blocks | MLP | 0 | 5326 | 0.009 | 0.010 | 0.011 |
| page-blocks | MLP | 1 | 147 | 0.010 | 0.011 | 0.012 |
| page-blocks | RF | 0 | 5332 | 0.009 | 0.010 | 0.011 |
| page-blocks | RF | 1 | 141 | 0.010 | 0.011 | 0.012 |
| mushroom | MLP | 0 | 8124 | 0.007 | 0.009 | 0.010 |
| mushroom | MLP | 1 | 0 |  |  |  |
| mushroom | RF | 0 | 8124 | 0.007 | 0.009 | 0.010 |
| mushroom | RF | 1 | 0 |  |  |  |

## Descriptif par jeu

`plis_defectueux` : une seule classe prédite alors que le test en contient plusieurs ; `avertissements` : plis avec un avertissement de convergence. Aucun jeu n'est exclu pour ces raisons.

| jeu | modele | nb_objets | part_D_inf_1 | part_D_nul | nb_facteurs_moyen | nb_facteurs_min | nb_facteurs_max | nb_facteurs_egalite_moyen | avertissements | n_iter_mlp_max | plis_defectueux |
|---|---|---|---|---|---|---|---|---|---|---|---|
| iris | MLP | 150 | 0.033 | 0.007 | 16.500 | 14 | 18 | 0.500 | 0 | 554 | 0 |
| iris | RF | 150 | 0.033 | 0.007 | 16.500 | 14 | 18 | 0.500 | 0 | 554 | 0 |
| zoo | MLP | 101 | 0.337 | 0.000 | 33.000 | 31 | 35 | 2.900 | 0 | 338 | 0 |
| zoo | RF | 101 | 0.337 | 0.000 | 33.000 | 31 | 35 | 2.900 | 0 | 338 | 0 |
| glass | MLP | 214 | 0.168 | 0.000 | 49.200 | 47 | 52 | 1.600 | 0 | 1778 | 0 |
| glass | RF | 214 | 0.168 | 0.000 | 49.200 | 47 | 52 | 1.600 | 0 | 1778 | 0 |
| wine | MLP | 178 | 0.601 | 0.000 | 79.600 | 77 | 83 | 2.800 | 0 | 293 | 0 |
| wine | RF | 178 | 0.601 | 0.000 | 79.600 | 77 | 83 | 2.800 | 0 | 293 | 0 |
| balance-scale | MLP | 625 | 0.000 | 0.000 | 20.000 | 20 | 20 | 0.100 | 0 | 794 | 0 |
| balance-scale | RF | 625 | 0.000 | 0.000 | 20.000 | 20 | 20 | 0.100 | 0 | 794 | 0 |
| breast-cancer | MLP | 286 | 0.084 | 0.000 | 50.000 | 46 | 53 | 1.900 | 0 | 703 | 0 |
| breast-cancer | RF | 286 | 0.084 | 0.000 | 50.000 | 46 | 53 | 1.900 | 0 | 703 | 0 |
| hepatitis | MLP | 155 | 0.581 | 0.006 | 73.600 | 69 | 79 | 1.600 | 0 | 420 | 0 |
| hepatitis | RF | 155 | 0.581 | 0.006 | 73.600 | 69 | 79 | 1.600 | 0 | 420 | 0 |
| heart-statlog | MLP | 270 | 0.178 | 0.000 | 67.900 | 65 | 76 | 2.400 | 0 | 769 | 0 |
| heart-statlog | RF | 270 | 0.178 | 0.000 | 67.900 | 65 | 76 | 2.400 | 0 | 769 | 0 |
| pima | MLP | 768 | 0.012 | 0.000 | 47.300 | 40 | 52 | 0.600 | 0 | 2454 | 0 |
| pima | RF | 768 | 0.012 | 0.000 | 47.300 | 40 | 52 | 0.600 | 0 | 2454 | 0 |
| breast-w | MLP | 699 | 0.052 | 0.000 | 58.600 | 56 | 60 | 0.400 | 0 | 471 | 0 |
| breast-w | RF | 699 | 0.052 | 0.000 | 58.600 | 56 | 60 | 0.400 | 0 | 471 | 0 |
| vote | MLP | 435 | 0.126 | 0.007 | 67.400 | 63 | 73 | 0.200 | 0 | 528 | 0 |
| vote | RF | 435 | 0.126 | 0.007 | 67.400 | 63 | 73 | 0.200 | 0 | 528 | 0 |
| colic | MLP | 368 | 0.109 | 0.000 | 102.800 | 97 | 111 | 2.700 | 0 | 569 | 0 |
| colic | RF | 368 | 0.109 | 0.000 | 102.800 | 97 | 111 | 2.700 | 0 | 569 | 0 |
| credit-approval | MLP | 690 | 0.077 | 0.000 | 85.000 | 79 | 92 | 2.300 | 0 | 855 | 0 |
| credit-approval | RF | 690 | 0.077 | 0.000 | 85.000 | 79 | 92 | 2.300 | 0 | 855 | 0 |
| vowel | MLP | 990 | 0.029 | 0.000 | 76.500 | 68 | 84 | 5.800 | 0 | 676 | 0 |
| vowel | RF | 990 | 0.029 | 0.000 | 76.500 | 68 | 84 | 5.800 | 0 | 676 | 0 |
| led7 | MLP | 3200 | 0.000625 | 0.000 | 24.100 | 20 | 27 | 0.700 | 0 | 434 | 0 |
| led7 | RF | 3200 | 0.000625 | 0.000 | 24.100 | 20 | 27 | 0.700 | 0 | 434 | 0 |
| nursery | MLP | 12960 | 0.000 | 0.000 | 27.000 | 27 | 27 | 0.000 | 0 | 107 | 0 |
| nursery | RF | 12960 | 0.000 | 0.000 | 27.000 | 27 | 27 | 0.000 | 0 | 107 | 0 |
| anneal | MLP | 898 | 0.047 | 0.000 | 79.800 | 76 | 85 | 0.400 | 0 | 356 | 0 |
| anneal | RF | 898 | 0.047 | 0.000 | 79.800 | 76 | 85 | 0.400 | 0 | 356 | 0 |
| page-blocks | MLP | 5473 | 0.003 | 0.000 | 74.900 | 68 | 84 | 0.100 | 0 | 373 | 0 |
| page-blocks | RF | 5473 | 0.003 | 0.000 | 74.900 | 68 | 84 | 0.100 | 0 | 373 | 0 |
| mushroom | MLP | 8124 | 0.000123 | 0.000 | 121.300 | 118 | 125 | 0.100 | 0 | 33 | 0 |
| mushroom | RF | 8124 | 0.000123 | 0.000 | 121.300 | 118 | 125 | 0.100 | 0 | 33 | 0 |
