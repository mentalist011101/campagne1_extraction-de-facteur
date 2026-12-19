# Analyse exploratoire de la campagne 2 — exploratoire, non pré-inscrit

Diagnostic après le rejet de H11 à H14. Aucune hypothèse n'est testée ici et aucun p n'est calculé : ces résultats ne peuvent ni confirmer ni remplacer l'analyse pré-inscrite (`resultats/campagne2/analyse/`).

**Garde de reproduction :** 190 plis recalculés (binarisation, GreConD) ; pour chaque pli et chaque modèle, nb_facteurs, D et S2 identiques (égalité exacte) à `campagne2_par_objet.csv`. Durée du calcul : 10.9 min.

## a) Chaîne d'ablation (jeux retenus de chaque modèle)

E0 eknn sur le prétraitement (lu) → E1 k-NN évidentiel sur les attributs binaires (euclidienne sur 0/1) → E1b mêmes 10 voisins que E1, Laplace pondéré par le Jaccard des attributs → E2 10 voisins par Jaccard des attributs → E3 10 voisins par Jaccard des signatures → E3g reconnaissance graduée, Jaccard pondéré ; E3 → E4 = S2 (tout V, lu). AUROC poolée, valeur basse = erreur. E3g' n'est pas calculé (JOURNAL.md).

### AUROC médiane par échelon

| modele | nb_jeux | E0 | E1 | E1b | E2 | E3 | E3g | E4 |
|---|---|---|---|---|---|---|---|---|
| MLP | 10 | 0.730 | 0.748 | 0.745 | 0.745 | 0.739 | 0.742 | 0.717 |
| RF | 12 | 0.709 | 0.736 | 0.723 | 0.721 | 0.708 | 0.709 | 0.703 |

### Différences entre échelons voisins (arrivée − départ)

| modele | de | vers | mediane_difference | victoires | defaites | egalites |
|---|---|---|---|---|---|---|
| MLP | E0 | E1 | -0.003 | 4 | 5 | 1 |
| MLP | E1 | E1b | -0.009 | 4 | 6 | 0 |
| MLP | E1b | E2 | 0.000 | 1 | 3 | 6 |
| MLP | E2 | E3 | 0.004 | 6 | 4 | 0 |
| MLP | E3 | E3g | 0.002 | 6 | 4 | 0 |
| MLP | E3 | E4 | -0.021 | 2 | 8 | 0 |
| RF | E0 | E1 | 0.000 | 5 | 5 | 2 |
| RF | E1 | E1b | -0.010 | 4 | 8 | 0 |
| RF | E1b | E2 | 0.000 | 1 | 3 | 8 |
| RF | E2 | E3 | 0.006 | 6 | 4 | 2 |
| RF | E3 | E3g | -4.08e-05 | 4 | 6 | 2 |
| RF | E3 | E4 | -0.017 | 4 | 8 | 0 |

### AUROC par jeu, MLP

| jeu | n | nb_erreurs | E0 | E1 | E1b | E2 | E3 | E3g | E4 |
|---|---|---|---|---|---|---|---|---|---|
| glass | 214 | 59 | 0.732 | 0.724 | 0.613 | 0.613 | 0.664 | 0.620 | 0.621 |
| breast-cancer | 286 | 82 | 0.671 | 0.674 | 0.650 | 0.650 | 0.670 | 0.677 | 0.692 |
| heart-statlog | 270 | 54 | 0.782 | 0.768 | 0.760 | 0.760 | 0.777 | 0.777 | 0.752 |
| pima | 768 | 219 | 0.745 | 0.739 | 0.753 | 0.755 | 0.745 | 0.748 | 0.741 |
| colic | 368 | 70 | 0.692 | 0.694 | 0.736 | 0.729 | 0.732 | 0.741 | 0.670 |
| credit-approval | 690 | 117 | 0.729 | 0.758 | 0.748 | 0.748 | 0.755 | 0.744 | 0.718 |
| vowel | 990 | 34 | 0.888 | 0.829 | 0.692 | 0.692 | 0.677 | 0.693 | 0.658 |
| led7 | 3200 | 861 | 0.723 | 0.723 | 0.743 | 0.743 | 0.722 | 0.722 | 0.715 |
| anneal | 898 | 94 | 0.655 | 0.872 | 0.859 | 0.854 | 0.860 | 0.805 | 0.768 |
| page-blocks | 5473 | 147 | 0.865 | 0.775 | 0.861 | 0.861 | 0.848 | 0.859 | 0.859 |

### AUROC par jeu, RF

| jeu | n | nb_erreurs | E0 | E1 | E1b | E2 | E3 | E3g | E4 |
|---|---|---|---|---|---|---|---|---|---|
| glass | 214 | 46 | 0.675 | 0.636 | 0.526 | 0.526 | 0.560 | 0.551 | 0.548 |
| balance-scale | 625 | 102 | 0.954 | 0.870 | 0.859 | 0.859 | 0.859 | 0.859 | 0.941 |
| breast-cancer | 286 | 81 | 0.669 | 0.672 | 0.646 | 0.646 | 0.665 | 0.681 | 0.688 |
| heart-statlog | 270 | 47 | 0.746 | 0.749 | 0.741 | 0.741 | 0.753 | 0.757 | 0.710 |
| pima | 768 | 179 | 0.695 | 0.690 | 0.704 | 0.702 | 0.694 | 0.695 | 0.697 |
| colic | 368 | 58 | 0.639 | 0.646 | 0.690 | 0.664 | 0.678 | 0.675 | 0.603 |
| credit-approval | 690 | 89 | 0.640 | 0.684 | 0.679 | 0.678 | 0.691 | 0.674 | 0.646 |
| vowel | 990 | 44 | 0.856 | 0.752 | 0.610 | 0.610 | 0.621 | 0.610 | 0.600 |
| led7 | 3200 | 859 | 0.722 | 0.722 | 0.742 | 0.742 | 0.723 | 0.723 | 0.722 |
| nursery | 12960 | 171 | 0.888 | 0.888 | 0.874 | 0.874 | 0.874 | 0.874 | 0.774 |
| anneal | 898 | 45 | 0.627 | 0.842 | 0.806 | 0.809 | 0.799 | 0.748 | 0.719 |
| page-blocks | 5473 | 141 | 0.893 | 0.824 | 0.886 | 0.886 | 0.871 | 0.881 | 0.872 |

## Égalités au 10e voisin

Part des objets de test dont le 10e et le 11e voisin sont à égalité (départagés par l'ordre de V). Jeux au-delà de 30% :

| jeu | voisinage | definition | part |
|---|---|---|---|
| iris | E1_E1b | distance euclidienne sur 0/1 | 0.673 |
| iris | E2 | Jaccard des attributs | 0.673 |
| iris | E3 | Jaccard des signatures | 0.373 |
| zoo | E1_E1b | distance euclidienne sur 0/1 | 0.574 |
| zoo | E2 | Jaccard des attributs | 0.574 |
| zoo | E3 | Jaccard des signatures | 0.406 |
| glass | E1_E1b | distance euclidienne sur 0/1 | 0.860 |
| glass | E2 | Jaccard des attributs | 0.860 |
| glass | E3 | Jaccard des signatures | 0.388 |
| wine | E1_E1b | distance euclidienne sur 0/1 | 0.652 |
| wine | E2 | Jaccard des attributs | 0.652 |
| balance-scale | E1_E1b | distance euclidienne sur 0/1 | 1.000 |
| balance-scale | E2 | Jaccard des attributs | 1.000 |
| balance-scale | E3 | Jaccard des signatures | 1.000 |
| balance-scale | E3g | Jaccard pondéré des reconnaissances graduées | 1.000 |
| breast-cancer | E1_E1b | distance euclidienne sur 0/1 | 0.878 |
| breast-cancer | E2 | Jaccard des attributs | 0.878 |
| breast-cancer | E3 | Jaccard des signatures | 0.521 |
| hepatitis | E1_E1b | distance euclidienne sur 0/1 | 0.748 |
| hepatitis | E2 | Jaccard des attributs | 0.394 |
| heart-statlog | E1_E1b | distance euclidienne sur 0/1 | 0.819 |
| heart-statlog | E2 | Jaccard des attributs | 0.819 |
| heart-statlog | E3 | Jaccard des signatures | 0.326 |
| pima | E1_E1b | distance euclidienne sur 0/1 | 0.885 |
| pima | E2 | Jaccard des attributs | 0.729 |
| pima | E3 | Jaccard des signatures | 0.460 |
| breast-w | E1_E1b | distance euclidienne sur 0/1 | 0.961 |
| breast-w | E2 | Jaccard des attributs | 0.957 |
| breast-w | E3 | Jaccard des signatures | 0.745 |
| breast-w | E3g | Jaccard pondéré des reconnaissances graduées | 0.634 |
| vote | E1_E1b | distance euclidienne sur 0/1 | 0.811 |
| vote | E2 | Jaccard des attributs | 0.703 |
| vote | E3 | Jaccard des signatures | 0.349 |
| colic | E1_E1b | distance euclidienne sur 0/1 | 0.709 |
| credit-approval | E1_E1b | distance euclidienne sur 0/1 | 0.865 |
| credit-approval | E2 | Jaccard des attributs | 0.851 |
| credit-approval | E3 | Jaccard des signatures | 0.338 |
| vowel | E1_E1b | distance euclidienne sur 0/1 | 0.865 |
| vowel | E2 | Jaccard des attributs | 0.865 |
| vowel | E3 | Jaccard des signatures | 0.386 |
| led7 | E1_E1b | distance euclidienne sur 0/1 | 0.984 |
| led7 | E2 | Jaccard des attributs | 0.984 |
| led7 | E3 | Jaccard des signatures | 0.962 |
| led7 | E3g | Jaccard pondéré des reconnaissances graduées | 0.927 |
| nursery | E1_E1b | distance euclidienne sur 0/1 | 0.998 |
| nursery | E2 | Jaccard des attributs | 0.998 |
| nursery | E3 | Jaccard des signatures | 0.998 |
| nursery | E3g | Jaccard pondéré des reconnaissances graduées | 0.998 |
| anneal | E1_E1b | distance euclidienne sur 0/1 | 0.758 |
| anneal | E2 | Jaccard des attributs | 0.609 |
| anneal | E3 | Jaccard des signatures | 0.462 |
| page-blocks | E1_E1b | distance euclidienne sur 0/1 | 0.939 |
| page-blocks | E2 | Jaccard des attributs | 0.939 |
| page-blocks | E3 | Jaccard des signatures | 0.797 |
| page-blocks | E3g | Jaccard pondéré des reconnaissances graduées | 0.724 |
| mushroom | E1_E1b | distance euclidienne sur 0/1 | 0.925 |
| mushroom | E2 | Jaccard des attributs | 0.925 |
| mushroom | E3 | Jaccard des signatures | 0.675 |

| jeu | egalite_10e_E1_E1b | egalite_10e_E2 | egalite_10e_E3 | egalite_10e_E3g |
|---|---|---|---|---|
| iris | 0.673 | 0.673 | 0.373 | 0.180 |
| zoo | 0.574 | 0.574 | 0.406 | 0.139 |
| glass | 0.860 | 0.860 | 0.388 | 0.070 |
| wine | 0.652 | 0.652 | 0.208 | 0.006 |
| balance-scale | 1.000 | 1.000 | 1.000 | 1.000 |
| breast-cancer | 0.878 | 0.878 | 0.521 | 0.073 |
| hepatitis | 0.748 | 0.394 | 0.200 | 0.006 |
| heart-statlog | 0.819 | 0.819 | 0.326 | 0.015 |
| pima | 0.885 | 0.729 | 0.460 | 0.034 |
| breast-w | 0.961 | 0.957 | 0.745 | 0.634 |
| vote | 0.811 | 0.703 | 0.349 | 0.129 |
| colic | 0.709 | 0.266 | 0.196 | 0.003 |
| credit-approval | 0.865 | 0.851 | 0.338 | 0.020 |
| vowel | 0.865 | 0.865 | 0.386 | 0.113 |
| led7 | 0.984 | 0.984 | 0.962 | 0.927 |
| nursery | 0.998 | 0.998 | 0.998 | 0.998 |
| anneal | 0.758 | 0.609 | 0.462 | 0.139 |
| page-blocks | 0.939 | 0.939 | 0.797 | 0.724 |
| mushroom | 0.925 | 0.925 | 0.675 | 0.016 |

## b) Descriptifs par jeu (19 jeux, tous plis)

| jeu | N_x_mediane | N_x_max | poids_10_median | poids_10_non_defini | S1_distinctes_MLP | S1_distinctes_RF | nb_facteurs_moyen | facteur_attributs_median | part_facteurs_1_attribut | part_facteurs_2_attributs | facteur_variables_median | part_facteurs_1_variable | part_D1_par_singletons | part_D1_par_singletons_parmi_D1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| iris | 19.000 | 30 | 0.798 | 1 | 0.620 | 0.620 | 16.500 | 4.000 | 0.024 | 0.121 | 3.000 | 0.085 | 0.000 | 0.000 |
| zoo | 17.000 | 21 | 0.848 | 0 | 0.931 | 0.931 | 33.000 | 6.500 | 0.039 | 0.033 | 6.000 | 0.039 | 0.000 | 0.000 |
| glass | 37.000 | 44 | 0.536 | 0 | 0.967 | 0.967 | 49.200 | 4.000 | 0.030 | 0.112 | 3.000 | 0.098 | 0.000 | 0.000 |
| wine | 33.000 | 36 | 0.603 | 0 | 1.000 | 1.000 | 79.600 | 4.000 | 0.003 | 0.095 | 3.000 | 0.057 | 0.000 | 0.000 |
| balance-scale | 74.000 | 86 | 0.266 | 0 | 0.997 | 0.997 | 20.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| breast-cancer | 56.000 | 58 | 0.328 | 0 | 0.986 | 0.986 | 50.000 | 1.000 | 0.570 | 0.254 | 1.000 | 0.570 | 0.395 | 0.431 |
| hepatitis | 30.000 | 32 | 0.583 | 1 | 1.000 | 1.000 | 73.600 | 4.000 | 0.034 | 0.189 | 3.000 | 0.101 | 0.000 | 0.000 |
| heart-statlog | 52.000 | 54 | 0.382 | 0 | 1.000 | 1.000 | 67.900 | 3.000 | 0.103 | 0.355 | 2.000 | 0.175 | 0.000 | 0.000 |
| pima | 142.000 | 154 | 0.188 | 0 | 0.987 | 0.988 | 47.300 | 3.000 | 0.021 | 0.347 | 2.000 | 0.277 | 0.000 | 0.000 |
| breast-w | 110.000 | 140 | 0.190 | 0 | 0.628 | 0.629 | 58.600 | 4.000 | 0.022 | 0.191 | 2.000 | 0.108 | 0.000 | 0.000 |
| vote | 78.000 | 88 | 0.300 | 3 | 0.933 | 0.933 | 67.400 | 2.000 | 0.131 | 0.528 | 2.000 | 0.131 | 0.000 | 0.000 |
| colic | 73.000 | 74 | 0.275 | 0 | 1.000 | 1.000 | 102.800 | 2.000 | 0.387 | 0.364 | 1.000 | 0.534 | 0.005 | 0.006 |
| credit-approval | 134.000 | 138 | 0.184 | 0 | 0.999 | 0.997 | 85.000 | 3.000 | 0.178 | 0.262 | 2.000 | 0.246 | 0.000 | 0.000 |
| vowel | 193.000 | 198 | 0.157 | 0 | 0.957 | 0.958 | 76.500 | 3.000 | 0.016 | 0.114 | 2.000 | 0.080 | 0.000 | 0.000 |
| led7 | 566.000 | 635 | 0.057 | 0 | 0.209 | 0.209 | 24.100 | 2.000 | 0.158 | 0.598 | 2.000 | 0.158 | 0.000 | 0.000 |
| nursery | 2477.000 | 2512 | 0.013 | 0 | 1.000 | 1.000 | 27.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| anneal | 162.000 | 180 | 0.170 | 0 | 0.947 | 0.948 | 79.800 | 5.000 | 0.028 | 0.089 | 4.000 | 0.054 | 0.000 | 0.000 |
| page-blocks | 959.000 | 1096 | 0.043 | 0 | 0.508 | 0.512 | 74.900 | 5.000 | 0.012 | 0.061 | 4.000 | 0.051 | 0.000 | 0.000 |
| mushroom | 1478.000 | 1623 | 0.031 | 0 | 1.000 | 1.000 | 121.300 | 6.000 | 0.034 | 0.068 | 6.000 | 0.034 | 0.000 | 0.000 |

## c) |x''| dans l'apprentissage (objets g avec x' ⊆ g')

AUROC de |x''| comme détecteur d'erreurs (petite valeur = erreur), par modèle ; vide si aucune erreur.

| jeu | MLP | RF | x_seconde_mediane | part_x_seconde_nul |
|---|---|---|---|---|
| iris | 0.840 | 0.811 | 11.000 | 0.047 |
| zoo | 0.812 | 0.812 | 1.000 | 0.406 |
| glass | 0.599 | 0.626 | 0.000 | 0.640 |
| wine | 0.509 | 0.509 | 0.000 | 0.983 |
| balance-scale | 0.500 | 0.500 | 0.000 | 1.000 |
| breast-cancer | 0.499 | 0.471 | 0.000 | 0.892 |
| hepatitis | 0.535 | 0.510 | 0.000 | 0.942 |
| heart-statlog | 0.514 | 0.513 | 0.000 | 0.978 |
| pima | 0.531 | 0.537 | 0.000 | 0.643 |
| breast-w | 0.776 | 0.770 | 4.000 | 0.262 |
| vote | 0.663 | 0.672 | 0.000 | 0.554 |
| colic | 0.557 | 0.553 | 0.000 | 0.891 |
| credit-approval | 0.485 | 0.488 | 0.000 | 0.965 |
| vowel | 0.662 | 0.655 | 0.000 | 0.551 |
| led7 | 0.602 | 0.600 | 108.000 | 0.008 |
| nursery | 0.500 | 0.500 | 0.000 | 1.000 |
| anneal | 0.482 | 0.461 | 1.000 | 0.411 |
| page-blocks | 0.596 | 0.601 | 13.000 | 0.077 |
| mushroom |  |  | 0.000 | 1.000 |
