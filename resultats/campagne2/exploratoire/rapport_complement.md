# Complément exploratoire de la campagne 2 — exploratoire, non pré-inscrit

Demandé par l'étudiant le 2026-12-19, après l'ablation (`rapport.md`). Aucune hypothèse testée, aucun p ; la combinaison (moyenne des rangs poolés de msp et de E3t) est fixée avant tout calcul.

**Garde de reproduction :** 190 plis recalculés ; nb_facteurs, D et S2 identiques à `campagne2_par_objet.csv`, E3 identique à `exploratoire_par_objet.csv`, pour chaque pli et chaque modèle. Durée : 6.3 min.

E3t et E1t : tous les voisins à égalité avec le 10e sont gardés (k effectif variable, indépendant de l'ordre de V). Si moins de 10 objets de V ont une similarité de signature > 0, le 10e voisin de E3t est nul et E3t porte sur tous les voisins positifs, comme E4.

## AUROC médiane (jeux retenus)

| modele | msp | E0 | E1 | E1t | E3 | E3t | E4 | combinaison |
|---|---|---|---|---|---|---|---|---|
| MLP | 0.724 | 0.730 | 0.748 | 0.758 | 0.739 | 0.748 | 0.717 | 0.783 |
| RF | 0.773 | 0.709 | 0.736 | 0.729 | 0.708 | 0.722 | 0.703 | 0.771 |

## Comparaisons appariées (vers − de)

| modele | de | vers | nb_jeux | mediane_difference | victoires | defaites | egalites |
|---|---|---|---|---|---|---|---|
| MLP | msp | E3 | 10 | 0.021 | 6 | 4 | 0 |
| MLP | msp | E3t | 10 | 0.026 | 6 | 4 | 0 |
| MLP | E0 | E3 | 10 | -0.000801 | 4 | 6 | 0 |
| MLP | E0 | E3t | 10 | 0.004 | 6 | 4 | 0 |
| MLP | msp | E1 | 10 | 0.016 | 6 | 4 | 0 |
| MLP | E3 | E3t | 10 | 0.003 | 9 | 1 | 0 |
| MLP | E1 | E1t | 10 | 0.006 | 6 | 4 | 0 |
| MLP | msp | combinaison | 10 | 0.056 | 8 | 2 | 0 |
| MLP | E3t | combinaison | 10 | 0.024 | 10 | 0 | 0 |
| RF | msp | E3 | 12 | -0.057 | 2 | 10 | 0 |
| RF | msp | E3t | 12 | -0.042 | 3 | 9 | 0 |
| RF | E0 | E3 | 12 | -0.003 | 5 | 7 | 0 |
| RF | E0 | E3t | 12 | 0.000687 | 6 | 6 | 0 |
| RF | msp | E1 | 12 | -0.052 | 2 | 10 | 0 |
| RF | E3 | E3t | 12 | 0.000936 | 8 | 4 | 0 |
| RF | E1 | E1t | 12 | 0.008 | 7 | 5 | 0 |
| RF | msp | combinaison | 12 | 0.008 | 7 | 5 | 0 |
| RF | E3t | combinaison | 12 | 0.052 | 12 | 0 | 0 |

## AUROC par jeu, MLP

| jeu | n | nb_erreurs | msp | E0 | E1 | E1t | E3 | E3t | E4 | combinaison |
|---|---|---|---|---|---|---|---|---|---|---|
| glass | 214 | 59 | 0.613 | 0.732 | 0.724 | 0.723 | 0.664 | 0.665 | 0.621 | 0.685 |
| breast-cancer | 286 | 82 | 0.636 | 0.671 | 0.674 | 0.693 | 0.670 | 0.676 | 0.692 | 0.693 |
| heart-statlog | 270 | 54 | 0.702 | 0.782 | 0.768 | 0.775 | 0.777 | 0.777 | 0.752 | 0.790 |
| pima | 768 | 219 | 0.689 | 0.745 | 0.739 | 0.750 | 0.745 | 0.747 | 0.741 | 0.750 |
| colic | 368 | 70 | 0.673 | 0.692 | 0.694 | 0.704 | 0.732 | 0.733 | 0.670 | 0.743 |
| credit-approval | 690 | 117 | 0.746 | 0.729 | 0.758 | 0.767 | 0.755 | 0.759 | 0.718 | 0.801 |
| vowel | 990 | 34 | 0.882 | 0.888 | 0.829 | 0.829 | 0.677 | 0.685 | 0.658 | 0.840 |
| led7 | 3200 | 861 | 0.775 | 0.723 | 0.723 | 0.708 | 0.722 | 0.748 | 0.715 | 0.776 |
| anneal | 898 | 94 | 0.892 | 0.655 | 0.872 | 0.858 | 0.860 | 0.851 | 0.768 | 0.921 |
| page-blocks | 5473 | 147 | 0.917 | 0.865 | 0.775 | 0.779 | 0.848 | 0.859 | 0.859 | 0.912 |

## AUROC par jeu, RF

| jeu | n | nb_erreurs | msp | E0 | E1 | E1t | E3 | E3t | E4 | combinaison |
|---|---|---|---|---|---|---|---|---|---|---|
| glass | 214 | 46 | 0.774 | 0.675 | 0.636 | 0.636 | 0.560 | 0.559 | 0.548 | 0.688 |
| balance-scale | 625 | 102 | 0.916 | 0.954 | 0.870 | 0.928 | 0.859 | 0.926 | 0.941 | 0.960 |
| breast-cancer | 286 | 81 | 0.643 | 0.669 | 0.672 | 0.692 | 0.665 | 0.671 | 0.688 | 0.678 |
| heart-statlog | 270 | 47 | 0.716 | 0.746 | 0.749 | 0.756 | 0.753 | 0.754 | 0.710 | 0.769 |
| pima | 768 | 179 | 0.705 | 0.695 | 0.690 | 0.699 | 0.694 | 0.695 | 0.697 | 0.720 |
| colic | 368 | 58 | 0.704 | 0.639 | 0.646 | 0.658 | 0.678 | 0.681 | 0.603 | 0.726 |
| credit-approval | 690 | 89 | 0.771 | 0.640 | 0.684 | 0.699 | 0.691 | 0.695 | 0.646 | 0.761 |
| vowel | 990 | 44 | 0.915 | 0.856 | 0.752 | 0.750 | 0.621 | 0.619 | 0.600 | 0.833 |
| led7 | 3200 | 859 | 0.765 | 0.722 | 0.722 | 0.708 | 0.723 | 0.749 | 0.722 | 0.773 |
| nursery | 12960 | 171 | 0.982 | 0.888 | 0.888 | 0.861 | 0.874 | 0.863 | 0.774 | 0.941 |
| anneal | 898 | 45 | 0.856 | 0.627 | 0.842 | 0.827 | 0.799 | 0.792 | 0.719 | 0.864 |
| page-blocks | 5473 | 141 | 0.933 | 0.893 | 0.824 | 0.832 | 0.871 | 0.872 | 0.872 | 0.931 |

## Taille effective des voisinages (19 jeux)

| jeu | k_eff_E3t_median | k_eff_E3t_max | k_eff_E3t_positifs_median | part_10e_voisin_nul | k_eff_E1t_median | k_eff_E1t_max |
|---|---|---|---|---|---|---|
| iris | 10.000 | 30 | 10.000 | 0.007 | 11.000 | 24 |
| zoo | 10.000 | 21 | 10.000 | 0.079 | 11.000 | 17 |
| glass | 10.000 | 15 | 10.000 | 0.000 | 13.000 | 23 |
| wine | 10.000 | 12 | 10.000 | 0.000 | 11.000 | 16 |
| balance-scale | 23.000 | 35 | 23.000 | 0.000 | 23.000 | 35 |
| breast-cancer | 11.000 | 16 | 11.000 | 0.000 | 15.000 | 32 |
| hepatitis | 10.000 | 32 | 10.000 | 0.006 | 12.000 | 18 |
| heart-statlog | 10.000 | 14 | 10.000 | 0.000 | 13.000 | 26 |
| pima | 10.000 | 17 | 10.000 | 0.000 | 15.000 | 34 |
| breast-w | 12.000 | 39 | 12.000 | 0.000 | 20.000 | 52 |
| vote | 10.000 | 88 | 10.000 | 0.007 | 12.000 | 35 |
| colic | 10.000 | 14 | 10.000 | 0.000 | 11.000 | 18 |
| credit-approval | 10.000 | 14 | 10.000 | 0.000 | 14.000 | 35 |
| vowel | 10.000 | 16 | 10.000 | 0.000 | 14.000 | 40 |
| led7 | 34.000 | 113 | 34.000 | 0.000 | 39.000 | 136 |
| nursery | 35.000 | 55 | 35.000 | 0.000 | 35.000 | 55 |
| anneal | 10.000 | 17 | 10.000 | 0.000 | 12.000 | 23 |
| page-blocks | 13.000 | 75 | 13.000 | 0.000 | 22.000 | 98 |
| mushroom | 11.000 | 48 | 11.000 | 0.000 | 15.000 | 64 |

## Ventilation de E0 → E1 et de E3 → E4 (jeux retenus ; vide si le jeu n'est pas retenu pour le modèle)

part_variables_seuils : part des variables binarisées par seuils (interordinale, numérique à plus de 5 valeurs), moyenne sur les 10 plis ; les autres sont traitées comme catégorielles par M1.

| jeu | part_variables_seuils | MLP E0 | MLP E1 | MLP E1-E0 | MLP E3 | MLP E4 | MLP E4-E3 | RF E0 | RF E1 | RF E1-E0 | RF E3 | RF E4 | RF E4-E3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| glass | 1.000 | 0.732 | 0.724 | -0.007 | 0.664 | 0.621 | -0.043 | 0.675 | 0.636 | -0.038 | 0.560 | 0.548 | -0.012 |
| balance-scale | 0.000 |  |  |  |  |  |  | 0.954 | 0.870 | -0.084 | 0.859 | 0.941 | 0.082 |
| breast-cancer | 0.000 | 0.671 | 0.674 | 0.003 | 0.670 | 0.692 | 0.022 | 0.669 | 0.672 | 0.003 | 0.665 | 0.688 | 0.023 |
| heart-statlog | 0.385 | 0.782 | 0.768 | -0.014 | 0.777 | 0.752 | -0.024 | 0.746 | 0.749 | 0.003 | 0.753 | 0.710 | -0.044 |
| pima | 1.000 | 0.745 | 0.739 | -0.006 | 0.745 | 0.741 | -0.004 | 0.695 | 0.690 | -0.005 | 0.694 | 0.697 | 0.003 |
| colic | 0.333 | 0.692 | 0.694 | 0.002 | 0.732 | 0.670 | -0.062 | 0.639 | 0.646 | 0.007 | 0.678 | 0.603 | -0.075 |
| credit-approval | 0.400 | 0.729 | 0.758 | 0.029 | 0.755 | 0.718 | -0.037 | 0.640 | 0.684 | 0.044 | 0.691 | 0.646 | -0.044 |
| vowel | 0.909 | 0.888 | 0.829 | -0.058 | 0.677 | 0.658 | -0.018 | 0.856 | 0.752 | -0.104 | 0.621 | 0.600 | -0.021 |
| led7 | 0.000 | 0.723 | 0.723 | 0.000 | 0.722 | 0.715 | -0.007 | 0.722 | 0.722 | 0.000 | 0.723 | 0.722 | -0.000974 |
| nursery | 0.000 |  |  |  |  |  |  | 0.888 | 0.888 | 0.000 | 0.874 | 0.774 | -0.100 |
| anneal | 0.158 | 0.655 | 0.872 | 0.217 | 0.860 | 0.768 | -0.092 | 0.627 | 0.842 | 0.215 | 0.799 | 0.719 | -0.080 |
| page-blocks | 1.000 | 0.865 | 0.775 | -0.090 | 0.848 | 0.859 | 0.011 | 0.893 | 0.824 | -0.070 | 0.871 | 0.872 | 0.000577 |
