"""Campagne 3 : scores S5 et COMB (DECISIONS.md, 2026-12-22)."""

import numpy as np
import pytest

from donnees.exemple import charger_exemple_10_personnes
from experiences.scores_campagne3 import comb, eknn_sur_V, repartition_V, s5, s5_sur_V
from m2_facteurs.grecond import grecond
from m5_confrontation.score_structurel import couverture, similarites_jaccard

CLASSES_EXEMPLE = np.array(["non", "non", "oui", "oui", "non", "oui", "oui", "non", "oui", "oui"])
X1 = ["Elderly", "Male", "Obese"]
X2 = ["Elderly", "Obese"]

# COMB : exemple calculable à la main (plan du 2026-12-22)
A_V = np.array([0.2, 0.5, 0.5, 0.9])
B_V = np.array([0.1, 0.3, 0.6, 0.8])
A_X = np.array([0.5, 1.0, 0.2])
B_X = np.array([0.7, 0.05, 0.3])

# eknn_sur_V : V en 1 dimension, 3 classes dont c absente de V ; γ_a = 3/8, γ_b = 3/10.
# Valeurs : combinaison de Dempster voisin par voisin sur les parties de Ω, en Decimal à 50 chiffres
# (script indépendant, sans la forme fermée de references.masses_eknn).
Z_V = np.array([[0.0], [1.0], [2.0], [4.0], [5.0], [7.0]])
Y_V = np.array(["a", "a", "b", "a", "b", "b"])
Y_PRED_V = np.array(["a", "b", "b", "a", "a", "b"])
EKNN_K2 = [0.67474820377331116, 0.51533986969735098, 0.09116813019503867,
	0.07048771952324465, 0.67474820377331116, 0.51181357410274002]
EKNN_K10 = [0.67526945140999224, 0.50846987776437176, 0.08539727179437669,
	0.07260381516077469, 0.65637839169288180, 0.51206359272239388]


@pytest.fixture(scope="module")
def exemple():
	I, _, attributs, _ = charger_exemple_10_personnes()
	C_V = couverture(grecond(I).facteurs, I)
	return I, attributs, grecond(I).facteurs, C_V


def _objets(attributs, *objets):
	return np.array([[a in objet for a in attributs] for objet in objets])


def test_repartition_a_la_main():
	assert repartition_V(A_V, A_X).tolist() == [1 / 2, 1, 1 / 8]
	assert repartition_V(B_V, B_X).tolist() == [3 / 4, 0, 3 / 8]


def test_comb_a_la_main():
	assert comb(A_V, A_X, B_V, B_X).tolist() == [5 / 8, 1 / 2, 1 / 4]


def test_comb_objet_par_objet():
	for i in range(len(A_X)):
		assert comb(A_V, A_X[[i]], B_V, B_X[[i]])[0] == comb(A_V, A_X, B_V, B_X)[i]


def test_comb_invariante_par_transformation_croissante():
	assert comb(A_V ** 3, A_X ** 3, np.log(B_V), np.log(B_X)).tolist() == comb(A_V, A_X, B_V, B_X).tolist()


def test_comb_d_un_score_avec_lui_meme():
	assert comb(A_V, A_X, A_V, A_X).tolist() == repartition_V(A_V, A_X).tolist()


def test_repartition_refuse_les_nan():
	with pytest.raises(ValueError):
		repartition_V(np.array([0.1, np.nan]), np.array([0.5]))


# (objet, k, S5 en fraction exacte, taille effective) ; k = 3 : script indépendant du complément ; k = 10 = tout V
@pytest.mark.parametrize("objet, k, attendu, k_eff", [
	(X1, 3, 11 / 23, 5), (X2, 3, 1 / 2, 10), (X1, 10, 11 / 23, 10), (X2, 10, 1 / 2, 10)])
def test_s5_sur_l_exemple(exemple, objet, k, attendu, k_eff):
	I, attributs, facteurs, C_V = exemple
	sim = similarites_jaccard(couverture(facteurs, _objets(attributs, objet)), C_V)
	valeurs, tailles = s5(sim, CLASSES_EXEMPLE, np.array(["oui"]), k)
	assert valeurs[0] == pytest.approx(attendu, rel=1e-12)
	assert tailles[0] == k_eff


@pytest.mark.parametrize("k", [3, 10])
def test_s5_sur_V_egal_s5_sans_v(exemple, k):
	"""S5(v) sur V = S5 de v avec V \\ {v} pour référence ; ŷ(v) arbitraire."""
	_, _, _, C_V = exemple
	y_pred_V = np.array(["oui", "non", "non", "oui", "oui", "non", "oui", "oui", "non", "oui"])
	sim_VV = similarites_jaccard(C_V, C_V)
	valeurs, tailles = s5_sur_V(sim_VV, CLASSES_EXEMPLE, y_pred_V, k)
	for v in range(len(C_V)):
		autres = np.arange(len(C_V)) != v
		attendu, taille = s5(sim_VV[[v]][:, autres], CLASSES_EXEMPLE[autres], y_pred_V[[v]], k)
		assert valeurs[v] == pytest.approx(attendu[0], rel=1e-12)
		assert tailles[v] == taille[0]


def test_s5_sur_V_par_blocs():
	generateur = np.random.default_rng(42)
	C_V = generateur.random((50, 8)) < 0.4
	y_V = generateur.choice(["a", "b", "c"], 50)
	y_pred_V = generateur.choice(["a", "b", "c"], 50)
	sim_VV = similarites_jaccard(C_V, C_V)
	entier = s5_sur_V(sim_VV, y_V, y_pred_V, 10)
	for taille_bloc in (1, 7, 50):
		par_blocs = s5_sur_V(sim_VV, y_V, y_pred_V, 10, taille_bloc=taille_bloc)
		assert par_blocs[0].tolist() == entier[0].tolist()
		assert par_blocs[1].tolist() == entier[1].tolist()


@pytest.mark.parametrize("k, attendu", [(2, EKNN_K2), (10, EKNN_K10)])
def test_eknn_sur_V_valeurs_exactes(k, attendu):
	"""k = 2 : v = 2 a v0 et v3 à égalité au 2e voisin, l'ordre de V garde v0 ; k = 10 > |V| − 1 : les 5 autres."""
	valeurs = eknn_sur_V(Z_V, Y_V, Y_PRED_V, ["a", "b", "c"], k)
	assert valeurs == pytest.approx(attendu, rel=1e-12)


def test_eknn_sur_V_par_blocs():
	generateur = np.random.default_rng(42)
	Z = generateur.normal(size=(40, 3))
	y = np.array(["a", "b"] * 20)
	y_pred = generateur.choice(["a", "b"], 40)
	entier = eknn_sur_V(Z, y, y_pred, ["a", "b"])
	for taille_bloc in (1, 9, 40):
		assert eknn_sur_V(Z, y, y_pred, ["a", "b"], taille_bloc=taille_bloc).tolist() == entier.tolist()
