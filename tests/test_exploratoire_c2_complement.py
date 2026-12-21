"""Complément exploratoire de la campagne 2 (non pré-inscrit) : E3t, E1t, combinaison par rangs, part de seuils."""

import numpy as np
import pandas as pd
import pytest

from donnees.exemple import charger_exemple_10_personnes
from experiences.exploratoire_c2.complement import combinaison_rangs, differences_appariees, part_variables_seuils
from experiences.exploratoire_c2.voisinages import (
	distances_binaires,
	eknn_betp_masque,
	laplace_masque,
	voisins_avec_egalites,
)
from m1_binarisation.binarisation import apprendre_binarisation
from m2_facteurs.grecond import grecond
from m5_confrontation.references import eknn_betp
from m5_confrontation.score_structurel import couverture, similarites_jaccard

CLASSES_EXEMPLE = np.array(["non", "non", "oui", "oui", "non", "oui", "oui", "non", "oui", "oui"])
X1 = ["Elderly", "Male", "Obese"]
X2 = ["Elderly", "Obese"]


@pytest.fixture(scope="module")
def exemple():
	I, _, attributs, _ = charger_exemple_10_personnes()
	return I, attributs, grecond(I).facteurs


def _objets(attributs, *objets):
	return np.array([[a in objet for a in attributs] for objet in objets])


def test_voisins_avec_egalites():
	sim = np.array([[0.2, 0.5, 0.5, 0.5, 0.1]])
	assert voisins_avec_egalites(-sim, 2).tolist() == [[False, True, True, True, False]]
	assert voisins_avec_egalites(-sim, 4).tolist() == [[True, True, True, True, False]]
	assert voisins_avec_egalites(-sim, 5).all()
	assert voisins_avec_egalites(-sim, 9).all()


# (objet, E3t et k effectif pour k = 3 : fractions exactes, script indépendant ; k effectif de E1t pour k = 3)
@pytest.mark.parametrize("objet, e3t, k_e3t, k_e1t", [(X1, 11 / 23, 5, 9), (X2, 1 / 2, 10, 5)])
def test_e3t_et_e1t_sur_l_exemple(exemple, objet, e3t, k_e3t, k_e1t):
	I, attributs, facteurs = exemple
	I_x = _objets(attributs, objet)
	oui = np.array(["oui"])
	sim = similarites_jaccard(couverture(facteurs, I_x), couverture(facteurs, I))
	masque = voisins_avec_egalites(-sim, 3)
	assert int(masque.sum()) == k_e3t
	assert laplace_masque(sim, masque, CLASSES_EXEMPLE, oui)[0] == pytest.approx(e3t, rel=1e-12)
	distances = distances_binaires(I_x, I)
	masque_e1 = voisins_avec_egalites(distances, 3)
	assert int(masque_e1.sum()) == k_e1t
	e1t = eknn_betp_masque(I.astype(float), CLASSES_EXEMPLE, distances, masque_e1, oui, ["non", "oui"])[0]
	assert e1t == pytest.approx(eknn_betp(I.astype(float), CLASSES_EXEMPLE, I_x.astype(float), oui, ["non", "oui"], k=k_e1t)[0], rel=1e-12)


def test_e1t_egal_eknn_sans_egalite():
	generateur = np.random.default_rng(42)
	Z_V, Z_x = generateur.normal(size=(40, 3)), generateur.normal(size=(7, 3))
	y_V = np.array(["a", "b"] * 20)
	y_pred = np.array(["a", "b", "a", "a", "b", "b", "a"])
	distances = distances_binaires(Z_x, Z_V)
	masque = voisins_avec_egalites(distances, 10)
	assert (masque.sum(axis=1) == 10).all()
	assert eknn_betp_masque(Z_V, y_V, distances, masque, y_pred, ["a", "b"]) == pytest.approx(
		eknn_betp(Z_V, y_V, Z_x, y_pred, ["a", "b"], k=10), rel=1e-12)


def test_combinaison_rangs():
	assert combinaison_rangs(np.array([0.9, 0.8, 0.7]), np.array([0.1, 0.3, 0.2])).tolist() == [2, 2.5, 1.5]
	assert combinaison_rangs(np.array([0.5, 0.5, 0.1]), np.array([1.0, 2.0, 3.0])).tolist() == [1.75, 2.25, 2]


def test_part_variables_seuils():
	X_app = pd.DataFrame({"age": [1.0, 2, 3, 4, 5, 6], "sexe": ["F", "M", "F", "M", "F", "M"], "n": [1.0, 2, 3, 1, 2, 3]})
	binarisation = apprendre_binarisation(X_app, {"age": "numerique", "sexe": "categorielle", "n": "numerique"})
	assert part_variables_seuils(binarisation) == pytest.approx(1 / 3)


def test_differences_appariees():
	table = pd.DataFrame({"jeu": ["j1", "j2", "j3"], "modele": "RF", "retenu": [True, True, False],
		"msp": [0.7, 0.8, 0.9], "E3": [0.75, 0.8, 0.1]})
	d = differences_appariees(table, [("msp", "E3")]).iloc[0]
	assert (d["modele"], d["de"], d["vers"], d["nb_jeux"]) == ("RF", "msp", "E3", 2)
	assert d["mediane_difference"] == pytest.approx(0.025)
	assert (d["victoires"], d["defaites"], d["egalites"]) == (1, 0, 1)
