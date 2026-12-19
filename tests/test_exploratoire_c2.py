"""Analyse exploratoire de la campagne 2 (non pré-inscrite) : échelons E1 à E3g, descriptifs, garde de reproduction."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from donnees.exemple import charger_exemple_10_personnes
from experiences.exploratoire_c2.lancer import ReproductionEchouee, verifier_reproduction
from experiences.exploratoire_c2.voisinages import (
	d1_par_singletons,
	egalite_au_kieme,
	jaccard_pondere,
	laplace_voisins,
	nb_voisins_signature,
	plus_proches,
	plus_similaires,
	poids_k_premiers,
	reconnaissance_graduee,
	taille_voisinage_intension,
	variables_des_attributs,
)
from m1_binarisation.binarisation import apprendre_binarisation
from m2_facteurs.grecond import grecond
from m5_confrontation.references import eknn_betp
from m5_confrontation.score_structurel import calculer_scores, couverture, preparer_score, similarites_jaccard

# Classes des instructions de la campagne 2 (comme tests/test_score_structurel.py)
CLASSES_EXEMPLE = np.array(["non", "non", "oui", "oui", "non", "oui", "oui", "non", "oui", "oui"])
X1 = ["Elderly", "Male", "Obese"]
X2 = ["Elderly", "Obese"]
Y = ["Elderly", "Female", "Obese"]


@pytest.fixture(scope="module")
def exemple():
	I, _, attributs, _ = charger_exemple_10_personnes()
	return I, attributs, grecond(I).facteurs


def _objets(attributs, *objets):
	return np.array([[a in objet for a in attributs] for objet in objets])


def _f(valeur):
	return float(Fraction(valeur))


def test_reconnaissance_graduee_et_jaccard_pondere(exemple):
	I, attributs, facteurs = exemple
	G = reconnaissance_graduee(facteurs, _objets(attributs, X1, Y, X2))
	assert G[0] == pytest.approx([1 / 2, 1 / 2, 0, 1 / 2, 1 / 2, 0, 1 / 3, 1], rel=1e-12)
	assert G[1] == pytest.approx([0, 1, 0, 1 / 2, 1, 1 / 2, 0, 0], rel=1e-12)
	assert G[2] == pytest.approx([0, 1 / 2, 0, 1 / 2, 1 / 2, 0, 0, 0], rel=1e-12)
	J = jaccard_pondere(G, G, taille_bloc=1)
	assert J[0, 1] == pytest.approx(9 / 29, rel=1e-12)
	assert J[2, 1] == pytest.approx(1 / 2, rel=1e-12)
	assert np.array_equal(J, J.T)
	C = couverture(facteurs, _objets(attributs, X1, Y))
	assert similarites_jaccard(C[:1], C[1:])[0, 0] == 0


# (objet, k) : E1b, E2, E3, E3g (fractions exactes, script indépendant), E1 (eknn_betp, déjà testé)
ATTENDUS = [
	(X1, 10, "7/11", "7/11", "11/23", "635681/1078132", 0.834993),
	(X1, 3, "5/8", "5/8", "11/19", "49727/69737", 0.765045),
	(X2, 10, "8/11", "8/11", "1/2", "6175/8751", 0.905279),
	(X2, 3, "13/19", "13/19", "1/2", "17/24", 0.860766),
]


@pytest.mark.parametrize("objet, k, e1b, e2, e3, e3g, e1", ATTENDUS)
def test_echelons_sur_l_exemple(exemple, objet, k, e1b, e2, e3, e3g, e1):
	I, attributs, facteurs = exemple
	I_x = _objets(attributs, objet)
	oui = np.array(["oui"])
	sim2 = similarites_jaccard(I_x, I)
	sim3 = similarites_jaccard(couverture(facteurs, I_x), couverture(facteurs, I))
	sim3g = jaccard_pondere(reconnaissance_graduee(facteurs, I_x), reconnaissance_graduee(facteurs, I))
	assert laplace_voisins(sim2, plus_proches(I_x, I, k), CLASSES_EXEMPLE, oui)[0] == pytest.approx(_f(e1b), rel=1e-12)
	assert laplace_voisins(sim2, plus_similaires(sim2, k), CLASSES_EXEMPLE, oui)[0] == pytest.approx(_f(e2), rel=1e-12)
	assert laplace_voisins(sim3, plus_similaires(sim3, k), CLASSES_EXEMPLE, oui)[0] == pytest.approx(_f(e3), rel=1e-12)
	assert laplace_voisins(sim3g, plus_similaires(sim3g, k), CLASSES_EXEMPLE, oui)[0] == pytest.approx(_f(e3g), rel=1e-12)
	valeur_e1 = eknn_betp(I.astype(float), CLASSES_EXEMPLE, I_x.astype(float), oui, ["non", "oui"], k=k)[0]
	assert valeur_e1 == pytest.approx(e1, abs=5e-7)


def test_voisins_de_e1b_ceux_de_e1_poids_jaccard():
	# x = {a} ; g1 = {a, b, c, d} (Hamming 3, Jaccard 1/4), g2 = {b} (Hamming 2, Jaccard 0) : les deux ordres diffèrent
	I_V = np.array([[1, 1, 1, 1], [0, 1, 0, 0]], dtype=bool)
	I_x = np.array([[1, 0, 0, 0]], dtype=bool)
	y_V = np.array(["c1", "c2"])
	sim = similarites_jaccard(I_x, I_V)
	assert list(plus_proches(I_x, I_V, 1)[0]) == [1]
	assert list(plus_similaires(sim, 1)[0]) == [0]
	assert laplace_voisins(sim, plus_proches(I_x, I_V, 1), y_V, np.array(["c1"]))[0] == 1 / 2
	assert laplace_voisins(sim, plus_similaires(sim, 1), y_V, np.array(["c1"]))[0] == pytest.approx(5 / 9, rel=1e-12)


def test_e3_sur_tout_V_egal_a_S2(exemple):
	I, attributs, facteurs = exemple
	I_x = _objets(attributs, X1, X2, ["Elderly", "Female", "Underweight"], ["Elderly", "Female", "Normal"])
	y_pred = np.array(["oui", "oui", "non", "oui"])
	preparation = preparer_score(facteurs, CLASSES_EXEMPLE, I, CLASSES_EXEMPLE, I_x)
	S2 = calculer_scores(preparation, CLASSES_EXEMPLE, y_pred, CLASSES_EXEMPLE).S2
	E3 = laplace_voisins(preparation.similarites, plus_similaires(preparation.similarites, 10), CLASSES_EXEMPLE, y_pred)
	assert E3 == pytest.approx(S2, rel=1e-12)


def test_egalites_departagees_par_l_ordre_de_V():
	sim = np.array([[0.2, 0.5, 0.5, 0.5, 0.1]])
	assert list(plus_similaires(sim, 2)[0]) == [1, 2]
	assert list(egalite_au_kieme(-sim, 2)) == [True]
	assert list(egalite_au_kieme(-sim, 3)) == [False]
	assert list(egalite_au_kieme(-sim, 5)) == [False]
	I_V = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
	assert list(plus_proches(np.array([[0, 0]], dtype=bool), I_V, 1)[0]) == [0]


def test_descriptifs_du_voisinage(exemple):
	I, attributs, facteurs = exemple
	C_x = couverture(facteurs, _objets(attributs, X1))
	sim = similarites_jaccard(C_x, couverture(facteurs, I))
	assert list(nb_voisins_signature(sim)) == [5]
	assert poids_k_premiers(sim, 3)[0] == pytest.approx(7 / 11, rel=1e-12)
	assert np.isnan(poids_k_premiers(np.zeros((1, 4)), 3)[0])
	assert [int(f.intention.sum()) for f in facteurs] == [2, 2, 1, 2, 2, 2, 3, 1]
	objets = _objets(attributs, ["Male", "Normal"], ["Elderly", "Female", "Underweight"], ["Adult", "Male", "Normal"], [])
	assert list(d1_par_singletons(facteurs, objets)) == [True, False, False, False]
	assert list(taille_voisinage_intension(_objets(attributs, X1, Y, ["Elderly", "Female"], []), I)) == [0, 1, 3, 10]


def test_variables_des_attributs():
	X_app = pd.DataFrame({"age": [1.0, 2, 3, 4, 5, 6], "sexe": ["F", "M", "F", "M", "F", "M"]})
	binarisation = apprendre_binarisation(X_app, {"age": "numerique", "sexe": "categorielle"})
	assert binarisation.noms[:4] == ["age<=2.667", "age<=4.333", "age>2.667", "age>4.333"]
	assert variables_des_attributs(binarisation) == ["age"] * 4 + ["sexe"] * 2


def test_garde_de_reproduction_arrete_sur_ecart():
	stocke = pd.DataFrame({"nb_facteurs": [3, 3], "D": [1.0, 0.5], "S2": [0.75, 0.6]})
	verifier_reproduction("jeu", 0, "MLP", stocke, 3, np.array([1.0, 0.5]), np.array([0.75, 0.6]))
	with pytest.raises(ReproductionEchouee):
		verifier_reproduction("jeu", 0, "MLP", stocke, 4, np.array([1.0, 0.5]), np.array([0.75, 0.6]))
	with pytest.raises(ReproductionEchouee):
		verifier_reproduction("jeu", 0, "MLP", stocke, 3, np.array([1.0, 0.5]), np.array([0.75, 0.6 + 1e-16]))


@pytest.mark.lent
def test_reproduction_iris_pli_0():
	from experiences.exploratoire_c2.lancer import DOSSIER_CAMPAGNE2, calculer_jeu, lire_par_objet
	par_objet = lire_par_objet(DOSSIER_CAMPAGNE2)
	lignes, facteurs = calculer_jeu("iris", par_objet[par_objet["jeu"] == "iris"], plis=[0])
	assert len(lignes) == 2 * 15
	assert set(lignes["modele"]) == {"MLP", "RF"}
	assert len(facteurs) == int(par_objet.query("jeu == 'iris' and pli == 0")["nb_facteurs"].iloc[0])


def test_resume_de_la_chaine_sur_les_jeux_retenus():
	from experiences.exploratoire_c2.lancer import ECHELONS, resumer_chaine
	valeurs = {"j1": 0.60, "j2": 0.70, "j3": 0.80, "j4": 0.10}
	table = pd.DataFrame([
		{"jeu": jeu, "modele": "MLP", "retenu": jeu != "j4", **{e: v for e in ECHELONS}, "E1": v + (0.1 if jeu == "j1" else 0)}
		for jeu, v in valeurs.items()
	])
	medianes, differences = resumer_chaine(table)
	mlp = medianes.set_index("modele").loc["MLP"]
	assert mlp["nb_jeux"] == 3
	assert mlp["E0"] == pytest.approx(0.70)
	assert mlp["E1"] == pytest.approx(0.70)  # médiane de 0,70 ; 0,70 ; 0,80
	d = differences.set_index(["modele", "de", "vers"]).loc[("MLP", "E0", "E1")]
	assert (d["victoires"], d["defaites"], d["egalites"]) == (1, 0, 2)
	assert d["mediane_difference"] == pytest.approx(0.0)
	d = differences.set_index(["modele", "de", "vers"]).loc[("MLP", "E1", "E1b")]
	assert (d["victoires"], d["defaites"], d["egalites"]) == (0, 1, 2)
	assert "p" not in differences.columns
