"""Campagne 2, étape 3 : score structurel (S1, S2, S3, S4, u'), docs/instructions_campagne2.md §4."""

import numpy as np
import pytest

from donnees.catalogue import charger_jeu, charger_plis, decouper_campagne2, lire_variables
from donnees.exemple import charger_exemple_10_personnes
from m1_binarisation.binarisation import apprendre_binarisation, binariser_jeu
from m2_facteurs.fca import Concept
from m2_facteurs.grecond import grecond
from m5_confrontation.score_structurel import (
	calculer_scores,
	couverture,
	preparer_score,
	score_general,
	similarites_jaccard,
)

# Classes des instructions de la campagne 2 (différentes de donnees/exemple_10_personnes.csv : P5, P6, P10)
CLASSES_EXEMPLE = np.array(["non", "non", "oui", "oui", "non", "oui", "oui", "non", "oui", "oui"])
OBJETS_EXEMPLE = [["Elderly", "Male", "Obese"], ["Elderly", "Female", "Underweight"], ["Elderly", "Female", "Normal"]]


@pytest.fixture(scope="module")
def exemple():
	I, _, attributs, _ = charger_exemple_10_personnes()
	facteurs = grecond(I).facteurs
	X = np.array([[a in objet for a in attributs] for objet in OBJETS_EXEMPLE])
	return I, attributs, facteurs, X


@pytest.fixture(scope="module")
def iris():
	X, y = charger_jeu("iris")
	types = lire_variables("iris").set_index("variable")["type"].to_dict()
	d = decouper_campagne2(charger_plis("iris", y))[0]
	binarisation = apprendre_binarisation(X.iloc[d.apprentissage], types)
	I = {nom: binariser_jeu(X.iloc[indices], binarisation)
		for nom, indices in [("app", d.apprentissage), ("V", d.validation), ("test", d.test)]}
	y_parties = {nom: y.iloc[indices].to_numpy()
		for nom, indices in [("app", d.apprentissage), ("V", d.validation), ("test", d.test)]}
	return grecond(I["app"]).facteurs, I, y_parties


def test_exemple_des_10_personnes(exemple):
	I, attributs, facteurs, X = exemple
	assert [{a for a, b in zip(attributs, f.intention) if b} for f in facteurs] == [
		{"Adult", "Male"}, {"Elderly", "Female"}, {"Normal"}, {"Elderly", "Underweight"},
		{"Female", "Obese"}, {"Adult", "Female"}, {"Adult", "Male", "Overweight"}, {"Male"},
	]
	preparation = preparer_score(facteurs, CLASSES_EXEMPLE, I, CLASSES_EXEMPLE, X)
	assert [(r.numero_facteur, r.classe, r.poids) for r in preparation.regles] == [
		(1, "non", 0.75), (2, "oui", 1.0), (3, "non", 0.75), (4, "oui", 1.0), (5, "oui", 1.0), (8, "non", 0.6),
	]
	assert preparation.nb_facteurs_egalite == 2
	scores = calculer_scores(preparation, CLASSES_EXEMPLE, np.array(["oui"] * 3), CLASSES_EXEMPLE)
	assert scores.D == pytest.approx([1 / 3, 1, 1], rel=1e-12)
	assert scores.r == pytest.approx([5 / 6, 2, 5 / 3], rel=1e-12)
	assert scores.s == pytest.approx([1, 0, 5 / 6], rel=1e-12)
	assert scores.S1 == pytest.approx([0.492754, 0.75, 0.592593], abs=5e-7)
	assert scores.u == pytest.approx([0.840580, 0.5, 0.444444], abs=5e-7)
	assert scores.S2 == pytest.approx([0.478261, 0.75, 0.592593], abs=5e-7)
	assert scores.S3 == pytest.approx([-0.023188, 0.2, 0.037037], abs=5e-7)
	assert scores.S4 == pytest.approx([0, 1, 0.571429], abs=5e-7)


def test_proprietes_sur_iris(iris):
	facteurs, I, y = iris
	sur_app = preparer_score(facteurs, y["app"], I["V"], y["V"], I["app"])
	assert (sur_app.D == 1).all()
	preparation = preparer_score(facteurs, y["app"], I["V"], y["V"], I["test"])
	assert ((preparation.D >= 0) & (preparation.D <= 1)).all()
	C_V = couverture(facteurs, I["V"])
	J = similarites_jaccard(C_V, C_V)
	assert np.array_equal(J, J.T)
	assert ((J >= 0) & (J <= 1)).all()
	assert (np.diag(J)[C_V.any(axis=1)] == 1).all()
	for y_pred in (y["test"], np.roll(y["test"], 1)):
		scores = calculer_scores(preparation, y["V"], y_pred, y["app"])
		n = scores.r + scores.s
		assert n == pytest.approx(preparation.similarites.sum(axis=1), rel=1e-12)
		for valeurs in (scores.S1, scores.S2, scores.u):
			assert ((valeurs >= 0) & (valeurs <= 1)).all()
		assert np.array_equal(scores.S1[scores.D == 1], scores.S2[scores.D == 1])
		assert (scores.S1[scores.D == 0] == 0.5).all()


def test_objet_sans_attribut(exemple):
	I, attributs, facteurs, _ = exemple
	vide = np.zeros((1, len(attributs)), dtype=bool)
	scores = calculer_scores(preparer_score(facteurs, CLASSES_EXEMPLE, I, CLASSES_EXEMPLE, vide),
		CLASSES_EXEMPLE, np.array(["oui"]), CLASSES_EXEMPLE)
	assert (scores.D[0], scores.r[0], scores.s[0]) == (0, 0, 0)
	assert (scores.S1[0], scores.S2[0], scores.S3[0], scores.u[0], scores.S4[0]) == (0.5, 0.5, 0, 1, 0.5)


def test_forme_generale(exemple):
	I, attributs, facteurs, X = exemple
	preparation = preparer_score(facteurs, CLASSES_EXEMPLE, I, CLASSES_EXEMPLE, X)
	scores = calculer_scores(preparation, CLASSES_EXEMPLE, np.array(["oui"] * 3), CLASSES_EXEMPLE)
	n = scores.r + scores.s
	assert np.array_equal(score_general(0.5, scores.D, scores.r, n, 1), scores.S1)
	assert np.array_equal(score_general(0.5, scores.D, scores.r, n, 0), scores.S2)
	assert score_general(0.6, scores.D, scores.r, n, 1) - 0.6 == pytest.approx(scores.S3, abs=1e-15)
	# η = 2 sur {Elderly, Female, Underweight} : similarités 1 (P10) et 1/3 (P3, P6, P9), toutes « oui »
	eta_2 = calculer_scores(preparation, CLASSES_EXEMPLE, np.array(["oui"] * 3), CLASSES_EXEMPLE, eta=2)
	assert (eta_2.r[1], eta_2.s[1]) == pytest.approx((4 / 3, 0), abs=1e-15)
	assert eta_2.S1[1] == pytest.approx(0.7, abs=1e-15)


def test_etiquettes_seulement_ou_elles_doivent_entrer(iris):
	facteurs, I, y = iris
	rng = np.random.default_rng(0)
	reference = preparer_score(facteurs, y["app"], I["V"], y["V"], I["test"])
	y_app_permute = rng.permutation(y["app"])
	permute_app = preparer_score(facteurs, y_app_permute, I["V"], y["V"], I["test"])
	assert np.array_equal(reference.D, permute_app.D)
	assert np.array_equal(reference.similarites, permute_app.similarites)
	scores = calculer_scores(reference, y["V"], y["test"], y["app"])
	scores_permute = calculer_scores(permute_app, y["V"], y["test"], y_app_permute)
	for nom in ("S1", "S2", "S3", "u", "r", "s"):
		assert np.array_equal(getattr(scores, nom), getattr(scores_permute, nom))
	y_V_permute = rng.permutation(y["V"])
	permute_V = preparer_score(facteurs, y["app"], I["V"], y_V_permute, I["test"])
	assert np.array_equal(reference.D, permute_V.D)
	assert np.array_equal(reference.similarites, permute_V.similarites)
	assert not np.array_equal(scores.r, calculer_scores(permute_V, y_V_permute, y["test"], y["app"]).r)


def test_prediction_absente_de_V(iris):
	facteurs, I, y = iris
	preparation = preparer_score(facteurs, y["app"], I["V"], y["V"], I["test"])
	scores = calculer_scores(preparation, y["V"], np.array(["absente"] * len(y["test"])), y["app"])
	assert (scores.r == 0).all()
	assert (scores.S1 <= 0.5).all()


def test_s4_cas_particuliers():
	# Attributs a, b, c, d ; apprentissage : 4 objets, classes p, p, q, q
	y_app = np.array(["p", "p", "q", "q"])
	facteurs = [
		Concept(np.array([1, 1, 0, 0], bool), np.array([1, 0, 0, 0], bool)),  # {a} → p
		Concept(np.array([1, 0, 1, 0], bool), np.array([0, 1, 0, 0], bool)),  # {b} → égalité, ne vote pas
		Concept(np.array([0, 0, 1, 1], bool), np.array([0, 0, 1, 0], bool)),  # {c} → q
		Concept(np.array([1, 1, 1, 0], bool), np.array([0, 0, 0, 1], bool)),  # {d} → p
	]
	# V : {a} p, {a} q, {c} p ; aucun objet de V n'a d
	I_V = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]], bool)
	y_V = np.array(["p", "q", "p"])
	X = np.array([
		[1, 0, 1, 0],  # {a, c}, ŷ absente : aucune règle ne porte ŷ → 0
		[0, 1, 0, 0],  # {b} : seulement le facteur à égalité → 1/2
		[0, 0, 0, 1],  # {d} : facteur qui ne couvre aucun objet de V → 1/2
		[0, 0, 1, 0],  # {c} : précision 0 sur V, somme nulle → 1/2
		[1, 1, 0, 0],  # {a, b}, ŷ = p : seule {a} vote → 1
	], bool)
	preparation = preparer_score(facteurs, y_app, I_V, y_V, X)
	assert [(r.numero_facteur, r.classe, r.poids) for r in preparation.regles] == [(1, "p", 0.5), (3, "q", 0.0)]
	assert preparation.nb_facteurs_egalite == 1
	scores = calculer_scores(preparation, y_V, np.array(["r", "p", "p", "q", "p"]), y_app)
	assert scores.S4.tolist() == [0, 0.5, 0.5, 0.5, 1]


def test_ordre_de_V_sans_effet(iris):
	facteurs, I, y = iris
	ordre = np.random.default_rng(1).permutation(len(y["V"]))
	scores = calculer_scores(preparer_score(facteurs, y["app"], I["V"], y["V"], I["test"]), y["V"], y["test"], y["app"])
	permute = calculer_scores(preparer_score(facteurs, y["app"], I["V"][ordre], y["V"][ordre], I["test"]),
		y["V"][ordre], y["test"], y["app"])
	for nom in ("S1", "S2", "S3", "S4", "u", "D", "r", "s"):
		assert getattr(permute, nom) == pytest.approx(getattr(scores, nom), abs=1e-12)
