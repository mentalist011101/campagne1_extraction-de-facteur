"""Campagne 2, étape 4 : références MSP, trust score et k-NN évidentiel, sur des exemples calculés à la main."""

import numpy as np
import pytest

from donnees.catalogue import charger_jeu, charger_plis, decouper_campagne2, lire_variables
from m5_confrontation.references import eknn_betp, gammas_eknn, masses_eknn, msp, trust_score
from modeles_ml.modeles_controles import NOMS_MODELES, entrainer_modeles, predire

V_MAIN = np.array([[0.0], [1.0], [3.0], [5.0]])
Y_V_MAIN = np.array(["a", "a", "b", "b"])


def test_msp():
	assert msp(np.array([[0.2, 0.8], [0.6, 0.4]])).tolist() == [0.8, 0.6]


def test_trust_score_en_une_dimension():
	Z_app = np.array([[0.0], [1.0], [5.0], [9.0]])
	y_app = np.array(["A", "A", "B", "C"])
	ts = trust_score(Z_app, y_app, np.array([[2.0]] * 3), np.array(["A", "B", "C"]))
	# ŷ = A : d_A = 1, plus proche autre classe B à 3 ; ŷ = B : d_B = 3, c' = A à 1 ; ŷ = C : d_C = 7, c' = A à 1
	assert ts == pytest.approx([3 / (1 + 1e-12), 1 / (3 + 1e-12), 1 / (7 + 1e-12)], rel=1e-15)


def test_trust_score_doublons():
	Z_app = np.array([[0.0], [1.0], [5.0], [9.0]])
	y_app = np.array(["A", "A", "B", "C"])
	assert trust_score(Z_app, y_app, np.array([[0.0]]), np.array(["A"]))[0] == pytest.approx(5 / 1e-12, rel=1e-15)
	confondus = trust_score(np.array([[0.0], [0.0], [3.0]]), np.array(["A", "B", "C"]), np.array([[0.0]]), np.array(["A"]))
	assert confondus[0] == 0


def test_gammas_et_replis():
	assert gammas_eknn(V_MAIN, Y_V_MAIN) == pytest.approx({"a": 1.0, "b": 0.5})
	# Classe c à un seul objet : distances entre toutes les paires de V (0, 1, 3, 5, 10) : somme 48, 10 paires
	V = np.vstack([V_MAIN, [[10.0]]])
	gammas = gammas_eknn(V, np.append(Y_V_MAIN, "c"))
	assert gammas == pytest.approx({"a": 1.0, "b": 0.5, "c": 1 / 4.8})
	# Classe d à distance moyenne nulle : toutes les paires de V (0, 1, 7, 7) : 1, 7, 7, 6, 6, 0 → 27/6
	gammas = gammas_eknn(np.array([[0.0], [1.0], [7.0], [7.0]]), np.array(["a", "a", "d", "d"]))
	assert gammas == pytest.approx({"a": 1.0, "d": 1 / 4.5})


def test_eknn_a_la_main():
	# x = 2, k = 2 : voisins 1 (a) et 3 (b), tous deux à distance 1 ; s_a = 0,95·e^-1, s_b = 0,95·e^-1/2
	x = np.array([[2.0], [2.0]])
	masses = masses_eknn(V_MAIN, Y_V_MAIN, x[:1], ["a", "b"], k=2)
	assert masses[0] == pytest.approx([0.185457, 0.469343, 0.345200], abs=5e-7)
	assert eknn_betp(V_MAIN, Y_V_MAIN, x, np.array(["a", "b"]), ["a", "b"], k=2) == pytest.approx([0.358057, 0.641943], abs=5e-7)
	# Ω = {a, b, c}, c absente de V : BetP(c) = m(Ω)/3
	assert eknn_betp(V_MAIN, Y_V_MAIN, x, np.array(["c", "a"]), ["a", "b", "c"], k=2) == pytest.approx([0.115067, 0.300524], abs=5e-7)


def test_egalite_au_k_ieme_voisin_premier_dans_l_ordre_de_V():
	# x = 2, k = 1 : 1 (a) et 3 (b) à égalité ; classes à un objet → γ = 1 / 2 (toutes les paires de V)
	x, classes = np.array([[2.0]]), ["a", "b"]
	premier_a = eknn_betp(np.array([[1.0], [3.0]]), np.array(["a", "b"]), x, np.array(["a"]), classes, k=1)
	premier_b = eknn_betp(np.array([[3.0], [1.0]]), np.array(["b", "a"]), x, np.array(["a"]), classes, k=1)
	assert premier_a[0] == pytest.approx(0.788102, abs=5e-7)
	assert premier_b[0] == pytest.approx(0.211898, abs=5e-7)


def test_forme_fermee_egale_a_la_combinaison_sequentielle_d_evclass():
	rng = np.random.default_rng(0)
	Z_V = rng.normal(size=(40, 3))
	y_V = rng.choice(["a", "b", "c"], size=40)
	Z_x = rng.normal(size=(15, 3))
	classes = ["a", "b", "c"]
	assert masses_eknn(Z_V, y_V, Z_x, classes, k=10) == pytest.approx(combinaison_evclass(Z_V, y_V, Z_x, classes, 10, 0.95), abs=1e-12)


def test_ordre_de_V_sans_effet_sans_egalite():
	rng = np.random.default_rng(1)
	Z_V, y_V = rng.normal(size=(30, 2)), rng.choice(["a", "b", "c"], size=30)
	Z_x, y_pred = rng.normal(size=(8, 2)), rng.choice(["a", "b", "c"], size=8)
	ordre = rng.permutation(30)
	classes = ["a", "b", "c"]
	assert eknn_betp(Z_V[ordre], y_V[ordre], Z_x, y_pred, classes) == pytest.approx(eknn_betp(Z_V, y_V, Z_x, y_pred, classes), abs=1e-12)


def test_proprietes_sur_iris():
	X, y = charger_jeu("iris")
	types = lire_variables("iris").set_index("variable")["type"].to_dict()
	d = decouper_campagne2(charger_plis("iris", y))[0]
	y_app, y_V = y.iloc[d.apprentissage].to_numpy(), y.iloc[d.validation].to_numpy()
	controles = entrainer_modeles(X.iloc[d.apprentissage], y_app, types)
	Z = {nom: controles.pretraitement.transform(X.iloc[i])
		for nom, i in [("app", d.apprentissage), ("V", d.validation), ("test", d.test)]}
	classes = sorted(y.unique())
	betp_par_classe = [eknn_betp(Z["V"], y_V, Z["test"], np.array([c] * len(d.test)), classes) for c in classes]
	assert np.sum(betp_par_classe, axis=0) == pytest.approx(1, abs=1e-12)
	for betp in betp_par_classe:
		assert ((betp >= 0) & (betp <= 1)).all()
	for nom in NOMS_MODELES:
		y_pred, probabilites = predire(controles, nom, X.iloc[d.test])
		ts = trust_score(Z["app"], y_app, Z["test"], y_pred)
		assert ((ts > 0) & np.isfinite(ts)).all()
		m = msp(probabilites)
		assert ((m >= 1 / len(classes)) & (m <= 1)).all()


def combinaison_evclass(Z_V, y_V, Z_x, classes, k, alpha):
	"""Transcription de la boucle d'EkNNval (evclass 2.0.2) : règle de Dempster voisin par voisin, normalisée
	à chaque pas. γ' d'EkNNinit = √γ_q, donc exp(−γ'²·d²) = exp(−γ_q·d²)."""
	gammas = gammas_eknn(Z_V, y_V)
	M = len(classes)
	resultat = []
	for x in Z_x:
		d2 = ((Z_V - x) ** 2).sum(axis=1)
		m = np.zeros(M + 1)
		m[M] = 1
		for j in np.argsort(d2, kind="stable")[:k]:
			m1 = np.zeros(M + 1)
			q = classes.index(y_V[j])
			m1[q] = alpha * np.exp(-gammas[y_V[j]] * d2[j])
			m1[M] = 1 - m1[q]
			m[:M] = m1[:M] * m[:M] + m1[:M] * m[M] + m[:M] * m1[M]
			m[M] = m1[M] * m[M]
			m = m / m.sum()
		resultat.append(m)
	return np.array(resultat)
