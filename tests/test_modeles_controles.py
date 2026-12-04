"""Campagne 2, étape 2 : prétraitement commun et modèles contrôlés (MLP, RF), ajustés sur l'apprentissage seul."""

import math
import time
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from donnees.catalogue import JEUX, charger_jeu, charger_plis, decouper_campagne2, lire_variables
from modeles_ml import modeles_controles
from modeles_ml.modeles_controles import (
	NOMS_MODELES,
	ajuster_pretraitement,
	creer_modele,
	creer_pretraitement,
	entrainer_modeles,
	predire,
)

TYPES_SYNTHETIQUES = {"a": "numerique", "n3": "numerique", "c": "categorielle", "classe": "categorielle"}


@pytest.fixture
def synthetique():
	"""X_app et X_V : médiane, moyenne et écart-type de « a » et modalités de « c » diffèrent entre X_app et X_app ∪ V."""
	X_app = pd.DataFrame({
		"a": [1.0, 2.0, np.nan, 4.0, 10.0, 3.0],
		"n3": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
		"c": ["x", "y", "x", np.nan, "z", "x"],
	})
	X_V = pd.DataFrame({"a": [50.0, np.nan, 70.0], "n3": [2.0, 2.0, 2.0], "c": ["w", "x", np.nan]})
	return X_app, X_V


def pli_reel(nom: str, k: int = 0):
	X, y = charger_jeu(nom)
	types = lire_variables(nom).set_index("variable")["type"].to_dict()
	return X, y, types, decouper_campagne2(charger_plis(nom, y))[k]


@pytest.fixture(scope="module")
def iris_pli_0():
	X, y, types, d = pli_reel("iris")
	X_app, y_app = X.iloc[d.apprentissage], y.iloc[d.apprentissage].to_numpy()
	return X, types, d, entrainer_modeles(X_app, y_app, types), (X_app, y_app)


def test_hyperparametres():
	mlp = creer_modele("MLP").get_params()
	assert (mlp["hidden_layer_sizes"], mlp["max_iter"], mlp["early_stopping"], mlp["random_state"]) == ((100,), 3000, False, 42)
	rf = creer_modele("RF").get_params()
	assert (rf["n_estimators"], rf["random_state"]) == (100, 42)


def test_numeriques_appris_sur_l_apprentissage_seul(synthetique):
	X_app, X_V = synthetique
	pretraitement = creer_pretraitement(list(X_app.columns), TYPES_SYNTHETIQUES).fit(X_app)
	numeriques = pretraitement.named_transformers_["numeriques"]
	# Sur X_app : valeurs connues 1, 2, 4, 10, 3 → médiane 3 ; imputée : 1, 2, 3, 4, 10, 3
	mediane, moyenne, ecart_type = 3.0, 23 / 6, math.sqrt(305) / 6
	union = pd.concat([X_app, X_V])["a"]
	mediane_union = union.median()
	imputee_union = union.fillna(mediane_union)
	assert mediane_union != mediane and imputee_union.mean() != pytest.approx(moyenne)
	assert imputee_union.std(ddof=0) != pytest.approx(ecart_type)
	assert numeriques.named_steps["imputation"].statistics_[0] == mediane
	assert numeriques.named_steps["standardisation"].mean_[0] == pytest.approx(moyenne, abs=1e-12)
	assert numeriques.named_steps["standardisation"].scale_[0] == pytest.approx(ecart_type, abs=1e-12)


def test_categorielles_apprises_sur_l_apprentissage_seul(synthetique):
	X_app, X_V = synthetique
	pretraitement = creer_pretraitement(list(X_app.columns), TYPES_SYNTHETIQUES).fit(X_app)
	categorielles = pretraitement.named_transformers_["categorielles"]
	assert categorielles.named_steps["imputation"].statistics_[0] == "x"
	assert categorielles.named_steps["encodage"].categories_[0].tolist() == ["x", "y", "z"]
	assert "w" in set(pd.concat([X_app, X_V])["c"].dropna())
	Z_V = pretraitement.transform(X_V)
	# Colonnes de sortie : a, n3, puis c=x, c=y, c=z ; « w » inconnue → zéros ; manquant → « x »
	assert Z_V[:, 2:].tolist() == [[0, 0, 0], [1, 0, 0], [1, 0, 0]]


def test_chaque_colonne_dans_exactement_un_transformateur(synthetique):
	X_app, _ = synthetique
	cas = [(X_app, TYPES_SYNTHETIQUES)]
	for nom in ("zoo", "pima", "colic"):
		X, y, types, d = pli_reel(nom)
		cas.append((X, types))
	for X, types in cas:
		pretraitement = creer_pretraitement(list(X.columns), types)
		colonnes = {nom: list(cols) for nom, _, cols in pretraitement.transformers}
		assert not set(colonnes["numeriques"]) & set(colonnes["categorielles"])
		assert set(colonnes["numeriques"]) | set(colonnes["categorielles"]) == set(X.columns)
		assert colonnes["numeriques"] == [c for c in X.columns if types[c] == "numerique"]


def test_numerique_a_peu_de_valeurs_reste_numerique(synthetique):
	X_app, _ = synthetique
	Z = creer_pretraitement(list(X_app.columns), TYPES_SYNTHETIQUES).fit_transform(X_app)
	assert Z.shape == (6, 2 + 3)
	assert Z[:, 1].mean() == pytest.approx(0, abs=1e-12) and Z[:, 1].std() == pytest.approx(1)
	X, y, types, d = pli_reel("zoo")
	X_app = X.iloc[d.apprentissage]
	pretraitement = creer_pretraitement(list(X.columns), types).fit(X_app)
	assert pretraitement.transformers[0][2] == ["legs"]
	encodeur = pretraitement.named_transformers_["categorielles"].named_steps["encodage"]
	Z = pretraitement.transform(X_app)
	assert Z.shape[1] == 1 + sum(len(c) for c in encodeur.categories_)
	assert Z[:, 0].mean() == pytest.approx(0, abs=1e-12) and Z[:, 0].std() == pytest.approx(1)


def test_zeros_de_pima_imputes_par_la_mediane_des_valeurs_connues():
	X, y, types, d = pli_reel("pima")
	X_app = X.iloc[d.apprentissage]
	pretraitement = creer_pretraitement(list(X.columns), types).fit(X_app)
	medianes = dict(zip(pretraitement.transformers[0][2],
		pretraitement.named_transformers_["numeriques"].named_steps["imputation"].statistics_))
	assert X_app["insuline"].isna().any()
	assert medianes["insuline"] == X_app["insuline"].dropna().median()
	assert medianes["insuline"] != X_app["insuline"].fillna(0).median()


def test_aucune_fuite_de_V_ni_du_test():
	X, y, types, d = pli_reel("zoo")
	autres = np.concatenate([d.validation, d.test])
	rng = np.random.default_rng(0)
	X_bruit, y_bruit = X.copy(), y.copy()
	for j, colonne in enumerate(X.columns):
		if types[colonne] == "numerique":
			X_bruit.iloc[autres, j] = rng.normal(1000, 500, len(autres))
		else:
			X_bruit.iloc[autres, j] = [np.nan if i % 2 else f"inventee_{i}" for i in range(len(autres))]
	y_bruit.iloc[autres] = "classe_inventee"
	assert not X_bruit.iloc[autres].equals(X.iloc[autres])
	controles = [
		entrainer_modeles(Xb.iloc[d.apprentissage], yb.iloc[d.apprentissage].to_numpy(), types)
		for Xb, yb in [(X, y), (X_bruit, y_bruit)]
	]
	controle = X.iloc[d.apprentissage]
	assert np.array_equal(controles[0].pretraitement.transform(controle), controles[1].pretraitement.transform(controle))
	for nom in NOMS_MODELES:
		assert np.array_equal(predire(controles[0], nom, controle)[1], predire(controles[1], nom, controle)[1])


def test_determinisme(iris_pli_0):
	X, types, d, controles, (X_app, y_app) = iris_pli_0
	deuxieme = entrainer_modeles(X_app, y_app, types)
	X_test = X.iloc[d.test]
	for nom in NOMS_MODELES:
		assert np.array_equal(predire(controles, nom, X_test)[1], predire(deuxieme, nom, X_test)[1])


def test_prediction_coherente_avec_les_probabilites(iris_pli_0):
	X, types, d, controles, _ = iris_pli_0
	for nom in NOMS_MODELES:
		y_pred, probabilites = predire(controles, nom, X.iloc[d.test])
		assert probabilites.shape == (len(d.test), 3)
		assert np.allclose(probabilites.sum(axis=1), 1)
		assert (y_pred == controles.modeles[nom].classes_[probabilites.argmax(axis=1)]).all()


class ModeleFactice:
	def fit(self, Z, y):
		warnings.warn("premier", ConvergenceWarning)
		warnings.warn("second", ConvergenceWarning)
		warnings.warn("autre", UserWarning)
		return self


def test_comptage_des_avertissements_de_convergence(monkeypatch, synthetique):
	monkeypatch.setattr(modeles_controles, "creer_modele", lambda nom: ModeleFactice())
	X_app, _ = synthetique
	controles = entrainer_modeles(X_app, np.array(["p", "q"] * 3), TYPES_SYNTHETIQUES)
	assert controles.avertissements_convergence == {"MLP": 2, "RF": 2}


def test_colonne_vide_dans_l_apprentissage_retiree_et_signalee(monkeypatch, synthetique):
	X_app, X_V = synthetique
	X_app = X_app.assign(vide=np.nan)
	X_V = X_V.assign(vide="x", c=np.nan)
	types = TYPES_SYNTHETIQUES | {"vide": "categorielle"}
	with warnings.catch_warnings(record=True) as captures:
		warnings.simplefilter("always")
		pretraitement, vides = ajuster_pretraitement(X_app, types)
	assert vides == ("vide",)
	assert not any("without any observed values" in str(a.message) for a in captures)
	colonnes = {nom: list(cols) for nom, _, cols in pretraitement.transformers}
	assert "vide" not in colonnes["numeriques"] + colonnes["categorielles"]
	assert "c" in colonnes["categorielles"]
	assert pretraitement.transform(X_V).shape == (3, 2 + 3)

	monkeypatch.setattr(modeles_controles, "creer_modele", lambda nom: ModeleFactice())
	assert entrainer_modeles(X_app, np.array(["p", "q"] * 3), types).colonnes_vides == ("vide",)


@pytest.mark.lent
def test_pretraitement_des_19_jeux_sans_colonne_vide_ignoree_par_sklearn():
	plis_avec_colonne_vide = 0
	for jeu in JEUX:
		X, y = charger_jeu(jeu.nom)
		types = lire_variables(jeu.nom).set_index("variable")["type"].to_dict()
		for d in decouper_campagne2(charger_plis(jeu.nom, y)):
			X_app = X.iloc[d.apprentissage]
			with warnings.catch_warnings(record=True) as captures:
				warnings.simplefilter("always")
				_, vides = ajuster_pretraitement(X_app, types)
			assert not any("Skipping features without any observed values" in str(a.message) for a in captures)
			assert vides == tuple(X_app.columns[X_app.isna().all()])
			plis_avec_colonne_vide += len(vides) > 0
	assert plis_avec_colonne_vide > 0


@pytest.mark.lent
def test_entrainement_sur_le_pli_0_des_19_jeux():
	print(f"\n{'jeu':<16}{'n_app':>7}{'variables':>11}{'temps_s':>9}{'iter_MLP':>10}{'avert_MLP':>11}{'avert_RF':>10}")
	for jeu in JEUX:
		X, y, types, d = pli_reel(jeu.nom)
		debut = time.perf_counter()
		controles = entrainer_modeles(X.iloc[d.apprentissage], y.iloc[d.apprentissage].to_numpy(), types)
		duree = time.perf_counter() - debut
		for nom in NOMS_MODELES:
			y_pred, probabilites = predire(controles, nom, X.iloc[d.test])
			assert len(y_pred) == len(d.test) and np.allclose(probabilites.sum(axis=1), 1)
		nb_variables = controles.pretraitement.transform(X.iloc[d.test[:1]]).shape[1]
		print(f"{jeu.nom:<16}{len(d.apprentissage):>7}{nb_variables:>11}{duree:>9.2f}"
			f"{controles.modeles['MLP'].n_iter_:>10}{controles.avertissements_convergence['MLP']:>11}"
			f"{controles.avertissements_convergence['RF']:>10}")
