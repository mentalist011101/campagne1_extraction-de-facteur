"""Campagne 2, étape 5 : configuration, contenu d'un pli, absence de fuite, reprise, abandon, assemblage."""

import os

import numpy as np
import pandas as pd
import pytest
import yaml

import experiences.campagne2 as campagne2
from donnees.catalogue import charger_jeu, charger_plis, decouper_campagne2, lire_variables
from experiences.campagne1 import COLONNES_TRACE, _git
from experiences.campagne2 import COLONNES_OBJET, RACINE, Config, assembler, calculer_pli, lancer, lire_config
from m2_facteurs.grecond import DelaiDepasse

COMMIT_KAGGLE = "9189274f100e988ec3d864e4f7a54f17ed340ea5"
COLONNES_PLI = [
	"n_app", "n_val", "n_test", "nb_attributs", "nb_constants", "nb_fusions", "nb_facteurs", "nb_facteurs_egalite",
	"nb_colonnes_vides", "colonnes_vides", "nb_variables_pretraitees", "avertissements_convergence", "n_iter_mlp",
	"temps_binarisation_s", "temps_grecond_s", "temps_modeles_s", "temps_score_s", "temps_references_s",
]


def config_iris(dossier, jeux=("iris",)):
	return Config(jeux=list(jeux), modeles=["MLP", "RF"], graine=42, delai_grecond_s=1200.0, dossier_resultats=dossier)


def pli_iris(y=None):
	X, y_vrai = charger_jeu("iris")
	types = lire_variables("iris").set_index("variable")["type"].to_dict()
	d = decouper_campagne2(charger_plis("iris", y_vrai))[0]
	classes = sorted(y_vrai.unique())
	return X, y_vrai if y is None else y, types, classes, d


def test_configuration_de_la_campagne():
	config = lire_config(RACINE / "experiences" / "campagne2.yaml")
	campagne1 = yaml.safe_load((RACINE / "experiences" / "campagne1.yaml").read_text(encoding="utf-8"))
	assert config.jeux == campagne1["jeux"]
	assert (config.modeles, config.graine, config.delai_grecond_s) == (["MLP", "RF"], 42, 1200.0)
	assert config.dossier_resultats == RACINE / "resultats" / "campagne2"
	essai = lire_config(RACINE / "experiences" / "essai_local_c2.yaml")
	assert essai.jeux == ["iris", "wine", "zoo"]
	assert (essai.modeles, essai.graine, essai.delai_grecond_s) == (config.modeles, config.graine, config.delai_grecond_s)
	assert essai.dossier_resultats == RACINE / "resultats" / "essai_local_c2"
	for nom in ("campagne2.yaml", "essai_local_c2.yaml"):
		contenu = yaml.safe_load((RACINE / "experiences" / nom).read_text(encoding="utf-8"))
		assert contenu["module"] == "experiences.campagne2"


def test_essai_kaggle_jeux_de_l_essai_local_memes_reglages():
	essai = lire_config(RACINE / "experiences" / "essai_kaggle_c2.yaml")
	campagne = lire_config(RACINE / "experiences" / "campagne2.yaml")
	assert essai.jeux == ["iris", "wine", "zoo"] == lire_config(RACINE / "experiences" / "essai_local_c2.yaml").jeux
	assert essai.dossier_resultats == RACINE / "resultats" / "essai_kaggle_c2"
	assert (essai.modeles, essai.graine, essai.delai_grecond_s) == (
		campagne.modeles, campagne.graine, campagne.delai_grecond_s)
	contenu = yaml.safe_load((RACINE / "experiences" / "essai_kaggle_c2.yaml").read_text(encoding="utf-8"))
	assert contenu["module"] == "experiences.campagne2"


def test_dossiers_de_kaggle_absents_du_commit_execute():
	"""Un pli présent dans le commit cloné par Kaggle aurait été sauté par la reprise. Les résultats sont commités
	depuis : la vérification porte sur le commit exécuté (DECISIONS.md, 2026-12-04, étape 8)."""
	assert _git(["ls-tree", "-r", "--name-only", COMMIT_KAGGLE, "--", "experiences/campagne2.yaml"]) == \
		"experiences/campagne2.yaml"
	for nom in ("campagne2.yaml", "essai_kaggle_c2.yaml"):
		dossier = lire_config(RACINE / "experiences" / nom).dossier_resultats.relative_to(RACINE).as_posix()
		assert _git(["ls-tree", "-r", "--name-only", COMMIT_KAGGLE, "--", dossier]) == "", dossier


@pytest.mark.parametrize("changement", [{"modeles": ["RF"]}, {"modeles": ["RF", "MLP"]}, {"graine": 7}])
def test_configuration_refusee(tmp_path, changement):
	contenu = yaml.safe_load((RACINE / "experiences" / "essai_local_c2.yaml").read_text(encoding="utf-8")) | changement
	chemin = tmp_path / "config.yaml"
	chemin.write_text(yaml.safe_dump(contenu), encoding="utf-8")
	with pytest.raises(ValueError):
		lire_config(chemin)


def test_assembler_relit_les_flottants_exactement(tmp_path):
	pli = pd.DataFrame({colonne: [0] for colonne in COLONNES_OBJET}).assign(
		jeu="x", modele="MLP", y="1", y_pred="2", S1=14 / 15, D=1 / 3, nb_facteurs=3, colonnes_vides="")
	(tmp_path / "x").mkdir()
	pli.to_csv(tmp_path / "x" / "pli_0.csv", index=False)
	assembler(Config(jeux=["x"], modeles=["MLP", "RF"], graine=42, delai_grecond_s=1200.0, dossier_resultats=tmp_path))
	relu = pd.read_csv(tmp_path / "campagne2_par_objet.csv", float_precision="round_trip", dtype={"y": str, "y_pred": str})
	assert relu.loc[0, "S1"] == 14 / 15 and relu.loc[0, "D"] == 1 / 3
	assert (relu.loc[0, "y"], relu.loc[0, "y_pred"]) == ("1", "2")


@pytest.mark.lent
def test_contenu_d_un_pli():
	X, y, types, classes, d = pli_iris()
	table = calculer_pli("iris", 0, X, y, types, classes, d, config_iris(None))
	assert list(table.columns[:len(COLONNES_OBJET)]) == COLONNES_OBJET
	assert all(colonne in table.columns for colonne in COLONNES_PLI)
	assert len(table) == 2 * len(d.test) == 30
	assert table["modele"].tolist() == ["MLP"] * 15 + ["RF"] * 15
	for _, partie in table.groupby("modele"):
		assert partie["indice"].tolist() == d.test.tolist()
		assert partie["y"].tolist() == y.iloc[d.test].tolist()
	assert (table["erreur"] == (table["y"] != table["y_pred"]).astype(int)).all()
	mlp, rf = (table[table["modele"] == m].reset_index(drop=True) for m in ("MLP", "RF"))
	for colonne in ["D", "n_app", "n_val", "n_test", "nb_facteurs", "nb_facteurs_egalite", "temps_grecond_s"]:
		assert mlp[colonne].equals(rf[colonne]), colonne
	assert (table[["n_app", "n_val", "n_test"]].iloc[0].tolist()) == [105, 30, 15]
	for colonne in ["S1", "S2", "S4", "u_prime", "D", "eknn"]:
		assert table[colonne].between(0, 1).all(), colonne
	assert table["msp"].between(1 / 3, 1).all() and (table["trust"] > 0).all()


@pytest.mark.lent
def test_aucune_fuite_des_classes_du_test():
	X, y, types, classes, d = pli_iris()
	y_bruit = y.copy()
	suivante = {c: classes[(i + 1) % len(classes)] for i, c in enumerate(classes)}
	y_bruit.iloc[d.test] = [suivante[c] for c in y.iloc[d.test]]
	assert (y_bruit.iloc[d.test] != y.iloc[d.test]).all() and sorted(y_bruit.unique()) == classes
	reference = calculer_pli("iris", 0, X, y, types, classes, d, config_iris(None))
	bruit = calculer_pli("iris", 0, X, y_bruit, types, classes, d, config_iris(None))
	sans_temps = [c for c in reference.columns if c not in ("y", "erreur") and not c.startswith("temps_")]
	pd.testing.assert_frame_equal(reference[sans_temps], bruit[sans_temps], check_exact=True)
	assert not reference["y"].equals(bruit["y"])


@pytest.mark.lent
def test_determinisme():
	X, y, types, classes, d = pli_iris()
	tables = [calculer_pli("iris", 0, X, y, types, classes, d, config_iris(None)) for _ in range(2)]
	sans_temps = [c for c in tables[0].columns if not c.startswith("temps_")]
	pd.testing.assert_frame_equal(tables[0][sans_temps], tables[1][sans_temps], check_exact=True)


@pytest.mark.lent
def test_reprise_apres_interruption_rien_n_est_recalcule(tmp_path):
	config = config_iris(tmp_path)
	assert lancer(config, arreter_apres=2) == {"calcules": 2, "sautes": 0}
	premiers = {k: tmp_path / "iris" / f"pli_{k}.csv" for k in (0, 1)}
	avant = {k: (os.stat(c).st_mtime_ns, c.read_bytes()) for k, c in premiers.items()}
	assert lancer(config) == {"calcules": 8, "sautes": 2}
	assert len(list((tmp_path / "iris").glob("pli_*.csv"))) == 10
	for k, chemin in premiers.items():
		assert (os.stat(chemin).st_mtime_ns, chemin.read_bytes()) == avant[k]
	assert not list(tmp_path.rglob("*.tmp"))
	pli = pd.read_csv(premiers[0])
	assert all(colonne in pli.columns for colonne in [*COLONNES_TRACE])
	assert pli["commit"].iloc[0] != ""


@pytest.mark.lent
def test_grecond_trop_long_abandon_du_jeu_et_suite(tmp_path, monkeypatch):
	vrai_grecond = campagne2.grecond
	appels = []

	def grecond_lent_pour_iris(I, **options):
		appels.append(I.shape)
		if len(appels) == 1:
			raise DelaiDepasse(1300.0, 4)
		return vrai_grecond(I, **options)

	monkeypatch.setattr(campagne2, "grecond", grecond_lent_pour_iris)
	assert lancer(config_iris(tmp_path, jeux=("iris", "wine")), arreter_apres=1)["calcules"] == 1
	abandon = pd.read_csv(tmp_path / "iris" / "abandon.csv")
	assert abandon.loc[0, "pli"] == 0 and abandon.loc[0, "duree_s"] == 1300.0
	assert not list((tmp_path / "iris").glob("pli_*.csv"))
	assert (tmp_path / "wine" / "pli_0.csv").exists()
	assert lancer(config_iris(tmp_path, jeux=("iris",)))["calcules"] == 0
	par_jeu = pd.read_csv(tmp_path / "campagne2_par_jeu.csv")
	assert set(par_jeu["statut"]) == {"abandonne"}


@pytest.mark.lent
def test_assemblage_et_statuts(tmp_path):
	config = config_iris(tmp_path)
	lancer(config, arreter_apres=2)
	par_jeu = assembler(config)
	assert set(par_jeu["statut"]) == {"incomplet"} and (par_jeu["nb_plis"] == 2).all()
	lancer(config)
	par_jeu = pd.read_csv(tmp_path / "campagne2_par_jeu.csv").set_index("modele")
	assert par_jeu.index.tolist() == ["MLP", "RF"] and set(par_jeu["statut"]) == {"termine"}
	assert (par_jeu["nb_plis"] == 10).all() and (par_jeu["nb_objets"] == 150).all()
	assert (par_jeu["nb_erreurs"] + par_jeu["nb_correctes"] == 150).all()
	par_objet = pd.read_csv(tmp_path / "campagne2_par_objet.csv", float_precision="round_trip")
	assert len(par_objet) == 300
	assert sorted(par_objet[par_objet["modele"] == "MLP"]["indice"]) == list(range(150))
	for modele in ("MLP", "RF"):
		objets = par_objet[par_objet["modele"] == modele]
		assert par_jeu.loc[modele, "nb_erreurs"] == objets["erreur"].sum()
		assert par_jeu.loc[modele, "nb_D_inf_1"] == (objets["D"] < 1).sum()
		assert par_jeu.loc[modele, "nb_D_nul"] == (objets["D"] == 0).sum()
	assert np.isclose(par_jeu.loc["MLP", "nb_facteurs_moyen"],
		par_objet[par_objet["modele"] == "MLP"].groupby("pli")["nb_facteurs"].first().mean())
