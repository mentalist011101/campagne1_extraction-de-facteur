"""Campagne 3, étape 3 : configuration, garde de reproduction (glass, pli 0), contenu d'un pli, fuite, reprise, abandon."""

import gzip
import os

import numpy as np
import pandas as pd
import pytest
import yaml

import experiences.campagne2 as campagne2
import experiences.campagne3 as campagne3
from donnees import catalogue
from donnees.catalogue_campagne3 import lire_jeux
from experiences.campagne1 import COLONNES_TRACE
from experiences.campagne2 import RACINE, Config, lire_config
from experiences.campagne3 import COLONNES_OBJET, COLONNES_V, assembler, calculer_pli, lancer
from m2_facteurs.grecond import DelaiDepasse

CAMPAGNE2 = RACINE / "resultats" / "campagne2"
EXPLORATOIRE = CAMPAGNE2 / "exploratoire"


def config(dossier, jeux=("SPECT",)):
	return Config(jeux=list(jeux), modeles=["MLP", "RF"], graine=42, delai_grecond_s=1200.0, dossier_resultats=dossier)


def pli_campagne1(nom, k=0, y=None):
	"""Un jeu des campagnes 1 et 2, lu par le catalogue de la campagne 1 (garde de reproduction seulement)."""
	X, y_vrai = catalogue.charger_jeu(nom)
	types = catalogue.lire_variables(nom).set_index("variable")["type"].to_dict()
	d = catalogue.decouper_campagne2(catalogue.charger_plis(nom, y_vrai))[k]
	return X, y_vrai if y is None else y, types, sorted(y_vrai.unique()), d


def test_configuration_de_la_campagne():
	c = lire_config(RACINE / "experiences" / "campagne3.yaml")
	assert c.jeux == [jeu.nom for jeu in lire_jeux()]
	assert len(c.jeux) == 17
	assert (c.modeles, c.graine, c.delai_grecond_s) == (["MLP", "RF"], 42, 1200.0)
	assert c.dossier_resultats == RACINE / "resultats" / "campagne3"
	essai = lire_config(RACINE / "experiences" / "essai_kaggle_c3.yaml")
	assert essai.jeux == ["krkopt"]
	assert (essai.modeles, essai.graine, essai.delai_grecond_s) == (c.modeles, c.graine, c.delai_grecond_s)
	assert essai.dossier_resultats == RACINE / "resultats" / "essai_kaggle_c3"
	for nom in ("campagne3.yaml", "essai_kaggle_c3.yaml"):
		contenu = yaml.safe_load((RACINE / "experiences" / nom).read_text(encoding="utf-8"))
		assert contenu["module"] == "experiences.campagne3"


@pytest.mark.lent
def test_garde_de_reproduction_glass_pli_0():
	"""Trois comparaisons (DECISIONS.md, 2026-12-22).
	1. campagne3.calculer_pli = campagne2.calculer_pli lancé sur la même machine : toutes les colonnes communes, sauf
	   les temps, à l'égalité exacte.
	2. Fichier de Kaggle (campagne2_par_objet.csv) : ŷ, nb_facteurs, S1 à S4, D et trust à l'égalité exacte ;
	   S5 et k_eff_S5 = E3t et k_eff_E3t de complement_par_objet.csv (calculé en local), à l'égalité exacte.
	3. msp et eknn contre le fichier de Kaggle, tolérance absolue 1e-12 : à versions identiques (numpy 2.5.0,
	   scikit-learn 1.9.0, scipy 1.18.1), le processeur de Kaggle (Linux x86_64) et celui du poste (Windows, Intel)
	   diffèrent au dernier ulp sur le MLP et sur exp/cdist ; écart mesuré sur glass pli 0 : 1,1e-15 au plus."""
	X, y, types, classes, d = pli_campagne1("glass")
	test, _ = calculer_pli("glass", 0, X, y, types, classes, d, config(None), groupe="—")
	# 1. même machine
	reference = campagne2.calculer_pli("glass", 0, X, y, types, classes, d, config(None))
	communes = [c for c in reference.columns if c in test.columns and not c.startswith("temps_")]
	assert len(communes) >= len(campagne2.COLONNES_OBJET)
	pd.testing.assert_frame_equal(test[communes], reference[communes], check_exact=True)
	# 2. et 3. fichiers figés
	lire = dict(dtype={"y": str, "y_pred": str, "colonnes_vides": str}, float_precision="round_trip")
	c2 = pd.read_csv(CAMPAGNE2 / "campagne2_par_objet.csv", **lire)
	c2 = c2[(c2["jeu"] == "glass") & (c2["pli"] == 0)]
	explo = pd.read_csv(EXPLORATOIRE / "complement_par_objet.csv", float_precision="round_trip")
	explo = explo[(explo["jeu"] == "glass") & (explo["pli"] == 0)]
	for modele in ("MLP", "RF"):
		nouveau = test[test["modele"] == modele].sort_values("indice").reset_index(drop=True)
		ancien = c2[c2["modele"] == modele].sort_values("indice").reset_index(drop=True)
		e3t = explo[explo["modele"] == modele].sort_values("indice").reset_index(drop=True)
		assert len(nouveau) == len(ancien) == len(e3t) == len(d.test)
		assert nouveau["indice"].tolist() == ancien["indice"].tolist() == e3t["indice"].tolist()
		assert nouveau["y_pred"].tolist() == ancien["y_pred"].tolist(), modele
		assert (nouveau["nb_facteurs"] == ancien["nb_facteurs"]).all()
		for colonne in ("S1", "S2", "S3", "S4", "D", "trust"):
			assert np.array_equal(nouveau[colonne].to_numpy(), ancien[colonne].to_numpy()), (modele, colonne)
		for colonne in ("msp", "eknn"):
			np.testing.assert_allclose(nouveau[colonne], ancien[colonne], rtol=0, atol=1e-12, err_msg=f"{modele} {colonne}")
		assert np.array_equal(nouveau["S5"].to_numpy(), e3t["E3t"].to_numpy()), modele
		assert np.array_equal(nouveau["k_eff_S5"].to_numpy(), e3t["k_eff_E3t"].to_numpy()), modele


@pytest.mark.lent
def test_contenu_d_un_pli_et_comb():
	X, y, types, classes, d = pli_campagne1("glass")
	test, V = calculer_pli("glass", 0, X, y, types, classes, d, config(None), groupe="—")
	assert list(test.columns[:len(COLONNES_OBJET)]) == COLONNES_OBJET
	assert list(V.columns) == COLONNES_V
	assert len(test) == 2 * len(d.test) and len(V) == 2 * len(d.validation)
	for modele in ("MLP", "RF"):
		t = test[test["modele"] == modele]
		v = V[V["modele"] == modele]
		assert t["indice"].tolist() == d.test.tolist() and v["indice"].tolist() == d.validation.tolist()
		assert v["y"].tolist() == y.iloc[d.validation].tolist()
		# COMB recalculée à la main depuis les scores sur V
		for score, colonne_F in (("msp", "F_msp"), ("S5", "F_S5"), ("eknn", "F_eknn")):
			attendu = [((v[score] < s).sum() + (v[score] == s).sum() / 2) / len(v) for s in t[score]]
			assert t[colonne_F].tolist() == attendu, (modele, score)
		assert t["COMB_msp_S5"].tolist() == ((t["F_msp"] + t["F_S5"]) / 2).tolist()
		assert t["COMB_msp_eknn"].tolist() == ((t["F_msp"] + t["F_eknn"]) / 2).tolist()
	assert test[["S5", "eknn", "COMB_msp_S5", "COMB_msp_eknn"]].stack().between(0, 1).all()
	assert (test["k_eff_S5"] >= 10).all() and (V["k_eff_S5"] >= 10).all()
	assert test["groupe"].eq("—").all()
	assert 0 <= test["part_facteurs_1_attribut"].iloc[0] <= 1 and test["part_variables_seuils"].iloc[0] == 1.0


@pytest.mark.lent
def test_aucune_fuite_des_classes_du_test():
	X, y, types, classes, d = pli_campagne1("glass")
	y_bruit = y.copy()
	y_bruit.iloc[d.test] = np.roll(y.iloc[d.test].to_numpy(), 1)
	assert (y_bruit.iloc[d.test] != y.iloc[d.test]).any()
	ref_test, ref_V = calculer_pli("glass", 0, X, y, types, classes, d, config(None), groupe="—")
	bruit_test, bruit_V = calculer_pli("glass", 0, X, y_bruit, types, classes, d, config(None), groupe="—")
	sans = [c for c in ref_test.columns if c not in ("y", "erreur") and not c.startswith("temps_")]
	pd.testing.assert_frame_equal(ref_test[sans], bruit_test[sans], check_exact=True)
	pd.testing.assert_frame_equal(ref_V, bruit_V, check_exact=True)


@pytest.mark.lent
def test_reprise_assemblage_et_statuts(tmp_path):
	c = config(tmp_path)
	assert lancer(c, arreter_apres=2) == {"calcules": 2, "sautes": 0}
	premiers = [tmp_path / "SPECT" / f"pli_{k}{suffixe}.csv" for k in (0, 1) for suffixe in ("", "_V")]
	avant = {chemin: (os.stat(chemin).st_mtime_ns, chemin.read_bytes()) for chemin in premiers}
	par_jeu = pd.read_csv(tmp_path / "campagne3_par_jeu.csv")
	assert set(par_jeu["statut"]) == {"incomplet"} and (par_jeu["groupe"] == "C").all()
	assert lancer(c) == {"calcules": 8, "sautes": 2}
	for chemin, etat in avant.items():
		assert (os.stat(chemin).st_mtime_ns, chemin.read_bytes()) == etat
	assert not list(tmp_path.rglob("*.tmp"))
	pli = pd.read_csv(premiers[0])
	assert all(colonne in pli.columns for colonne in COLONNES_TRACE) and pli["commit"].iloc[0] != ""
	par_jeu = pd.read_csv(tmp_path / "campagne3_par_jeu.csv").set_index("modele")
	assert set(par_jeu["statut"]) == {"termine"} and (par_jeu["nb_objets"] == 267).all()
	assert (par_jeu["nb_erreurs"] + par_jeu["nb_correctes"] == 267).all()
	assembles = [tmp_path / "campagne3_par_objet.csv.gz", tmp_path / "campagne3_V.csv.gz"]
	par_objet, par_objet_V = (pd.read_csv(chemin, float_precision="round_trip") for chemin in assembles)
	assert len(par_objet) == 2 * 267 and len(par_objet_V) == 2 * 2 * 267
	assert sorted(par_objet[par_objet["modele"] == "MLP"]["indice"]) == list(range(267))
	assert list(par_objet.columns) == list(pli.columns)
	# fins de ligne LF, et octets identiques d'un assemblage à l'autre (mtime=0 dans l'en-tête gzip)
	octets = [chemin.read_bytes() for chemin in assembles]
	assert all(b"\r\n" not in gzip.decompress(o) for o in octets)
	assembler(c)
	assert [chemin.read_bytes() for chemin in assembles] == octets


@pytest.mark.lent
def test_un_pli_sans_son_fichier_test_est_recalcule(tmp_path):
	"""pli_k_V.csv est écrit avant pli_k.csv : un pli_k_V.csv seul (interruption) ne compte pas comme calculé."""
	c = config(tmp_path)
	lancer(c, arreter_apres=1)
	(tmp_path / "SPECT" / "pli_0.csv").unlink()
	assert lancer(c, arreter_apres=1) == {"calcules": 1, "sautes": 0}
	assert (tmp_path / "SPECT" / "pli_0.csv").exists()


@pytest.mark.lent
def test_grecond_trop_long_abandon_du_jeu_et_suite(tmp_path, monkeypatch):
	vrai_grecond = campagne3.grecond
	appels = []

	def grecond_lent_la_premiere_fois(I, **options):
		appels.append(I.shape)
		if len(appels) == 1:
			raise DelaiDepasse(1300.0, 4)
		return vrai_grecond(I, **options)

	monkeypatch.setattr(campagne3, "grecond", grecond_lent_la_premiere_fois)
	assert lancer(config(tmp_path, jeux=("SPECT", "monks-2")), arreter_apres=1)["calcules"] == 1
	abandon = pd.read_csv(tmp_path / "SPECT" / "abandon.csv")
	assert abandon.loc[0, "pli"] == 0 and abandon.loc[0, "duree_s"] == 1300.0
	assert not list((tmp_path / "SPECT").glob("pli_*.csv"))
	assert (tmp_path / "monks-2" / "pli_0.csv").exists()
	assert lancer(config(tmp_path, jeux=("SPECT",)))["calcules"] == 0
	assert set(pd.read_csv(tmp_path / "campagne3_par_jeu.csv")["statut"]) == {"abandonne"}
