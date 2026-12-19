import hashlib
import math

import pandas as pd
import pytest
import yaml

from donnees.catalogue import JEUX as JEUX_CAMPAGNE1
from donnees.catalogue import charger_plis
from donnees.catalogue_campagne3 import (
	CHEMIN_JEUX, CHEMIN_SOURCES, DOSSIER_COPIES, DOSSIER_PLIS, charger_jeu, chemin_copie, figer_jeux, figer_plis, lire_jeux,
	lire_variables,
)

pytestmark = pytest.mark.lent

# Inventaire du 2026-12-07 : (groupe, n, classes, plus petite classe, variables gardées)
ATTENDU = {
	"car": ("C", 1728, 4, 65, 6),
	"tic-tac-toe": ("C", 958, 2, 332, 9),
	"kr-vs-kp": ("C", 3196, 2, 1527, 36),
	"splice": ("C", 3190, 3, 767, 60),
	"SPECT": ("C", 267, 2, 55, 22),
	"monks-2": ("C", 432, 2, 142, 6),
	"krkopt": ("C", 28056, 18, 27, 6),
	"segment": ("N", 2310, 7, 330, 19),
	"vehicle": ("N", 846, 4, 199, 18),
	"waveform-5000": ("N", 5000, 3, 1653, 40),
	"spambase": ("N", 4601, 2, 1813, 57),
	"satimage": ("N", 6430, 6, 625, 36),
	"optdigits": ("N", 5620, 10, 554, 64),
	"magic-telescope": ("N", 19020, 2, 6688, 10),
	"wall-robot-navigation": ("N", 5456, 4, 328, 24),
	"phoneme": ("N", 5404, 2, 1586, 5),
	"blood-transfusion": ("N", 748, 2, 178, 4),
}
NOMS = list(ATTENDU)


def test_dix_sept_jeux_deux_exclus_aucun_des_campagnes_1_et_2():
	jeux = lire_jeux()
	assert [jeu.nom for jeu in jeux] == NOMS
	assert [jeu.groupe for jeu in jeux] == [ATTENDU[nom][0] for nom in NOMS]
	assert [e["nom"] for e in yaml.safe_load(CHEMIN_JEUX.read_text(encoding="utf-8"))["exclus"]] == ["soybean", "haberman"]
	assert not set(NOMS) & {jeu.nom for jeu in JEUX_CAMPAGNE1}


def test_plafond_de_taille_sauf_krkopt():
	assert [jeu.nom for jeu in lire_jeux() if jeu.exception_taille] == ["krkopt"]
	assert all(jeu.n <= 20_000 for jeu in lire_jeux() if not jeu.exception_taille)


@pytest.mark.parametrize("nom", NOMS)
def test_copie_figee_conforme_aux_sources(nom):
	sources = pd.read_csv(CHEMIN_SOURCES, keep_default_na=False).set_index("jeu")
	assert hashlib.sha256(chemin_copie(nom).read_bytes()).hexdigest() == sources.loc[nom, "sha256"]
	jeu = next(jeu for jeu in lire_jeux() if jeu.nom == nom)
	if jeu.source == "openml":
		assert (int(sources.loc[nom, "id_openml"]), int(sources.loc[nom, "version"])) == (jeu.id_openml, jeu.version)


@pytest.mark.parametrize("nom", NOMS)
def test_taille_classes_variables(nom):
	_, n, classes, plus_petite, nb_variables = ATTENDU[nom]
	X, y = charger_jeu(nom)
	assert X.shape == (n, nb_variables)
	assert len(y) == n
	assert y.nunique() == classes
	assert y.value_counts().min() == plus_petite >= 10
	assert not y.isna().any()
	assert not X.isna().any().any()


@pytest.mark.parametrize("nom", NOMS)
def test_types_du_groupe(nom):
	X, _ = charger_jeu(nom)
	types = lire_variables(nom).set_index("variable")["type"]
	attendu = "categorielle" if ATTENDU[nom][0] == "C" else "numerique"
	assert (types[list(X.columns)] == attendu).all()
	for colonne in X.columns:
		assert pd.api.types.is_float_dtype(X[colonne]) == (attendu == "numerique")


@pytest.mark.parametrize("nom, colonne", [("splice", "Instance_name"), ("magic-telescope", "ID"), ("monks-2", "id")])
def test_colonnes_retirees(nom, colonne):
	assert colonne in set(lire_variables(nom)["variable"])
	assert colonne not in charger_jeu(nom)[0].columns


@pytest.mark.parametrize("nom", NOMS)
def test_colonnes_ignorees_par_openml_toutes_retirees(nom):
	variables = lire_variables(nom)
	ignorees = set(variables.loc[variables["ignoree_openml"] == "oui", "variable"])
	assert ignorees <= set(next(jeu for jeu in lire_jeux() if jeu.nom == nom).colonnes_retirees)


def test_monks2_432_lignes_distinctes_produit_complet():
	X, y = charger_jeu("monks-2")
	assert len(X.drop_duplicates()) == 432
	assert [X[c].nunique() for c in X.columns] == [3, 3, 2, 3, 4, 2]
	assert y.value_counts().to_dict() == {"0": 290, "1": 142}


def test_produits_cartesiens_car_complet_krkopt_incomplet():
	X_car, _ = charger_jeu("car")
	assert math.prod(X_car[c].nunique() for c in X_car.columns) == len(X_car.drop_duplicates()) == 1728
	X_kr, _ = charger_jeu("krkopt")
	assert math.prod(X_kr[c].nunique() for c in X_kr.columns) == 65536
	assert len(X_kr.drop_duplicates()) == 28056


@pytest.mark.parametrize("nom", NOMS)
def test_plis_figes_stratifies(nom):
	_, y = charger_jeu(nom)
	plis = charger_plis(nom, y, dossier=DOSSIER_PLIS)
	assert len(plis) == 10
	effectifs = pd.DataFrame({k: y.iloc[evalues].value_counts() for k, (_, evalues) in enumerate(plis)}).fillna(0)
	assert ((effectifs.max(axis=1) - effectifs.min(axis=1)) <= 1).all()


def test_copies_et_plis_sans_retour_chariot():
	fichiers = sorted(DOSSIER_COPIES.iterdir()) + sorted(DOSSIER_PLIS.iterdir())
	assert len(fichiers) == 19 + 17
	avec_cr = [f.relative_to(DOSSIER_COPIES.parent.parent).as_posix() for f in fichiers if b"\r" in f.read_bytes()]
	assert avec_cr == []


def test_jamais_regeneres(tmp_path):
	(tmp_path / "car.csv").write_text("deja la")
	with pytest.raises(FileExistsError):
		figer_plis(["car"], dossier=tmp_path)
	with pytest.raises(FileExistsError):
		figer_jeux(dossier=tmp_path)
