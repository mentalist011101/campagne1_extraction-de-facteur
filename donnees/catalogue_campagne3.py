"""Campagne 3 : 17 jeux (groupes C et N), copies figées et plis.

Liste et critères : experiences/campagne3_jeux.yaml et DECISIONS.md (2026-12-07), fixés avant la lecture des
résultats de l'ablation exploratoire de la campagne 2.
Source OpenML (https://www.openml.org) : fichier ARFF de la version retenue (somme MD5 contrôlée contre la
description OpenML), lu une seule fois par le lecteur liac-arff de scikit-learn et écrit en CSV avec toutes ses
colonnes ; types des variables lus dans `api/v1/json/data/features/<id>`.
monks-2 : fichier monks-2.test de l'archive UCI « MONK's Problems », copié tel quel (432 combinaisons).
"""

import hashlib
import io
import warnings
import zipfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from sklearn.externals import _arff
from sklearn.model_selection import StratifiedKFold

from donnees.catalogue import API_OPENML, DOSSIER_DONNEES, _lire_json, _lire_octets, _sha256

CHEMIN_JEUX = DOSSIER_DONNEES.parent / "experiences" / "campagne3_jeux.yaml"
DOSSIER_COPIES = DOSSIER_DONNEES / "brutes" / "campagne3"
CHEMIN_VARIABLES = DOSSIER_COPIES / "variables.csv"
CHEMIN_SOURCES = DOSSIER_COPIES / "sources.csv"
DOSSIER_PLIS = DOSSIER_DONNEES / "decoupages" / "campagne3"
URL_MONKS = "https://archive.ics.uci.edu/static/public/70/monk+s+problems.zip"
# monks.names : classe, a1 à a6, identifiant
COLONNES_MONKS = ["class", "a1", "a2", "a3", "a4", "a5", "a6", "id"]


@dataclass(frozen=True)
class JeuC3:
	nom: str
	groupe: str
	source: str
	n: int
	classes: int
	id_openml: int | None = None
	version: int | None = None
	fichier: str | None = None
	colonnes_retirees: dict[str, str] = field(default_factory=dict)
	exception_taille: bool = False


def lire_jeux(chemin: Path = CHEMIN_JEUX) -> list[JeuC3]:
	contenu = yaml.safe_load(chemin.read_text(encoding="utf-8"))
	return [JeuC3(groupe=groupe, **jeu) for groupe, jeux in contenu["groupes"].items() for jeu in jeux]


def figer_jeux(dossier: Path = DOSSIER_COPIES) -> None:
	"""Télécharge les 17 jeux et écrit <jeu>.csv (ou monks-2.test), variables.csv et sources.csv."""
	if dossier.exists() and any(dossier.iterdir()):
		raise FileExistsError(f"{dossier} n'est pas vide : les copies figées ne sont jamais remplacées.")
	dossier.mkdir(parents=True, exist_ok=True)
	# Fins de ligne LF sur toutes les machines : les SHA-256 de sources.csv portent sur les octets (.gitattributes)
	variables, sources = [], []
	for jeu in lire_jeux():
		chemin = dossier / _nom_fichier(jeu)
		source = _figer_depuis_openml(jeu, chemin, variables) if jeu.source == "openml" else _figer_monks(jeu, chemin, variables)
		sources.append(source | {"fichier": chemin.name, "sha256": _sha256(chemin)})
	pd.DataFrame(variables).to_csv(dossier / CHEMIN_VARIABLES.name, index=False, lineterminator="\n")
	pd.DataFrame(sources).to_csv(dossier / CHEMIN_SOURCES.name, index=False, lineterminator="\n")


def chemin_copie(nom: str) -> Path:
	return DOSSIER_COPIES / _nom_fichier(_jeu(nom))


def lire_variables(nom: str) -> pd.DataFrame:
	table = pd.read_csv(CHEMIN_VARIABLES, keep_default_na=False)
	return table[table["jeu"] == nom].reset_index(drop=True)


def charger_jeu(nom: str) -> tuple[pd.DataFrame, pd.Series]:
	"""X (sans les colonnes retirées ; manquant = NaN ; numériques en float) et y (libellés en texte)."""
	jeu = _jeu(nom)
	variables = lire_variables(nom)
	table = _lire_copie(jeu)
	gardees = variables[(variables["role"] == "variable") & ~variables["variable"].isin(jeu.colonnes_retirees)]
	X = table[gardees["variable"].tolist()].copy()
	for colonne in gardees.loc[gardees["type"] == "numerique", "variable"]:
		X[colonne] = pd.to_numeric(X[colonne]).astype(float)
	classe = variables.loc[variables["role"] == "classe", "variable"].item()
	return X, table[classe].astype(str)


def figer_plis(noms: list[str] | None = None, dossier: Path = DOSSIER_PLIS) -> None:
	"""10 plis stratifiés (random_state=42) sur chaque jeu entier, comme en campagne 1, écrits une fois pour toutes."""
	dossier.mkdir(parents=True, exist_ok=True)
	for nom in noms or [jeu.nom for jeu in lire_jeux()]:
		chemin = dossier / f"{nom}.csv"
		if chemin.exists():
			raise FileExistsError(f"{chemin} existe déjà : les plis ne sont jamais régénérés.")
		X, y = charger_jeu(nom)
		decoupeur = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
		with warnings.catch_warnings(record=True) as avertissements:
			warnings.simplefilter("always")
			decoupage = list(decoupeur.split(X, y))
		for avertissement in avertissements:
			print(f"SIGNALÉ {nom} : {avertissement.message}")
		lignes = [
			{"indice": int(i), "pli": numero_pli, "classe": y.iloc[i]}
			for numero_pli, (_, evalues) in enumerate(decoupage) for i in evalues
		]
		pd.DataFrame(lignes).to_csv(chemin, index=False, lineterminator="\n")


def _figer_depuis_openml(jeu: JeuC3, chemin: Path, variables: list[dict]) -> dict:
	description = _lire_json(f"{API_OPENML}/data/{jeu.id_openml}")["data_set_description"]
	if int(description["version"]) != jeu.version:
		raise ValueError(f"{jeu.nom} : version OpenML {description['version']}, attendue {jeu.version}")
	octets = _lire_octets(description["url"])
	if hashlib.md5(octets).hexdigest() != description["md5_checksum"]:
		raise ValueError(f"{jeu.nom} : somme MD5 du fichier ARFF différente de celle de la description OpenML")
	contenu = _arff.loads(octets.decode("utf-8"))
	table = pd.DataFrame(contenu["data"], columns=[nom for nom, _ in contenu["attributes"]])
	table.to_csv(chemin, index=False, na_rep="?", lineterminator="\n")
	caracteristiques = _lire_json(f"{API_OPENML}/data/features/{jeu.id_openml}")["data_features"]["feature"]
	if [c["name"] for c in caracteristiques] != list(table.columns):
		raise ValueError(f"{jeu.nom} : colonnes du fichier ARFF différentes des caractéristiques OpenML")
	for c in caracteristiques:
		if c["data_type"] not in ("numeric", "nominal"):
			print(f"SIGNALÉ {jeu.nom} : « {c['name']} » de type OpenML {c['data_type']}")
		ignoree = c["is_ignore"] == "true" or c["is_row_identifier"] == "true"
		variables.append({
			"jeu": jeu.nom, "variable": c["name"],
			"type": "numerique" if c["data_type"] == "numeric" else "categorielle",
			"role": "classe" if c["name"] == description["default_target_attribute"] else "variable",
			"ignoree_openml": "oui" if ignoree else "non",
		})
	return {
		"jeu": jeu.nom, "source": f"OpenML {description['name']} version {description['version']}",
		"id_openml": jeu.id_openml, "nom_openml": description["name"], "version": int(description["version"]),
		"licence": description.get("licence", ""), "url": description["url"], "md5_openml": description["md5_checksum"],
		"date_telechargement": date.today().isoformat(),
	}


def _figer_monks(jeu: JeuC3, chemin: Path, variables: list[dict]) -> dict:
	archive = _lire_octets(URL_MONKS)
	chemin.write_bytes(zipfile.ZipFile(io.BytesIO(archive)).read(jeu.fichier))
	for colonne in COLONNES_MONKS:
		variables.append({
			"jeu": jeu.nom, "variable": colonne, "type": "categorielle",
			"role": "classe" if colonne == "class" else "variable", "ignoree_openml": "non",
		})
	return {
		"jeu": jeu.nom, "source": f"UCI MONK's Problems, {jeu.fichier}", "id_openml": "", "nom_openml": "",
		"version": "", "licence": "", "url": URL_MONKS, "md5_openml": "",
		"date_telechargement": date.today().isoformat(),
	}


def _lire_copie(jeu: JeuC3) -> pd.DataFrame:
	if jeu.source == "uci":
		return pd.read_csv(chemin_copie(jeu.nom), sep=r"\s+", header=None, names=COLONNES_MONKS, dtype=str)
	return pd.read_csv(chemin_copie(jeu.nom), dtype=str, keep_default_na=False, na_values=["?"])


def _nom_fichier(jeu: JeuC3) -> str:
	return jeu.fichier if jeu.source == "uci" else f"{jeu.nom}.csv"


def _jeu(nom: str) -> JeuC3:
	return next(jeu for jeu in lire_jeux() if jeu.nom == nom)
