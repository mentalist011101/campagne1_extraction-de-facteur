"""Campagne 2 : le score structurel détecte-t-il les erreurs d'un modèle figé (MLP, RF) ? 19 jeux, 10 plis.

Protocole, scores et hypothèses H11 à H14 : docs/instructions_campagne2.md et DECISIONS.md (campagne 2).
Pli k : test = pli k, V = plis k+1 et k+2 (mod 10), apprentissage = les 7 autres (plis figés de la campagne 1).
Chaque pli est écrit dès qu'il est fini (resultats/campagne2/<jeu>/pli_<k>.csv, une ligne par objet de test et
par modèle) ; au redémarrage, un pli déjà écrit est sauté. GreConD au-delà de delai_grecond_s : jeu abandonné.

Lancement : python -m experiences.campagne2 --config experiences/campagne2.yaml [--arreter-apres N] [--assembler]
"""

import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from donnees.catalogue import charger_jeu, charger_plis, decouper_campagne2, lire_variables
from experiences.campagne1 import RACINE, _decrire_machine, _ecrire_atomique
from m1_binarisation.binarisation import apprendre_binarisation, binariser_jeu
from m2_facteurs.grecond import DelaiDepasse, grecond
from m5_confrontation.references import eknn_betp, msp, trust_score
from m5_confrontation.score_structurel import calculer_scores, preparer_score
from modeles_ml.modeles_controles import GRAINE, NOMS_MODELES, entrainer_modeles, predire

NB_PLIS = 10
COLONNES_OBJET = [
	"jeu", "pli", "modele", "indice", "y", "y_pred", "erreur", "msp", "trust", "eknn",
	"S1", "S2", "S3", "S4", "u_prime", "D", "r", "s",
]
TYPES_TEXTE = {"y": str, "y_pred": str, "colonnes_vides": str}


@dataclass(frozen=True)
class Config:
	jeux: list[str]
	modeles: list[str]
	graine: int
	delai_grecond_s: float
	dossier_resultats: Path


def lire_config(chemin: Path) -> Config:
	"""La clé module, lue par session_kaggle.py, est ignorée ici."""
	contenu = yaml.safe_load(Path(chemin).read_text(encoding="utf-8"))
	if contenu["modeles"] != list(NOMS_MODELES):
		raise ValueError(f"Liste fermée des modèles : {list(NOMS_MODELES)}, reçu {contenu['modeles']}")
	if contenu["graine"] != GRAINE:
		raise ValueError(f"Graine fixée à {GRAINE} dans modeles_ml/modeles_controles.py, reçu {contenu['graine']}")
	dossier = Path(contenu["dossier_resultats"])
	return Config(
		jeux=contenu["jeux"], modeles=contenu["modeles"], graine=contenu["graine"],
		delai_grecond_s=float(contenu["delai_grecond_s"]),
		dossier_resultats=dossier if dossier.is_absolute() else RACINE / dossier,
	)


def lancer(config: Config, arreter_apres: int | None = None) -> dict[str, int]:
	"""Calcule les plis manquants ; s'arrête après arreter_apres plis calculés (test de reprise)."""
	trace = _decrire_machine()
	comptes = {"calcules": 0, "sautes": 0}
	for nom in config.jeux:
		dossier = config.dossier_resultats / nom
		if (dossier / "abandon.csv").exists():
			print(f"{nom} : abandonné lors d'une session précédente, sauté", flush=True)
			continue
		X, y = charger_jeu(nom)
		types = lire_variables(nom).set_index("variable")["type"].to_dict()
		# Ω : les classes du jeu entier (des libellés, pas une fuite) ; M = len(classes) pour le k-NN évidentiel
		classes = sorted(y.unique())
		for k, decoupage in enumerate(decouper_campagne2(charger_plis(nom, y))):
			chemin = dossier / f"pli_{k}.csv"
			if chemin.exists():
				comptes["sautes"] += 1
				print(f"{nom} pli {k} : sauté (déjà calculé)", flush=True)
				continue
			if arreter_apres is not None and comptes["calcules"] >= arreter_apres:
				return comptes
			debut = time.perf_counter()
			try:
				lignes = calculer_pli(nom, k, X, y, types, classes, decoupage, config)
			except DelaiDepasse as erreur:
				_ecrire_atomique(pd.DataFrame([{
					"jeu": nom, "pli": k, "duree_s": round(erreur.duree_s, 1), "nb_facteurs": erreur.nb_facteurs,
					"raison": f"GreConD au-delà de {config.delai_grecond_s:.0f} s",
				}]), dossier / "abandon.csv")
				print(f"{nom} pli {k} : ABANDON du jeu ({erreur})", flush=True)
				break
			_ecrire_atomique(lignes.assign(**trace, date_calcul=datetime.now().isoformat(timespec="seconds")), chemin)
			comptes["calcules"] += 1
			print(f"{nom} pli {k} : calculé en {time.perf_counter() - debut:.1f} s "
				f"({int(lignes['nb_facteurs'].iloc[0])} facteurs)", flush=True)
	assembler(config)
	return comptes


def calculer_pli(nom, k, X, y, types, classes, decoupage, config: Config) -> pd.DataFrame:
	"""Une ligne par objet de test et par modèle. Lève DelaiDepasse si GreConD dépasse config.delai_grecond_s.

	Les classes du test ne servent qu'aux colonnes y et erreur. temps_score_s : partie facteurs commune
	(preparer_score) plus calculer_scores du modèle ; temps_references_s : MSP, trust score et k-NN évidentiel.
	"""
	parties = {"app": decoupage.apprentissage, "V": decoupage.validation, "test": decoupage.test}
	Xp = {partie: X.iloc[indices] for partie, indices in parties.items()}
	yp = {partie: y.iloc[indices].to_numpy() for partie, indices in parties.items()}
	debut = time.perf_counter()
	binarisation = apprendre_binarisation(Xp["app"], types)
	I = {partie: binariser_jeu(Xp[partie], binarisation) for partie in parties}
	temps_binarisation = time.perf_counter() - debut
	debut = time.perf_counter()
	facteurs = grecond(I["app"], delai_max_s=config.delai_grecond_s).facteurs
	temps_grecond = time.perf_counter() - debut
	debut = time.perf_counter()
	preparation = preparer_score(facteurs, yp["app"], I["V"], yp["V"], I["test"])
	temps_preparation = time.perf_counter() - debut
	debut = time.perf_counter()
	controles = entrainer_modeles(Xp["app"], yp["app"], types)
	temps_modeles = time.perf_counter() - debut
	Z = {partie: controles.pretraitement.transform(Xp[partie]) for partie in parties}
	commun = {
		"n_app": len(parties["app"]), "n_val": len(parties["V"]), "n_test": len(parties["test"]),
		"nb_attributs": len(binarisation.noms), "nb_constants": binarisation.nb_constants,
		"nb_fusions": binarisation.nb_fusions, "nb_facteurs": len(facteurs),
		"nb_facteurs_egalite": preparation.nb_facteurs_egalite,
		"nb_colonnes_vides": len(controles.colonnes_vides), "colonnes_vides": ";".join(controles.colonnes_vides),
		"nb_variables_pretraitees": Z["app"].shape[1], "n_iter_mlp": controles.modeles["MLP"].n_iter_,
		"temps_binarisation_s": round(temps_binarisation, 3), "temps_grecond_s": round(temps_grecond, 3),
		"temps_modeles_s": round(temps_modeles, 3),
	}
	tables = []
	for modele in config.modeles:
		debut = time.perf_counter()
		y_pred, probabilites = predire(controles, modele, Xp["test"])
		scores = calculer_scores(preparation, yp["V"], y_pred, yp["app"])
		temps_score = temps_preparation + time.perf_counter() - debut
		debut = time.perf_counter()
		references = {
			"msp": msp(probabilites),
			"trust": trust_score(Z["app"], yp["app"], Z["test"], y_pred),
			"eknn": eknn_betp(Z["V"], yp["V"], Z["test"], y_pred, classes),
		}
		temps_references = time.perf_counter() - debut
		tables.append(pd.DataFrame({
			"jeu": nom, "pli": k, "modele": modele, "indice": parties["test"], "y": yp["test"], "y_pred": y_pred,
			"erreur": (y_pred != yp["test"]).astype(int), **references,
			"S1": scores.S1, "S2": scores.S2, "S3": scores.S3, "S4": scores.S4, "u_prime": scores.u,
			"D": scores.D, "r": scores.r, "s": scores.s,
		}).assign(**commun, avertissements_convergence=controles.avertissements_convergence[modele],
			temps_score_s=round(temps_score, 3), temps_references_s=round(temps_references, 3)))
	return pd.concat(tables, ignore_index=True)


def assembler(config: Config) -> pd.DataFrame:
	"""campagne2_par_objet.csv (tous les plis) et campagne2_par_jeu.csv (statut et comptes par jeu et modèle)."""
	plis = [pd.read_csv(chemin, dtype=TYPES_TEXTE, float_precision="round_trip") for nom in config.jeux
		for chemin in sorted((config.dossier_resultats / nom).glob("pli_*.csv"))]
	par_objet = pd.concat(plis, ignore_index=True) if plis else pd.DataFrame(columns=[*COLONNES_OBJET, "nb_facteurs"])
	config.dossier_resultats.mkdir(parents=True, exist_ok=True)
	par_objet.to_csv(config.dossier_resultats / "campagne2_par_objet.csv", index=False)
	lignes = []
	for nom in config.jeux:
		du_jeu = par_objet[par_objet["jeu"] == nom]
		statut = _statut(config.dossier_resultats / nom, du_jeu)
		for modele in config.modeles:
			objets = du_jeu[du_jeu["modele"] == modele]
			lignes.append({
				"jeu": nom, "modele": modele, "statut": statut, "nb_plis": objets["pli"].nunique(),
				"nb_objets": len(objets), "nb_erreurs": int(objets["erreur"].sum()),
				"nb_correctes": int((objets["erreur"] == 0).sum()),
				"nb_D_inf_1": int((objets["D"] < 1).sum()), "nb_D_nul": int((objets["D"] == 0).sum()),
				"nb_facteurs_moyen": objets.groupby("pli")["nb_facteurs"].first().mean() if len(objets) else np.nan,
			})
	par_jeu = pd.DataFrame(lignes)
	par_jeu.to_csv(config.dossier_resultats / "campagne2_par_jeu.csv", index=False)
	return par_jeu


def main() -> None:
	parseur = argparse.ArgumentParser(description="Campagne 2 : détection d'erreurs par le score structurel")
	parseur.add_argument("--config", required=True, type=Path)
	parseur.add_argument("--arreter-apres", type=int, default=None, help="arrêt après N plis calculés")
	parseur.add_argument("--assembler", action="store_true", help="assembler seulement, sans calcul")
	arguments = parseur.parse_args()
	config = lire_config(arguments.config)
	if arguments.assembler:
		assembler(config)
		return
	comptes = lancer(config, arguments.arreter_apres)
	print(f"\nPlis calculés : {comptes['calcules']}, sautés : {comptes['sautes']}")


def _statut(dossier: Path, du_jeu: pd.DataFrame) -> str:
	if (dossier / "abandon.csv").exists():
		return "abandonne"
	if du_jeu["pli"].nunique() < NB_PLIS:
		return "incomplet"
	return "termine"


if __name__ == "__main__":
	main()
