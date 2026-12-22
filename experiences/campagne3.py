"""Campagne 3 : S5 et COMB détectent-ils les erreurs d'un modèle figé (MLP, RF) ? 17 jeux (groupes C et N), 10 plis.

Définitions, hypothèses H15 à H18 et règles d'analyse : DECISIONS.md (2026-12-22). Protocole de la campagne 2
inchangé (experiences/campagne2.py) : pli k, test = pli k, V = plis k+1 et k+2 (mod 10), apprentissage = les 7 autres,
plis figés de donnees/decoupages/campagne3/. Par pli : pli_k_V.csv (scores sur V, v exclu de ses voisins), puis
pli_k.csv (objets de test) ; un pli est calculé quand pli_k.csv existe. GreConD au-delà de delai_grecond_s : abandon.

Lancement : python -m experiences.campagne3 --config experiences/campagne3.yaml [--arreter-apres N] [--assembler]
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from donnees.catalogue import charger_plis, decouper_campagne2
from donnees.catalogue_campagne3 import DOSSIER_PLIS, charger_jeu, lire_jeux, lire_variables
from experiences.campagne1 import _decrire_machine, _ecrire_atomique
from experiences.campagne2 import COLONNES_OBJET as COLONNES_CAMPAGNE2
from experiences.campagne2 import NB_PLIS, TYPES_TEXTE, Config, _statut, lire_config
from experiences.scores_campagne3 import comb, eknn_sur_V, repartition_V, s5, s5_sur_V
from m1_binarisation.binarisation import apprendre_binarisation, binariser_jeu
from m2_facteurs.grecond import DelaiDepasse, grecond
from m5_confrontation.references import eknn_betp, msp, trust_score
from m5_confrontation.score_structurel import calculer_scores, couverture, preparer_score, similarites_jaccard
from modeles_ml.modeles_controles import entrainer_modeles, predire

COLONNES_OBJET = [
	*COLONNES_CAMPAGNE2, "S5", "k_eff_S5", "F_msp", "F_S5", "F_eknn", "COMB_msp_S5", "COMB_msp_eknn", "groupe",
]
COLONNES_V = ["jeu", "pli", "modele", "indice", "y", "y_pred", "msp", "S5", "k_eff_S5", "eknn"]
COMPRESSION = {"method": "gzip", "mtime": 0}


def lancer(config: Config, arreter_apres: int | None = None) -> dict[str, int]:
	"""Calcule les plis manquants ; s'arrête après arreter_apres plis calculés (essai de durée, test de reprise)."""
	trace = _decrire_machine()
	groupes = {jeu.nom: jeu.groupe for jeu in lire_jeux()}
	comptes = {"calcules": 0, "sautes": 0}
	for nom in config.jeux:
		dossier = config.dossier_resultats / nom
		if (dossier / "abandon.csv").exists():
			print(f"{nom} : abandonné lors d'une session précédente, sauté", flush=True)
			continue
		X, y = charger_jeu(nom)
		types = lire_variables(nom).set_index("variable")["type"].to_dict()
		classes = sorted(y.unique())
		for k, decoupage in enumerate(decouper_campagne2(charger_plis(nom, y, DOSSIER_PLIS))):
			chemin = dossier / f"pli_{k}.csv"
			if chemin.exists():
				comptes["sautes"] += 1
				print(f"{nom} pli {k} : sauté (déjà calculé)", flush=True)
				continue
			if arreter_apres is not None and comptes["calcules"] >= arreter_apres:
				assembler(config)
				return comptes
			debut = time.perf_counter()
			try:
				test, V = calculer_pli(nom, k, X, y, types, classes, decoupage, config, groupes[nom])
			except DelaiDepasse as erreur:
				_ecrire_atomique(pd.DataFrame([{
					"jeu": nom, "pli": k, "duree_s": round(erreur.duree_s, 1), "nb_facteurs": erreur.nb_facteurs,
					"raison": f"GreConD au-delà de {config.delai_grecond_s:.0f} s",
				}]), dossier / "abandon.csv")
				print(f"{nom} pli {k} : ABANDON du jeu ({erreur})", flush=True)
				break
			date = datetime.now().isoformat(timespec="seconds")
			_ecrire_atomique(V, dossier / f"pli_{k}_V.csv")
			_ecrire_atomique(test.assign(**trace, date_calcul=date), chemin)
			comptes["calcules"] += 1
			print(f"{nom} pli {k} : calculé en {time.perf_counter() - debut:.1f} s "
				f"({int(test['nb_facteurs'].iloc[0])} facteurs, MLP {int(test['n_iter_mlp'].iloc[0])} itérations)", flush=True)
	assembler(config)
	return comptes


def calculer_pli(nom, k, X, y, types, classes, decoupage, config: Config, groupe: str) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""(objets de test, objets de V), une ligne par objet et par modèle. Les classes du test ne servent qu'aux colonnes
	y et erreur. Lève DelaiDepasse si GreConD dépasse config.delai_grecond_s."""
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
	C_V = couverture(facteurs, I["V"])
	similarites_VV = similarites_jaccard(C_V, C_V)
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
		"part_facteurs_1_attribut": float(np.mean([f.intention.sum() == 1 for f in facteurs])),
		"part_variables_seuils": len(binarisation.seuils) / len(binarisation.colonnes),
		"nb_colonnes_vides": len(controles.colonnes_vides), "colonnes_vides": ";".join(controles.colonnes_vides),
		"nb_variables_pretraitees": Z["app"].shape[1], "n_iter_mlp": controles.modeles["MLP"].n_iter_,
		"temps_binarisation_s": round(temps_binarisation, 3), "temps_grecond_s": round(temps_grecond, 3),
		"temps_modeles_s": round(temps_modeles, 3),
	}
	tables_test, tables_V = [], []
	for modele in config.modeles:
		debut = time.perf_counter()
		y_pred, probabilites = predire(controles, modele, Xp["test"])
		scores = calculer_scores(preparation, yp["V"], y_pred, yp["app"])
		S5, k_eff = s5(preparation.similarites, yp["V"], y_pred)
		temps_score = temps_preparation + time.perf_counter() - debut
		debut = time.perf_counter()
		references = {
			"msp": msp(probabilites),
			"trust": trust_score(Z["app"], yp["app"], Z["test"], y_pred),
			"eknn": eknn_betp(Z["V"], yp["V"], Z["test"], y_pred, classes),
		}
		temps_references = time.perf_counter() - debut
		debut = time.perf_counter()
		y_pred_V, probabilites_V = predire(controles, modele, Xp["V"])
		S5_V, k_eff_V = s5_sur_V(similarites_VV, yp["V"], y_pred_V)
		sur_V = {"msp": msp(probabilites_V), "S5": S5_V, "eknn": eknn_sur_V(Z["V"], yp["V"], y_pred_V, classes)}
		F = {f"F_{score}": repartition_V(sur_V[score], valeurs)
			for score, valeurs in (("msp", references["msp"]), ("S5", S5), ("eknn", references["eknn"]))}
		temps_V = time.perf_counter() - debut
		tables_test.append(pd.DataFrame({
			"jeu": nom, "pli": k, "modele": modele, "indice": parties["test"], "y": yp["test"], "y_pred": y_pred,
			"erreur": (y_pred != yp["test"]).astype(int), **references,
			"S1": scores.S1, "S2": scores.S2, "S3": scores.S3, "S4": scores.S4, "u_prime": scores.u,
			"D": scores.D, "r": scores.r, "s": scores.s, "S5": S5, "k_eff_S5": k_eff, **F,
			"COMB_msp_S5": comb(sur_V["msp"], references["msp"], sur_V["S5"], S5),
			"COMB_msp_eknn": comb(sur_V["msp"], references["msp"], sur_V["eknn"], references["eknn"]),
			"groupe": groupe,
		}).assign(**commun, avertissements_convergence=controles.avertissements_convergence[modele],
			temps_score_s=round(temps_score, 3), temps_references_s=round(temps_references, 3),
			temps_scores_V_s=round(temps_V, 3)))
		tables_V.append(pd.DataFrame({
			"jeu": nom, "pli": k, "modele": modele, "indice": parties["V"], "y": yp["V"], "y_pred": y_pred_V,
			"msp": sur_V["msp"], "S5": S5_V, "k_eff_S5": k_eff_V, "eknn": sur_V["eknn"],
		}))
	return pd.concat(tables_test, ignore_index=True), pd.concat(tables_V, ignore_index=True)


def assembler(config: Config) -> pd.DataFrame:
	"""campagne3_par_objet.csv.gz, campagne3_V.csv.gz (gzip, colonnes complètes) et campagne3_par_jeu.csv (statut et
	comptes par jeu et modèle). Les pli_k.csv et pli_k_V.csv restent non compressés."""
	lire = dict(dtype=TYPES_TEXTE, float_precision="round_trip")
	groupes = {jeu.nom: jeu.groupe for jeu in lire_jeux()}
	tests, sur_V = [], []
	for nom in config.jeux:
		for k in range(NB_PLIS):
			chemin = config.dossier_resultats / nom / f"pli_{k}.csv"
			if chemin.exists():
				tests.append(pd.read_csv(chemin, **lire))
				sur_V.append(pd.read_csv(chemin.with_name(f"pli_{k}_V.csv"), **lire))
	par_objet = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame(columns=[*COLONNES_OBJET, "nb_facteurs"])
	par_objet_V = pd.concat(sur_V, ignore_index=True) if sur_V else pd.DataFrame(columns=COLONNES_V)
	config.dossier_resultats.mkdir(parents=True, exist_ok=True)
	# gzip (taille sous la limite de 100 Mo de GitHub) ; mtime=0 : même contenu, mêmes octets
	for table, nom_fichier in ((par_objet, "campagne3_par_objet.csv.gz"), (par_objet_V, "campagne3_V.csv.gz")):
		table.to_csv(config.dossier_resultats / nom_fichier, index=False, lineterminator="\n", compression=COMPRESSION)
	lignes = []
	for nom in config.jeux:
		du_jeu = par_objet[par_objet["jeu"] == nom]
		statut = _statut(config.dossier_resultats / nom, du_jeu)
		for modele in config.modeles:
			objets = du_jeu[du_jeu["modele"] == modele]
			lignes.append({
				"jeu": nom, "groupe": groupes[nom], "modele": modele, "statut": statut, "nb_plis": objets["pli"].nunique(),
				"nb_objets": len(objets), "nb_erreurs": int(objets["erreur"].sum()),
				"nb_correctes": int((objets["erreur"] == 0).sum()),
				"nb_D_inf_1": int((objets["D"] < 1).sum()), "nb_D_nul": int((objets["D"] == 0).sum()),
				"nb_facteurs_moyen": objets.groupby("pli")["nb_facteurs"].first().mean() if len(objets) else np.nan,
			})
	par_jeu = pd.DataFrame(lignes)
	par_jeu.to_csv(config.dossier_resultats / "campagne3_par_jeu.csv", index=False)
	return par_jeu


def main() -> None:
	parseur = argparse.ArgumentParser(description="Campagne 3 : détection d'erreurs par S5 et COMB")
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


if __name__ == "__main__":
	main()
