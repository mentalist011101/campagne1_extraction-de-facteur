"""Complément exploratoire de la campagne 2 — exploratoire, non pré-inscrit (demande de l'étudiant, 2026-12-19).

1. E3t (signatures, Jaccard, Laplace pondéré) et E1t (k-NN évidentiel sur attributs binaires) avec TOUS les voisins
   à égalité avec le 10e : k effectif variable, indépendant de l'ordre de V.
2. Comparaisons appariées par jeu et par modèle : E3 − msp, E3t − msp, E3 − eknn, E3t − eknn, E1 − msp.
3. Combinaison fixée a priori : moyenne des rangs de msp et de E3t sur tout le test du jeu (rang poolé), puis AUROC ;
   combinaison − msp, combinaison − E3t.
4. Ventilation de E0 → E1 et de E3 → E4 par jeu, avec la part des variables découpées par seuils (M1).
Mêmes jeux retenus, même garde de reproduction que lancer.py (nb_facteurs, D, S2), plus E3 identique à
exploratoire_par_objet.csv. Aucun p.

Lancement : python -m experiences.exploratoire_c2.complement [--dossier resultats/campagne2]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from donnees.catalogue import charger_jeu, charger_plis, decouper_campagne2, lire_variables
from experiences.campagne1 import RACINE
from experiences.exploratoire_c2.lancer import (
	DOSSIER_CAMPAGNE2, K, STATUT, ReproductionEchouee, lire_par_objet, lire_retenus, verifier_reproduction,
)
from experiences.exploratoire_c2.voisinages import (
	distances_binaires, eknn_betp_masque, laplace_masque, laplace_voisins, plus_similaires, voisins_avec_egalites,
)
from m1_binarisation.binarisation import Binarisation, apprendre_binarisation, binariser_jeu
from m2_facteurs.grecond import grecond
from m5_confrontation.score_structurel import calculer_scores, preparer_score
from modeles_ml.modeles_controles import NOMS_MODELES

SCORES = ["msp", "E0", "E1", "E1t", "E3", "E3t", "E4", "combinaison"]
PAIRES = [("msp", "E3"), ("msp", "E3t"), ("E0", "E3"), ("E0", "E3t"), ("msp", "E1"),
	("E3", "E3t"), ("E1", "E1t"), ("msp", "combinaison"), ("E3t", "combinaison")]


def part_variables_seuils(binarisation: Binarisation) -> float:
	"""Part des variables binarisées par seuils (interordinale) parmi les variables du jeu."""
	return len(binarisation.seuils) / len(binarisation.colonnes)


def combinaison_rangs(msp: np.ndarray, e3t: np.ndarray) -> np.ndarray:
	"""Moyenne des rangs (ex-aequo : rang moyen) des deux scores ; valeur basse = erreur, comme chacun d'eux."""
	return (rankdata(msp) + rankdata(e3t)) / 2


def differences_appariees(table: pd.DataFrame, paires: list[tuple[str, str]]) -> pd.DataFrame:
	"""Par modèle, sur les jeux retenus : médiane de (vers − de), victoires, défaites, égalités. Aucun p."""
	lignes = []
	for modele in NOMS_MODELES:
		retenue = table[(table["modele"] == modele) & table["retenu"]]
		for depart, arrivee in paires:
			if retenue.empty:
				continue
			d = retenue[arrivee] - retenue[depart]
			lignes.append({
				"modele": modele, "de": depart, "vers": arrivee, "nb_jeux": len(retenue),
				"mediane_difference": d.median(), "victoires": int((d > 0).sum()), "defaites": int((d < 0).sum()),
				"egalites": int((d == 0).sum()),
			})
	return pd.DataFrame(lignes)


def calculer_jeu(nom: str, du_jeu: pd.DataFrame, exploratoire: pd.DataFrame) -> tuple[pd.DataFrame, list[float]]:
	X, y = charger_jeu(nom)
	types = lire_variables(nom).set_index("variable")["type"].to_dict()
	classes = sorted(y.unique())
	lignes, parts = [], []
	for k, decoupage in enumerate(decouper_campagne2(charger_plis(nom, y))):
		par_objet, part = calculer_pli(nom, k, X, y, types, classes, decoupage, du_jeu[du_jeu["pli"] == k],
			exploratoire[exploratoire["pli"] == k])
		lignes.append(par_objet)
		parts.append(part)
	return pd.concat(lignes, ignore_index=True), parts


def calculer_pli(nom, k, X, y, types, classes, decoupage, du_pli, explo_pli) -> tuple[pd.DataFrame, float]:
	parties = {"app": decoupage.apprentissage, "V": decoupage.validation, "test": decoupage.test}
	Xp = {partie: X.iloc[indices] for partie, indices in parties.items()}
	yp = {partie: y.iloc[indices].to_numpy() for partie, indices in parties.items()}
	binarisation = apprendre_binarisation(Xp["app"], types)
	I = {partie: binariser_jeu(Xp[partie], binarisation) for partie in parties}
	facteurs = grecond(I["app"]).facteurs
	preparation = preparer_score(facteurs, yp["app"], I["V"], yp["V"], I["test"])
	sim = preparation.similarites
	masque_e3 = voisins_avec_egalites(-sim, K)
	distances = distances_binaires(I["test"], I["V"])
	masque_e1 = voisins_avec_egalites(distances, K)
	tables = []
	for modele in NOMS_MODELES:
		stocke = du_pli[du_pli["modele"] == modele].sort_values("indice")
		explo = explo_pli[explo_pli["modele"] == modele].sort_values("indice")
		if not (np.array_equal(stocke["indice"].to_numpy(), parties["test"])
				and np.array_equal(explo["indice"].to_numpy(), parties["test"])):
			raise ReproductionEchouee(f"{nom} pli {k} {modele} : objets de test différents des fichiers lus")
		y_pred = stocke["y_pred"].to_numpy()
		scores = calculer_scores(preparation, yp["V"], y_pred, yp["app"])
		verifier_reproduction(nom, k, modele, stocke, len(facteurs), scores.D, scores.S2)
		E3 = laplace_voisins(sim, plus_similaires(sim, K), yp["V"], y_pred)
		if not np.array_equal(E3, explo["E3"].to_numpy()):
			raise ReproductionEchouee(f"{nom} pli {k} {modele} : E3 différent de exploratoire_par_objet.csv")
		tables.append(pd.DataFrame({
			"jeu": nom, "pli": k, "modele": modele, "indice": parties["test"], "erreur": stocke["erreur"].to_numpy(),
			"msp": stocke["msp"].to_numpy(), "E0": stocke["eknn"].to_numpy(), "E1": explo["E1"].to_numpy(),
			"E1t": eknn_betp_masque(I["V"].astype(float), yp["V"], distances, masque_e1, y_pred, classes),
			"E3": E3, "E3t": laplace_masque(sim, masque_e3, yp["V"], y_pred), "E4": stocke["S2"].to_numpy(),
			"k_eff_E3t": masque_e3.sum(axis=1), "k_eff_E3t_positifs": (masque_e3 & (sim > 0)).sum(axis=1),
			"k_eff_E1t": masque_e1.sum(axis=1),
		}))
	return pd.concat(tables, ignore_index=True), part_variables_seuils(binarisation)


def tableau_auroc(lignes: pd.DataFrame, retenus: dict[str, list[str]]) -> pd.DataFrame:
	from experiences.analyse_campagne2 import auroc
	table = []
	for (jeu, modele), objets in lignes.groupby(["jeu", "modele"], sort=False):
		deux_classes = objets["erreur"].nunique() == 2
		table.append({"jeu": jeu, "modele": modele, "retenu": jeu in retenus[modele], "n": len(objets),
			"nb_erreurs": int(objets["erreur"].sum()),
			**{s: auroc(objets["erreur"], objets[s], -1) if deux_classes else np.nan for s in SCORES}})
	return pd.DataFrame(table)


def voisinages_par_jeu(lignes: pd.DataFrame) -> pd.DataFrame:
	"""k effectif de E3t et E1t (médiane, max) ; part des objets où le 10e voisin de E3t a une similarité nulle
	(moins de 10 voisins de similarité > 0 : E3t porte alors sur tous les voisins positifs, comme E4)."""
	objets = lignes[lignes["modele"] == NOMS_MODELES[0]]
	return objets.groupby("jeu", sort=False).agg(
		k_eff_E3t_median=("k_eff_E3t", "median"), k_eff_E3t_max=("k_eff_E3t", "max"),
		k_eff_E3t_positifs_median=("k_eff_E3t_positifs", "median"),
		part_10e_voisin_nul=("k_eff_E3t_positifs", lambda v: (v < K).mean()),
		k_eff_E1t_median=("k_eff_E1t", "median"), k_eff_E1t_max=("k_eff_E1t", "max"),
	).reset_index()


def ventilation(table: pd.DataFrame, parts: dict[str, float], retenus: dict[str, list[str]]) -> pd.DataFrame:
	jeux = [jeu for jeu in parts if any(jeu in retenus[m] for m in NOMS_MODELES)]
	lignes = []
	for jeu in jeux:
		ligne = {"jeu": jeu, "part_variables_seuils": parts[jeu]}
		for modele in NOMS_MODELES:
			auc = table[(table["jeu"] == jeu) & (table["modele"] == modele)].iloc[0]
			retenu = jeu in retenus[modele]
			for nom, valeur in [("E0", auc["E0"]), ("E1", auc["E1"]), ("E1-E0", auc["E1"] - auc["E0"]),
					("E3", auc["E3"]), ("E4", auc["E4"]), ("E4-E3", auc["E4"] - auc["E3"])]:
				ligne[f"{modele} {nom}"] = valeur if retenu else np.nan
		lignes.append(ligne)
	return pd.DataFrame(lignes)


def ecrire_rapport(sortie: Path, table, differences, voisinages, ventile, nb_plis: int, duree_s: float) -> None:
	from experiences.analyse_campagne1 import _tableau_md
	medianes = table[table["retenu"]].groupby("modele", sort=False)[SCORES].median().reset_index()
	parties = [
		f"# Complément exploratoire de la campagne 2 — {STATUT}",
		"Demandé par l'étudiant le 2026-12-19, après l'ablation (`rapport.md`). Aucune hypothèse testée, aucun p ; "
		"la combinaison (moyenne des rangs poolés de msp et de E3t) est fixée avant tout calcul.",
		f"**Garde de reproduction :** {nb_plis} plis recalculés ; nb_facteurs, D et S2 identiques à "
		"`campagne2_par_objet.csv`, E3 identique à `exploratoire_par_objet.csv`, pour chaque pli et chaque modèle. "
		f"Durée : {duree_s / 60:.1f} min.",
		"E3t et E1t : tous les voisins à égalité avec le 10e sont gardés (k effectif variable, indépendant de l'ordre "
		"de V). Si moins de 10 objets de V ont une similarité de signature > 0, le 10e voisin de E3t est nul et E3t "
		"porte sur tous les voisins positifs, comme E4.",
		"## AUROC médiane (jeux retenus)", _tableau_md(medianes),
		"## Comparaisons appariées (vers − de)", _tableau_md(differences),
	]
	for modele in NOMS_MODELES:
		retenue = table[(table["modele"] == modele) & table["retenu"]]
		parties += [f"## AUROC par jeu, {modele}", _tableau_md(retenue[["jeu", "n", "nb_erreurs", *SCORES]])]
	parties += [
		"## Taille effective des voisinages (19 jeux)", _tableau_md(voisinages),
		"## Ventilation de E0 → E1 et de E3 → E4 (jeux retenus ; vide si le jeu n'est pas retenu pour le modèle)",
		"part_variables_seuils : part des variables binarisées par seuils (interordinale, numérique à plus de 5 "
		"valeurs), moyenne sur les 10 plis ; les autres sont traitées comme catégorielles par M1.",
		_tableau_md(ventile),
	]
	(sortie / "rapport_complement.md").write_text("\n\n".join(parties) + "\n", encoding="utf-8")


def main() -> None:
	from experiences.campagne2 import lire_config
	parseur = argparse.ArgumentParser(description=f"Complément exploratoire de la campagne 2 ({STATUT})")
	parseur.add_argument("--dossier", type=Path, default=DOSSIER_CAMPAGNE2)
	parseur.add_argument("--sortie", type=Path, default=None, help="par défaut <dossier>/exploratoire")
	parseur.add_argument("--jeux", nargs="*", default=None)
	arguments = parseur.parse_args()
	sortie = arguments.sortie or arguments.dossier / "exploratoire"
	jeux = arguments.jeux or lire_config(RACINE / "experiences" / "campagne2.yaml").jeux
	par_objet = lire_par_objet(arguments.dossier)
	exploratoire = pd.read_csv(arguments.dossier / "exploratoire" / "exploratoire_par_objet.csv",
		usecols=["jeu", "pli", "modele", "indice", "E1", "E3"], float_precision="round_trip")
	retenus = lire_retenus(arguments.dossier, jeux)
	debut = time.perf_counter()
	lignes, parts = [], {}
	for nom in jeux:
		debut_jeu = time.perf_counter()
		par_jeu, parts_jeu = calculer_jeu(nom, par_objet[par_objet["jeu"] == nom], exploratoire[exploratoire["jeu"] == nom])
		lignes.append(par_jeu)
		parts[nom] = float(np.mean(parts_jeu))
		print(f"{nom} : 10 plis, garde de reproduction respectée ({time.perf_counter() - debut_jeu:.1f} s)", flush=True)
	duree = time.perf_counter() - debut
	lignes = pd.concat(lignes, ignore_index=True)
	lignes["combinaison"] = lignes.groupby(["jeu", "modele"], sort=False, group_keys=False).apply(
		lambda g: pd.Series(combinaison_rangs(g["msp"].to_numpy(), g["E3t"].to_numpy()), index=g.index))
	table = tableau_auroc(lignes, retenus)
	differences = differences_appariees(table, PAIRES)
	voisinages = voisinages_par_jeu(lignes)
	ventile = ventilation(table, parts, retenus)
	for nom_fichier, contenu in [("complement_par_objet.csv", lignes), ("complement_auroc_par_jeu.csv", table),
			("complement_differences.csv", differences), ("complement_voisinages.csv", voisinages),
			("complement_ventilation.csv", ventile)]:
		contenu.assign(statut=STATUT).to_csv(sortie / nom_fichier, index=False, lineterminator="\n")
	ecrire_rapport(sortie, table, differences, voisinages, ventile, lignes.groupby(["jeu", "pli"]).ngroups, duree)
	print(f"Sorties dans {sortie} ({duree / 60:.1f} min)")


if __name__ == "__main__":
	main()
