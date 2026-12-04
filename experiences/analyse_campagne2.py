"""Campagne 2, étape 6 bis : analyse des résultats, selon DECISIONS.md (H11 à H14 et règles d'analyse du
2026-11-21, choix du 2026-12-04), fixées avant toute exécution sur la campagne. Exécuté sans modification après.

Unité : par jeu et par modèle, AUROC poolée sur les 10 plis de la détection d'erreurs, score orienté par SENS
(une erreur est signalée par un soutien bas, ou par un u' haut). Le trust score n'entre que par des statistiques
de rang (AUROC, AURC, rangs de Friedman) : aucune moyenne, aucun quantile, aucune figure.

Références : J. A. Hanley, B. J. McNeil, « The meaning and use of the area under a ROC curve », Radiology 143(1),
1982 (AUROC = statistique de Mann-Whitney, ex-aequo à 1/2) ; Y. Geifman, R. El-Yaniv, « Selective classification
for deep neural networks », NeurIPS 2017 (courbe risque-couverture) ; Wilcoxon, Holm et Friedman comme pour la
campagne 1 (experiences/analyse_campagne1.py).

Lancement : python -m experiences.analyse_campagne2 --dossier resultats/campagne2
Sorties : <dossier>/analyse/ (rapport.md et tableaux CSV).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.metrics import roc_auc_score

from experiences.analyse_campagne1 import (
	ResultatsIncoherents, _chemin_relatif, _raison, _resume, _tableau_md, verdict_superiorite,
	verifier_tracabilite,
)
from experiences.campagne2 import TYPES_TEXTE
from modeles_ml.modeles_controles import NOMS_MODELES

SENS = {"msp": -1, "trust": -1, "eknn": -1, "S1": -1, "S2": -1, "S3": -1, "S4": -1, "u_prime": 1}
SCORES = ["msp", "trust", "eknn", "S1", "S2", "S3", "S4"]
HYPOTHESES = {"H11": ("S1", "msp"), "H12": ("S1", "S2"), "H13": ("S1", "eknn"), "H14": ("S3", "S1")}
MIN_ERREURS = 30
MIN_CORRECTES = 30
MIN_JEUX = 10
M_HOLM = 8
ALPHA = 0.05


def analyser(dossier_entree: Path, dossier_sortie: Path) -> dict:
	dossier_entree, dossier_sortie = Path(dossier_entree), Path(dossier_sortie)
	par_objet = pd.read_csv(dossier_entree / "campagne2_par_objet.csv", dtype=TYPES_TEXTE, float_precision="round_trip")
	par_jeu = pd.read_csv(dossier_entree / "campagne2_par_jeu.csv", float_precision="round_trip")
	verifier_coherence(par_objet, par_jeu)
	anomalies, machines = verifier_tracabilite(par_objet)
	retenus, exclus = selectionner_jeux(par_jeu, dossier_entree)
	concluant = {modele: len(retenus[modele]) >= MIN_JEUX for modele in NOMS_MODELES}
	termines = par_jeu.loc[par_jeu["statut"] == "termine", "jeu"].unique().tolist()
	table = tableau_auroc(par_objet, termines, retenus)
	hypotheses, differences = tester_hypotheses(table, retenus, concluant)
	friedman, rangs = friedman_par_modele(table, retenus)
	quartiles = quartiles_u_prime(par_objet, termines)
	descriptif = descriptif_par_jeu(par_objet, termines)

	dossier_sortie.mkdir(parents=True, exist_ok=True)
	table.to_csv(dossier_sortie / "auroc_aurc_par_jeu.csv", index=False)
	differences.to_csv(dossier_sortie / "differences.csv", index=False)
	hypotheses.to_csv(dossier_sortie / "hypotheses.csv", index=False)
	friedman.to_csv(dossier_sortie / "friedman.csv", index=False)
	rangs.to_csv(dossier_sortie / "rangs.csv", index=False)
	exclus.to_csv(dossier_sortie / "jeux_exclus.csv", index=False)
	quartiles.to_csv(dossier_sortie / "u_prime_quartiles.csv", index=False)
	descriptif.to_csv(dossier_sortie / "descriptif_par_jeu.csv", index=False)
	anomalies.to_csv(dossier_sortie / "tracabilite.csv", index=False)
	rapport = ecrire_rapport(dossier_entree, retenus, exclus, concluant, anomalies, machines, hypotheses, table,
		friedman, rangs, quartiles, descriptif)
	(dossier_sortie / "rapport.md").write_text(rapport, encoding="utf-8")
	return {"concluant": concluant, "retenus": retenus, "hypotheses": hypotheses, "auroc": table, "anomalies": anomalies}


def verifier_coherence(par_objet: pd.DataFrame, par_jeu: pd.DataFrame) -> None:
	"""Les comptes de campagne2_par_jeu.csv sont recomptés sur les objets ; un objet n'apparaît qu'une fois."""
	if par_objet.duplicated(["jeu", "modele", "indice"]).any():
		raise ResultatsIncoherents("un objet apparaît plusieurs fois pour un même jeu et un même modèle")
	groupes = par_objet.groupby(["jeu", "modele"])
	recomptes = pd.DataFrame({"nb_plis": groupes["pli"].nunique(), "nb_objets": groupes.size(),
		"nb_erreurs": groupes["erreur"].sum(), "nb_correctes": groupes["erreur"].apply(lambda e: int((e == 0).sum()))})
	stockes = par_jeu.set_index(["jeu", "modele"])
	for colonne in recomptes.columns:
		attendu = recomptes[colonne].reindex(stockes.index).fillna(0).astype(int)
		if not attendu.equals(stockes[colonne].astype(int)):
			raise ResultatsIncoherents(f"{colonne} : campagne2_par_objet.csv et campagne2_par_jeu.csv ne concordent pas")


def selectionner_jeux(par_jeu: pd.DataFrame, dossier: Path) -> tuple[dict[str, list[str]], pd.DataFrame]:
	"""Par modèle : jeu `termine` (10 plis), au moins 30 erreurs et au moins 30 prédictions correctes."""
	retenus = {modele: [] for modele in NOMS_MODELES}
	exclus = []
	for ligne in par_jeu.itertuples():
		if ligne.statut != "termine":
			raison = _raison(dossier / ligne.jeu, ligne.statut, ligne.nb_plis)
		else:
			manques = [f"{ligne.nb_erreurs} erreurs < {MIN_ERREURS}"] if ligne.nb_erreurs < MIN_ERREURS else []
			if ligne.nb_correctes < MIN_CORRECTES:
				manques.append(f"{ligne.nb_correctes} prédictions correctes < {MIN_CORRECTES}")
			raison = " ; ".join(manques)
		if raison:
			exclus.append({"modele": ligne.modele, "jeu": ligne.jeu, "statut": ligne.statut, "raison": raison})
		else:
			retenus[ligne.modele].append(ligne.jeu)
	return retenus, pd.DataFrame(exclus, columns=["modele", "jeu", "statut", "raison"])


def auroc(erreur, score, sens: int) -> float:
	"""roc_auc_score(erreur, sens · score) : statistique de Mann-Whitney, ex-aequo comptés 1/2."""
	return float(roc_auc_score(np.asarray(erreur), sens * np.asarray(score, dtype=float)))


def aurc(erreur, score, sens: int) -> float:
	"""Σ_j R_j (c_j − c_{j−1}) : objets acceptés du plus soutenu au moins soutenu, risque R_j (taux d'erreur parmi
	les acceptés) évalué à chaque seuil distinct, de sorte que l'ordre des ex-aequo ne compte pas."""
	erreur = np.asarray(erreur, dtype=float)
	_, groupe = np.unique(sens * np.asarray(score, dtype=float), return_inverse=True)
	effectifs = np.bincount(groupe)
	risques = np.cumsum(np.bincount(groupe, weights=erreur)) / np.cumsum(effectifs)
	return float((risques * effectifs).sum() / len(erreur))


def tableau_auroc(par_objet: pd.DataFrame, termines: list[str], retenus: dict[str, list[str]]) -> pd.DataFrame:
	"""AUROC et AURC des 8 colonnes de SENS, pour chaque jeu terminé et chaque modèle ; descriptives hors des
	jeux retenus, et seulement si le jeu a au moins une erreur et une prédiction correcte."""
	lignes = []
	for jeu in termines:
		for modele in NOMS_MODELES:
			objets = par_objet[(par_objet["jeu"] == jeu) & (par_objet["modele"] == modele)]
			erreur = objets["erreur"].to_numpy()
			nb_erreurs = int(erreur.sum())
			defini = 0 < nb_erreurs < len(erreur)
			for score, sens in SENS.items():
				lignes.append({"jeu": jeu, "modele": modele, "score": score, "nb_erreurs": nb_erreurs,
					"nb_correctes": len(erreur) - nb_erreurs, "retenu": jeu in retenus[modele],
					"auroc": auroc(erreur, objets[score], sens) if defini else np.nan,
					"aurc": aurc(erreur, objets[score], sens) if defini else np.nan})
	return pd.DataFrame(lignes, columns=["jeu", "modele", "score", "nb_erreurs", "nb_correctes", "retenu", "auroc", "aurc"])


def tester_hypotheses(table: pd.DataFrame, retenus: dict[str, list[str]], concluant: dict[str, bool]
		) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""d = AUROC(A) − AUROC(B) par jeu retenu ; Wilcoxon si le modèle est concluant ; Holm avec m = 8 toujours."""
	lignes, differences, toutes_d = {}, [], {}
	for modele in NOMS_MODELES:
		auroc_retenus = _pivot(table, modele, retenus[modele], "auroc")
		for nom, (a, b) in HYPOTHESES.items():
			d = auroc_retenus[a] - auroc_retenus[b]
			toutes_d[(modele, nom)] = d
			differences += [{"modele": modele, "hypothese": nom, "jeu": jeu, "d": valeur} for jeu, valeur in d.items()]
			statistiques = wilcoxon_pre_inscrit(d) if concluant[modele] else {**_resume(d), "W": np.nan, "p_brut": np.nan}
			lignes[(modele, nom)] = {"modele": modele, "hypothese": nom, "comparaison": f"{a} - {b}", **statistiques}
	p_holm = holm({cle: ligne["p_brut"] for cle, ligne in lignes.items()})
	for (modele, nom), ligne in lignes.items():
		ligne["p_holm"] = p_holm[(modele, nom)]
		ligne["verdict"] = verdict_superiorite(ligne["p_holm"], toutes_d[(modele, nom)]) if concluant[modele] \
			else f"non concluant ({len(retenus[modele])} jeux retenus < {MIN_JEUX})"
	colonnes = ["modele", "hypothese", "comparaison", "n_jeux", "n_effectifs", "W", "p_brut", "p_holm", "mediane_d",
		"moyenne_d", "victoires", "defaites", "egalites", "verdict"]
	return pd.DataFrame(list(lignes.values()), columns=colonnes), \
		pd.DataFrame(differences, columns=["modele", "hypothese", "jeu", "d"])


def wilcoxon_pre_inscrit(d: pd.Series) -> dict:
	"""Réglages pré-inscrits passés explicitement (DECISIONS.md, 2026-11-21, ligne « Test : » ; détail du
	2026-11-18) : zero_method="wilcox" (d nulles retirées), method="auto".

	Toutes les d nulles : W et p non définis, sans appeler scipy. scipy 1.18.1 renverrait p = 1 jusqu'à
	13 d et NaN au-delà (DECISIONS.md, 2026-12-04, étape 6 bis).
	"""
	if (d == 0).all():
		return {**_resume(d), "W": np.nan, "p_brut": np.nan}
	resultat = wilcoxon(d.to_numpy(), zero_method="wilcox", method="auto")
	return {**_resume(d), "W": float(resultat.statistic), "p_brut": float(resultat.pvalue)}


def holm(p_bruts: dict, m: int = M_HOLM) -> dict:
	"""p(1) ≤ … ≤ p(j) les p définis ; p corrigé de p(i) = min(1, max_{l ≤ i} (m − l + 1)·p(l)).
	Un p non défini compte dans m, est placé après les p définis et reste non défini : les autres p corrigés
	sont ceux qu'ils seraient s'il valait 1."""
	corriges = {cle: np.nan for cle in p_bruts}
	definis = sorted((p, cle) for cle, p in p_bruts.items() if not np.isnan(p))
	courant = 0.0
	for rang, (p, cle) in enumerate(definis, start=1):
		courant = max(courant, min(1.0, (m - rang + 1) * p))
		corriges[cle] = courant
	return corriges


def friedman_par_modele(table: pd.DataFrame, retenus: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Friedman et rangs moyens des 7 scores (rang 1 = meilleure AUROC, ex-aequo au rang moyen), sur les jeux
	retenus du modèle ; descriptif, calculé à partir de 2 jeux, même pour un modèle non concluant."""
	friedman, rangs = [], []
	for modele in NOMS_MODELES:
		auroc_retenus = _pivot(table, modele, retenus[modele], "auroc")[SCORES]
		n = len(auroc_retenus)
		if n < 2:
			friedman.append({"modele": modele, "n_jeux": n, "statistique": np.nan, "p": np.nan,
				"calcule": f"non calculé ({n} jeux retenus)"})
			continue
		statistique, p = friedmanchisquare(*[auroc_retenus[score].to_numpy() for score in SCORES])
		friedman.append({"modele": modele, "n_jeux": n, "statistique": float(statistique), "p": float(p), "calcule": "oui"})
		moyens = rankdata(-auroc_retenus.to_numpy(), axis=1).mean(axis=0)
		rangs += [{"modele": modele, "n_jeux": n, "score": score, "rang_moyen": float(rang),
			"auroc_mediane": float(auroc_retenus[score].median())} for score, rang in zip(SCORES, moyens)]
	return pd.DataFrame(friedman), pd.DataFrame(rangs, columns=["modele", "n_jeux", "score", "rang_moyen", "auroc_mediane"])


def quartiles_u_prime(par_objet: pd.DataFrame, termines: list[str]) -> pd.DataFrame:
	lignes = []
	for jeu in termines:
		for modele in NOMS_MODELES:
			objets = par_objet[(par_objet["jeu"] == jeu) & (par_objet["modele"] == modele)]
			for erreur in (0, 1):
				u = objets.loc[objets["erreur"] == erreur, "u_prime"].to_numpy()
				q1, mediane, q3 = np.percentile(u, [25, 50, 75]) if len(u) else (np.nan,) * 3
				lignes.append({"jeu": jeu, "modele": modele, "erreur": erreur, "n": len(u), "q1": q1,
					"mediane": mediane, "q3": q3})
	return pd.DataFrame(lignes)


def descriptif_par_jeu(par_objet: pd.DataFrame, termines: list[str]) -> pd.DataFrame:
	"""plis_defectueux : une seule classe prédite alors que le test en contient plusieurs (seul défaut bloquant,
	DECISIONS.md 2026-12-04) ; avertissements : plis avec au moins un avertissement de convergence. Rien n'est exclu."""
	lignes = []
	for jeu in termines:
		for modele in NOMS_MODELES:
			objets = par_objet[(par_objet["jeu"] == jeu) & (par_objet["modele"] == modele)]
			plis = objets.groupby("pli").agg(nb_facteurs=("nb_facteurs", "first"),
				egalite=("nb_facteurs_egalite", "first"), avertissements=("avertissements_convergence", "first"),
				n_iter=("n_iter_mlp", "first"), classes_predites=("y_pred", "nunique"), classes_test=("y", "nunique"))
			lignes.append({"jeu": jeu, "modele": modele, "nb_objets": len(objets),
				"part_D_inf_1": float((objets["D"] < 1).mean()), "part_D_nul": float((objets["D"] == 0).mean()),
				"nb_facteurs_moyen": plis["nb_facteurs"].mean(), "nb_facteurs_min": plis["nb_facteurs"].min(),
				"nb_facteurs_max": plis["nb_facteurs"].max(), "nb_facteurs_egalite_moyen": plis["egalite"].mean(),
				"avertissements": int((plis["avertissements"] > 0).sum()), "n_iter_mlp_max": plis["n_iter"].max(),
				"plis_defectueux": int(((plis["classes_predites"] == 1) & (plis["classes_test"] > 1)).sum())})
	return pd.DataFrame(lignes)


def ecrire_rapport(dossier, retenus, exclus, concluant, anomalies, machines, hypotheses, table, friedman, rangs,
		quartiles, descriptif) -> str:
	lignes = ["# Campagne 2 : analyse (H11 à H14)", "", f"Résultats lus dans `{_chemin_relatif(dossier)}`.", "",
		"## Traçabilité", "", _tableau_ou_aucun(anomalies, "Aucune anomalie."), "", _tableau_md(machines), "",
		"## Jeux retenus (au moins 30 erreurs et 30 prédictions correctes, 10 plis)", ""]
	for modele in NOMS_MODELES:
		etat = "concluant" if concluant[modele] else f"non concluant ({len(retenus[modele])} jeux retenus < {MIN_JEUX})"
		lignes.append(f"- **{modele}** : {len(retenus[modele])} jeux, {etat}. {', '.join(retenus[modele])}")
	lignes += ["", "Jeux exclus :", "", _tableau_ou_aucun(exclus, "Aucun."), "",
		f"## Hypothèses (Wilcoxon signé bilatéral, Holm avec m = {M_HOLM}, α = {ALPHA})", "",
		"Confirmée si p corrigé < 0,05 et médiane des d > 0. d = AUROC(A) − AUROC(B) par jeu retenu.", "",
		_tableau_md(hypotheses, decimales=4), ""]
	for valeur, titre in (("auroc", "AUROC poolée"), ("aurc", "AURC (descriptif)")):
		lignes += [f"## {titre} des jeux retenus", ""]
		for modele in NOMS_MODELES:
			pivot = _pivot(table, modele, retenus[modele], valeur)[list(SENS)].reset_index()
			lignes += [f"**{modele}**", "", _tableau_ou_aucun(pivot, "Aucun jeu retenu."), ""]
	lignes += ["Les jeux terminés non retenus figurent, à titre descriptif, dans `auroc_aurc_par_jeu.csv`.", "",
		"## Friedman et rangs moyens des 7 scores (descriptif)", "", _tableau_md(friedman), "",
		_tableau_ou_aucun(rangs, "Aucun rang (moins de 2 jeux retenus)."), "",
		"## u' (incertitude structurelle)", "",
		"AUROC et AURC de u' (sens : u' haut signale une erreur) : ajout du 2026-12-04, hors pré-inscription ; "
		"les quartiles sont pré-inscrits.", "", _tableau_md(quartiles), "",
		"## Descriptif par jeu", "",
		"`plis_defectueux` : une seule classe prédite alors que le test en contient plusieurs ; `avertissements` : "
		"plis avec un avertissement de convergence. Aucun jeu n'est exclu pour ces raisons.", "",
		_tableau_md(descriptif), ""]
	return "\n".join(lignes)


def main() -> None:
	parseur = argparse.ArgumentParser(description="Campagne 2 : analyse (H11 à H14)")
	parseur.add_argument("--dossier", required=True, type=Path)
	parseur.add_argument("--sortie", type=Path, default=None, help="par défaut : <dossier>/analyse")
	arguments = parseur.parse_args()
	resultat = analyser(arguments.dossier, arguments.sortie or arguments.dossier / "analyse")
	for modele in NOMS_MODELES:
		print(f"{modele} : {len(resultat['retenus'][modele])} jeux retenus, "
			f"{'concluant' if resultat['concluant'][modele] else 'non concluant'}")
	print(resultat["hypotheses"][["modele", "hypothese", "n_jeux", "p_brut", "p_holm", "verdict"]].to_string(index=False))


def _pivot(table: pd.DataFrame, modele: str, jeux: list[str], valeur: str) -> pd.DataFrame:
	"""jeux × scores ; vide (avec les colonnes des scores) si aucun jeu."""
	lignes = table[(table["modele"] == modele) & table["jeu"].isin(jeux)]
	return lignes.pivot(index="jeu", columns="score", values=valeur).reindex(index=jeux, columns=list(SENS))


def _tableau_ou_aucun(table: pd.DataFrame, message: str) -> str:
	return message if table.empty else _tableau_md(table)


if __name__ == "__main__":
	main()
