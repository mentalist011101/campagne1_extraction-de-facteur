"""Analyse exploratoire de la campagne 2 — exploratoire, non pré-inscrit (diagnostic après le rejet de H11 à H14).

Chaîne d'ablation (AUROC poolée par jeu et par modèle, jeux retenus de chaque modèle) :
E0 eknn (prétraitement, lu) → E1 k-NN évidentiel sur les attributs binaires → E1b mêmes 10 voisins, Laplace pondéré
par le Jaccard des attributs → E2 10 voisins par Jaccard des attributs → E3 10 voisins par Jaccard des signatures →
E3g reconnaissance graduée, Jaccard pondéré ; et E3 → E4 = S2 (tout V, lu). Descriptifs b) et c) sur les 19 jeux.
Mêmes plis, même V, mêmes ŷ (lus dans campagne2_par_objet.csv) ; binarisation et GreConD recalculés, avec une garde :
nb_facteurs, D et S2 recalculés doivent être identiques aux valeurs stockées, sinon arrêt.
Rien n'est modifié dans campagne2.py, score_structurel.py, references.py ni analyse_campagne2.py.

Lancement : python -m experiences.exploratoire_c2.lancer [--dossier resultats/campagne2] [--jeux iris wine]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from donnees.catalogue import charger_jeu, charger_plis, decouper_campagne2, lire_variables
from experiences.campagne1 import RACINE
from experiences.campagne2 import TYPES_TEXTE
from experiences.exploratoire_c2.voisinages import (
	d1_par_singletons, distances_binaires, egalite_au_kieme, jaccard_pondere, laplace_voisins, nb_voisins_signature,
	plus_proches, plus_similaires, poids_k_premiers, reconnaissance_graduee, taille_voisinage_intension,
	variables_des_attributs,
)
from m1_binarisation.binarisation import apprendre_binarisation, binariser_jeu
from m2_facteurs.grecond import grecond
from m5_confrontation.references import eknn_betp
from m5_confrontation.score_structurel import calculer_scores, preparer_score, similarites_jaccard
from modeles_ml.modeles_controles import NOMS_MODELES

STATUT = "exploratoire, non pré-inscrit"
K = 10
SEUIL_EGALITES = 0.30
DOSSIER_CAMPAGNE2 = RACINE / "resultats" / "campagne2"
ECHELONS = ["E0", "E1", "E1b", "E2", "E3", "E3g", "E4"]
PAIRES = [("E0", "E1"), ("E1", "E1b"), ("E1b", "E2"), ("E2", "E3"), ("E3", "E3g"), ("E3", "E4")]
# Égalité au 10e voisin, par voisinage : E1 et E1b partagent les voisins euclidiens
VOISINAGES = {"E1_E1b": "distance euclidienne sur 0/1", "E2": "Jaccard des attributs", "E3": "Jaccard des signatures",
	"E3g": "Jaccard pondéré des reconnaissances graduées"}


class ReproductionEchouee(Exception):
	"""Les valeurs recalculées diffèrent de campagne2_par_objet.csv : l'analyse ne porterait pas sur la campagne."""


def lire_par_objet(dossier: Path) -> pd.DataFrame:
	return pd.read_csv(dossier / "campagne2_par_objet.csv", dtype=TYPES_TEXTE, float_precision="round_trip")


def verifier_reproduction(nom, k, modele, stocke: pd.DataFrame, nb_facteurs: int, D: np.ndarray, S2: np.ndarray) -> None:
	ecarts = []
	if (stocke["nb_facteurs"] != nb_facteurs).any():
		ecarts.append("nb_facteurs")
	if not np.array_equal(stocke["D"].to_numpy(), D):
		ecarts.append("D")
	if not np.array_equal(stocke["S2"].to_numpy(), S2):
		ecarts.append("S2")
	if ecarts:
		raise ReproductionEchouee(f"{nom} pli {k} {modele} : {', '.join(ecarts)} différent(s) de campagne2_par_objet.csv")


def calculer_jeu(nom: str, du_jeu: pd.DataFrame, plis: list[int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Une ligne par objet de test et par modèle ; une ligne par facteur (taille en attributs et en variables)."""
	X, y = charger_jeu(nom)
	types = lire_variables(nom).set_index("variable")["type"].to_dict()
	classes = sorted(y.unique())
	decoupages = decouper_campagne2(charger_plis(nom, y))
	lignes, facteurs = [], []
	for k in plis if plis is not None else range(len(decoupages)):
		par_objet, par_facteur = calculer_pli(nom, k, X, y, types, classes, decoupages[k], du_jeu[du_jeu["pli"] == k])
		lignes.append(par_objet)
		facteurs.append(par_facteur)
	return pd.concat(lignes, ignore_index=True), pd.concat(facteurs, ignore_index=True)


def calculer_pli(nom, k, X, y, types, classes, decoupage, du_pli: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
	parties = {"app": decoupage.apprentissage, "V": decoupage.validation, "test": decoupage.test}
	Xp = {partie: X.iloc[indices] for partie, indices in parties.items()}
	yp = {partie: y.iloc[indices].to_numpy() for partie, indices in parties.items()}
	binarisation = apprendre_binarisation(Xp["app"], types)
	I = {partie: binariser_jeu(Xp[partie], binarisation) for partie in parties}
	facteurs = grecond(I["app"]).facteurs
	preparation = preparer_score(facteurs, yp["app"], I["V"], yp["V"], I["test"])
	sim = {
		"E2": similarites_jaccard(I["test"], I["V"]),
		"E3": preparation.similarites,
		"E3g": jaccard_pondere(reconnaissance_graduee(facteurs, I["test"]), reconnaissance_graduee(facteurs, I["V"])),
	}
	voisins = {"E1": plus_proches(I["test"], I["V"], K), **{e: plus_similaires(s, K) for e, s in sim.items()}}
	commun = {
		"jeu": nom, "pli": k, "indice": parties["test"], "taille_x": I["test"].sum(axis=1),
		"N_x": nb_voisins_signature(sim["E3"]), "poids_10": poids_k_premiers(sim["E3"], K),
		"d1_singletons": d1_par_singletons(facteurs, I["test"]),
		"x_seconde": taille_voisinage_intension(I["test"], I["app"]),
		"egalite_E1_E1b": egalite_au_kieme(distances_binaires(I["test"], I["V"]), K),
		**{f"egalite_{e}": egalite_au_kieme(-s, K) for e, s in sim.items()},
	}
	tables = []
	for modele in NOMS_MODELES:
		stocke = du_pli[du_pli["modele"] == modele].sort_values("indice")
		if not np.array_equal(stocke["indice"].to_numpy(), parties["test"]):
			raise ReproductionEchouee(f"{nom} pli {k} {modele} : objets de test différents de campagne2_par_objet.csv")
		y_pred = stocke["y_pred"].to_numpy()
		scores = calculer_scores(preparation, yp["V"], y_pred, yp["app"])
		verifier_reproduction(nom, k, modele, stocke, len(facteurs), scores.D, scores.S2)
		tables.append(pd.DataFrame({
			**commun, "modele": modele, "y": stocke["y"].to_numpy(), "y_pred": y_pred,
			"erreur": stocke["erreur"].to_numpy(), "D": scores.D, "S1": stocke["S1"].to_numpy(),
			"E0": stocke["eknn"].to_numpy(),
			"E1": eknn_betp(I["V"].astype(float), yp["V"], I["test"].astype(float), y_pred, classes, k=K),
			"E1b": laplace_voisins(sim["E2"], voisins["E1"], yp["V"], y_pred),
			**{e: laplace_voisins(sim[e], voisins[e], yp["V"], y_pred) for e in sim},
			"E4": stocke["S2"].to_numpy(),
		}))
	variables = np.array(variables_des_attributs(binarisation))
	par_facteur = pd.DataFrame({
		"jeu": nom, "pli": k, "facteur": np.arange(1, len(facteurs) + 1),
		"nb_attributs": [int(f.intention.sum()) for f in facteurs],
		"nb_variables": [len(set(variables[f.intention])) for f in facteurs],
	})
	return pd.concat(tables, ignore_index=True), par_facteur


def lire_retenus(dossier: Path, jeux: list[str]) -> dict[str, list[str]]:
	"""Jeux retenus de chaque modèle par l'analyse pré-inscrite (analyse/jeux_exclus.csv)."""
	exclus = pd.read_csv(dossier / "analyse" / "jeux_exclus.csv")
	return {modele: [jeu for jeu in jeux if not ((exclus["modele"] == modele) & (exclus["jeu"] == jeu)).any()]
		for modele in NOMS_MODELES}


def tableau_auroc(lignes: pd.DataFrame, retenus: dict[str, list[str]]) -> pd.DataFrame:
	"""AUROC poolée par jeu et par modèle, sens −1 (valeur basse = erreur) ; NaN si une seule classe d'erreur."""
	from experiences.analyse_campagne2 import auroc
	table = []
	for (jeu, modele), objets in lignes.groupby(["jeu", "modele"], sort=False):
		deux_classes = objets["erreur"].nunique() == 2
		table.append({
			"jeu": jeu, "modele": modele, "retenu": jeu in retenus[modele], "n": len(objets),
			"nb_erreurs": int(objets["erreur"].sum()),
			**{e: auroc(objets["erreur"], objets[e], -1) if deux_classes else np.nan for e in [*ECHELONS, "x_seconde"]},
		})
	return pd.DataFrame(table)


def resumer_chaine(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
	"""Sur les jeux retenus : AUROC médiane par échelon ; par paire d'échelons voisins, médiane des différences
	(arrivée − départ), victoires, défaites, égalités. Aucun p (résumé descriptif)."""
	medianes, differences = [], []
	for modele in NOMS_MODELES:
		retenue = table[(table["modele"] == modele) & table["retenu"]]
		if retenue.empty:
			continue
		medianes.append({"modele": modele, "nb_jeux": len(retenue), **{e: retenue[e].median() for e in ECHELONS}})
		for depart, arrivee in PAIRES:
			d = retenue[arrivee] - retenue[depart]
			differences.append({
				"modele": modele, "de": depart, "vers": arrivee, "mediane_difference": d.median(),
				"victoires": int((d > 0).sum()), "defaites": int((d < 0).sum()), "egalites": int((d == 0).sum()),
			})
	return pd.DataFrame(medianes), pd.DataFrame(differences)


def descriptifs_par_jeu(lignes: pd.DataFrame, facteurs: pd.DataFrame, retenus: dict[str, list[str]]) -> pd.DataFrame:
	"""b) et c) sur tous les jeux. Les descriptifs d'objet ne dépendent pas du modèle (lus sur les lignes du 1er)."""
	table = []
	for jeu, objets in lignes[lignes["modele"] == NOMS_MODELES[0]].groupby("jeu", sort=False):
		du_jeu = facteurs[facteurs["jeu"] == jeu]
		ligne = {
			"jeu": jeu, **{f"retenu_{m}": jeu in retenus[m] for m in NOMS_MODELES}, "n_test": len(objets),
			"N_x_mediane": objets["N_x"].median(), "N_x_max": int(objets["N_x"].max()),
			"poids_10_median": objets["poids_10"].median(), "poids_10_non_defini": int(objets["poids_10"].isna().sum()),
			**{f"S1_distinctes_{m}": lignes.query("jeu == @jeu and modele == @m")["S1"].nunique() / len(objets)
				for m in NOMS_MODELES},
			"nb_facteurs_moyen": len(du_jeu) / du_jeu["pli"].nunique(),
			"facteur_attributs_median": du_jeu["nb_attributs"].median(),
			"part_facteurs_1_attribut": (du_jeu["nb_attributs"] == 1).mean(),
			"part_facteurs_2_attributs": (du_jeu["nb_attributs"] == 2).mean(),
			"facteur_variables_median": du_jeu["nb_variables"].median(),
			"part_facteurs_1_variable": (du_jeu["nb_variables"] == 1).mean(),
			"part_facteurs_2_variables": (du_jeu["nb_variables"] == 2).mean(),
			"part_D1_par_singletons": objets["d1_singletons"].mean(),
			"part_D1_par_singletons_parmi_D1": objets.loc[objets["D"] == 1, "d1_singletons"].mean(),
			"x_seconde_mediane": objets["x_seconde"].median(), "part_x_seconde_nul": (objets["x_seconde"] == 0).mean(),
			**{f"egalite_10e_{v}": objets[f"egalite_{v}"].mean() for v in VOISINAGES},
		}
		table.append(ligne)
	return pd.DataFrame(table)


def egalites_signalees(descriptifs: pd.DataFrame) -> pd.DataFrame:
	"""Jeux où plus de 30 % des objets de test ont une égalité au 10e voisin (dépendance à l'ordre de V)."""
	signales = [
		{"jeu": ligne["jeu"], "voisinage": v, "definition": VOISINAGES[v], "part": ligne[f"egalite_10e_{v}"]}
		for _, ligne in descriptifs.iterrows() for v in VOISINAGES if ligne[f"egalite_10e_{v}"] > SEUIL_EGALITES
	]
	return pd.DataFrame(signales, columns=["jeu", "voisinage", "definition", "part"])


def ecrire_rapport(sortie: Path, table, medianes, differences, descriptifs, signales, nb_plis: int, duree_s: float) -> None:
	from experiences.analyse_campagne1 import _tableau_md
	colonnes_b = ["jeu", "N_x_mediane", "N_x_max", "poids_10_median", "poids_10_non_defini",
		*[f"S1_distinctes_{m}" for m in NOMS_MODELES], "nb_facteurs_moyen", "facteur_attributs_median",
		"part_facteurs_1_attribut", "part_facteurs_2_attributs", "facteur_variables_median",
		"part_facteurs_1_variable", "part_D1_par_singletons", "part_D1_par_singletons_parmi_D1"]
	colonnes_egalites = ["jeu", *[f"egalite_10e_{v}" for v in VOISINAGES]]
	c = table.pivot(index="jeu", columns="modele", values="x_seconde").reindex(descriptifs["jeu"]).reset_index()
	c = c.merge(descriptifs[["jeu", "x_seconde_mediane", "part_x_seconde_nul"]], on="jeu")
	parties = [
		f"# Analyse exploratoire de la campagne 2 — {STATUT}",
		"Diagnostic après le rejet de H11 à H14. Aucune hypothèse n'est testée ici et aucun p n'est calculé : "
		"ces résultats ne peuvent ni confirmer ni remplacer l'analyse pré-inscrite (`resultats/campagne2/analyse/`).",
		f"**Garde de reproduction :** {nb_plis} plis recalculés (binarisation, GreConD) ; pour chaque pli et chaque "
		"modèle, nb_facteurs, D et S2 identiques (égalité exacte) à `campagne2_par_objet.csv`. "
		f"Durée du calcul : {duree_s / 60:.1f} min.",
		"## a) Chaîne d'ablation (jeux retenus de chaque modèle)",
		"E0 eknn sur le prétraitement (lu) → E1 k-NN évidentiel sur les attributs binaires (euclidienne sur 0/1) → "
		"E1b mêmes 10 voisins que E1, Laplace pondéré par le Jaccard des attributs → E2 10 voisins par Jaccard des "
		"attributs → E3 10 voisins par Jaccard des signatures → E3g reconnaissance graduée, Jaccard pondéré ; "
		"E3 → E4 = S2 (tout V, lu). AUROC poolée, valeur basse = erreur. E3g' n'est pas calculé (JOURNAL.md).",
		"### AUROC médiane par échelon", _tableau_md(medianes),
		"### Différences entre échelons voisins (arrivée − départ)", _tableau_md(differences),
	]
	for modele in NOMS_MODELES:
		retenue = table[(table["modele"] == modele) & table["retenu"]]
		parties += [f"### AUROC par jeu, {modele}", _tableau_md(retenue[["jeu", "n", "nb_erreurs", *ECHELONS]])]
	parties += [
		"## Égalités au 10e voisin",
		f"Part des objets de test dont le 10e et le 11e voisin sont à égalité (départagés par l'ordre de V). "
		f"Jeux au-delà de {SEUIL_EGALITES:.0%} :",
		_tableau_md(signales) if len(signales) else "aucun.",
		_tableau_md(descriptifs[colonnes_egalites]),
		"## b) Descriptifs par jeu (19 jeux, tous plis)", _tableau_md(descriptifs[colonnes_b]),
		"## c) |x''| dans l'apprentissage (objets g avec x' ⊆ g')",
		"AUROC de |x''| comme détecteur d'erreurs (petite valeur = erreur), par modèle ; vide si aucune erreur.",
		_tableau_md(c),
	]
	(sortie / "rapport.md").write_text("\n\n".join(parties) + "\n", encoding="utf-8")


def main() -> None:
	from experiences.campagne2 import lire_config
	parseur = argparse.ArgumentParser(description=f"Analyse exploratoire de la campagne 2 ({STATUT})")
	parseur.add_argument("--dossier", type=Path, default=DOSSIER_CAMPAGNE2)
	parseur.add_argument("--sortie", type=Path, default=None, help="par défaut <dossier>/exploratoire")
	parseur.add_argument("--jeux", nargs="*", default=None)
	arguments = parseur.parse_args()
	sortie = arguments.sortie or arguments.dossier / "exploratoire"
	jeux = arguments.jeux or lire_config(RACINE / "experiences" / "campagne2.yaml").jeux
	par_objet = lire_par_objet(arguments.dossier)
	retenus = lire_retenus(arguments.dossier, jeux)
	debut = time.perf_counter()
	lignes, facteurs = [], []
	for nom in jeux:
		debut_jeu = time.perf_counter()
		par_jeu, par_facteur = calculer_jeu(nom, par_objet[par_objet["jeu"] == nom])
		lignes.append(par_jeu)
		facteurs.append(par_facteur)
		print(f"{nom} : 10 plis, garde de reproduction respectée ({time.perf_counter() - debut_jeu:.1f} s)", flush=True)
	duree = time.perf_counter() - debut
	lignes, facteurs = pd.concat(lignes, ignore_index=True), pd.concat(facteurs, ignore_index=True)
	table = tableau_auroc(lignes, retenus)
	medianes, differences = resumer_chaine(table)
	descriptifs = descriptifs_par_jeu(lignes, facteurs, retenus)
	signales = egalites_signalees(descriptifs)
	sortie.mkdir(parents=True, exist_ok=True)
	for nom_fichier, contenu in [("exploratoire_par_objet.csv", lignes), ("facteurs.csv", facteurs),
			("auroc_par_jeu.csv", table), ("chaine_medianes.csv", medianes), ("chaine_differences.csv", differences),
			("descriptifs_par_jeu.csv", descriptifs), ("egalites_signalees.csv", signales)]:
		contenu.assign(statut=STATUT).to_csv(sortie / nom_fichier, index=False, lineterminator="\n")
	ecrire_rapport(sortie, table, medianes, differences, descriptifs, signales, lignes.groupby(["jeu", "pli"]).ngroups,
		duree)
	print(f"Sorties dans {sortie} ({duree / 60:.1f} min)")


if __name__ == "__main__":
	main()
