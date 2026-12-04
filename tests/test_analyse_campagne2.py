"""Campagne 2, étape 6 bis : script d'analyse (H11 à H14, descriptif, traçabilité), sur données synthétiques."""

import itertools

import numpy as np
import pandas as pd
import pytest

from experiences.analyse_campagne2 import (
	HYPOTHESES, SCORES, SENS, ResultatsIncoherents, analyser, auroc, aurc, holm, wilcoxon_pre_inscrit,
)
from experiences.campagne2 import Config, assembler

TRACE = {"commit": "abc", "modifications_non_commitees": False, "version_python": "3.12",
	"version_numpy": "2.5.0", "version_pandas": "3.0.3", "version_sklearn": "1.9.0",
	"processeur": "cpu", "plateforme": "os", "date_calcul": "2026-12-04T00:00:00"}
P_EXACT = 2 / 2 ** 12


def scores_types(erreur, rng):
	"""S1 parfait (AUROC 1), S2 = S1, S3 parfaitement inversé (AUROC 0), les autres aléatoires."""
	n = len(erreur)
	S1 = np.where(erreur, 0.2, 0.8)
	return {"msp": rng.uniform(0.5, 1, n), "trust": rng.lognormal(0, 2, n), "eknn": rng.uniform(0, 1, n),
		"S1": S1, "S2": S1.copy(), "S3": np.where(erreur, 0.8, 0.2), "S4": rng.uniform(0, 1, n),
		"u_prime": rng.uniform(0, 1, n)}


def scores_parfaits(erreur, rng):
	soutien = np.where(erreur, 0.2, 0.8)
	return {**{score: soutien.copy() for score in SCORES}, "u_prime": np.where(erreur, 0.8, 0.2)}


def ecrire_campagne2(dossier, erreurs, scores=scores_types, n=100, nb_plis=None, abandons=(), trace=None,
		transformer_trust=None):
	"""erreurs : {jeu: {"MLP": e, "RF": e}} ; les e premiers objets sont des erreurs (ŷ = b, y = a)."""
	rng = np.random.default_rng(42)
	for nom, par_modele in erreurs.items():
		tables = []
		for modele in ("MLP", "RF"):
			erreur = (np.arange(n) < par_modele[modele]).astype(int)
			colonnes = scores(erreur.astype(bool), rng)
			if transformer_trust is not None:
				colonnes["trust"] = transformer_trust(colonnes["trust"])
			tables.append(pd.DataFrame({
				"jeu": nom, "pli": np.arange(n) % 10, "modele": modele, "indice": np.arange(n), "y": "a",
				"y_pred": np.where(erreur == 1, "b", "a"), "erreur": erreur, **colonnes,
				"D": np.where(np.arange(n) % 4 == 0, 0.5, 1.0), "r": 0, "s": 0, "nb_facteurs": 5,
				"nb_facteurs_egalite": 1, "avertissements_convergence": 0, "n_iter_mlp": 100,
				**TRACE, **(trace or {}).get(nom, {}),
			}))
		objets = pd.concat(tables, ignore_index=True)
		(dossier / nom).mkdir(parents=True, exist_ok=True)
		for k in range((nb_plis or {}).get(nom, 10)):
			objets[objets["pli"] == k].to_csv(dossier / nom / f"pli_{k}.csv", index=False)
		if nom in abandons:
			pd.DataFrame([{"jeu": nom, "pli": 3, "duree_s": 1250.0, "nb_facteurs": 40,
				"raison": "GreConD au-delà de 1200 s"}]).to_csv(dossier / nom / "abandon.csv", index=False)
	assembler(Config(jeux=list(erreurs), modeles=["MLP", "RF"], graine=42, delai_grecond_s=1200.0,
		dossier_resultats=dossier))


def douze_jeux(mlp=40, rf=40, mlp_29=0):
	return {f"jeu{j:02d}": {"MLP": 29 if j < mlp_29 else mlp, "RF": rf} for j in range(12)}


def compter_paires(erreur, signal):
	"""AUROC par comptage direct : paires (erreur, correcte) où l'erreur est plus signalée ; égalité 1/2."""
	e, c = signal[erreur == 1], signal[erreur == 0]
	return ((e[:, None] > c[None, :]).sum() + 0.5 * (e[:, None] == c[None, :]).sum()) / (len(e) * len(c))


def test_sens_des_scores():
	assert SENS == {"msp": -1, "trust": -1, "eknn": -1, "S1": -1, "S2": -1, "S3": -1, "S4": -1, "u_prime": 1}
	assert SCORES == ["msp", "trust", "eknn", "S1", "S2", "S3", "S4"]
	assert HYPOTHESES == {"H11": ("S1", "msp"), "H12": ("S1", "S2"), "H13": ("S1", "eknn"), "H14": ("S3", "S1")}


def test_auroc_a_la_main_egalites_a_un_demi():
	erreur = np.array([1, 1, 0, 0, 0])
	soutien = np.array([0.1, 0.5, 0.5, 0.9, 0.9])
	# 0,1 bat les trois correctes ; 0,5 : égalité avec 0,5 (1/2), bat 0,9 et 0,9 → 5,5 / 6
	assert auroc(erreur, soutien, -1) == pytest.approx(5.5 / 6, abs=1e-15)
	assert auroc(erreur, soutien, -1) == pytest.approx(compter_paires(erreur, -soutien), abs=1e-15)
	assert auroc(erreur, 1 - soutien, +1) == pytest.approx(5.5 / 6, abs=1e-15)
	assert auroc(erreur, soutien, +1) == pytest.approx(0.5 / 6, abs=1e-15)
	assert auroc(erreur, np.full(5, 0.7), -1) == 0.5


def test_auroc_egal_au_comptage_des_paires_avec_beaucoup_d_egalites():
	rng = np.random.default_rng(0)
	erreur = rng.integers(0, 2, 200)
	soutien = rng.choice([0.5, 0.6, 0.75, 1.0], 200)
	assert auroc(erreur, soutien, -1) == pytest.approx(compter_paires(erreur, -soutien), abs=1e-12)


def test_aurc_a_la_main_independante_de_l_ordre_des_ex_aequo():
	erreur = np.array([1, 0, 1, 0, 0, 0])
	soutien = np.array([0.2, 0.9, 0.5, 0.5, 0.9, 0.1])
	# seuils 0,9 : c = 2/6, R = 0 ; 0,5 : c = 4/6, R = 1/4 ; 0,2 : c = 5/6, R = 2/5 ; 0,1 : c = 1, R = 2/6
	attendu = 0 * 2 / 6 + (1 / 4) * (2 / 6) + (2 / 5) * (1 / 6) + (2 / 6) * (1 / 6)
	assert attendu == pytest.approx(37 / 180, abs=1e-15)
	assert aurc(erreur, soutien, -1) == pytest.approx(37 / 180, abs=1e-15)
	assert aurc(erreur, 1 - soutien, +1) == pytest.approx(37 / 180, abs=1e-15)
	for ordre in ([3, 2, 4, 1, 0, 5], [5, 4, 3, 2, 1, 0]):
		assert aurc(erreur[ordre], soutien[ordre], -1) == pytest.approx(37 / 180, abs=1e-15)


def test_holm_m_8_a_la_main():
	p = holm({"a": 0.004, "b": 0.001, "c": np.nan, "d": 0.003, "e": 0.002})
	assert p["b"] == pytest.approx(0.008) and p["e"] == pytest.approx(0.014)
	assert p["d"] == pytest.approx(0.018) and p["a"] == pytest.approx(0.020)
	assert np.isnan(p["c"])
	# monotonie : 7 × 0,011 = 0,077 < 8 × 0,01 = 0,08 ; plafond à 1
	assert holm({"x": 0.01, "y": 0.011}) == pytest.approx({"x": 0.08, "y": 0.08})
	assert holm({"z": 0.5}) == {"z": 1.0}
	assert all(np.isnan(v) for v in holm({"u": np.nan, "v": np.nan}).values())


def test_holm_un_test_non_defini_compte_dans_m_et_ne_change_pas_les_7_autres():
	p = dict(zip("abcdefg", [0.001, 0.004, 0.002, 0.03, 0.006, 0.2, 0.009]))
	corriges = holm({**p, "h": np.nan})
	assert np.isnan(corriges["h"])
	# rangs 1 à 7 : multiplicateurs 8 à 2 ; maximum cumulé, plafond à 1
	attendus = {"a": 0.008, "c": 0.014, "b": 0.024, "e": 0.030, "g": 0.036, "d": 0.09, "f": 0.4}
	assert {cle: corriges[cle] for cle in p} == pytest.approx(attendus, abs=1e-15)
	assert {cle: corriges[cle] for cle in p} == pytest.approx({cle: v for cle, v in holm({**p, "h": 1.0}).items()
		if cle != "h"}, abs=1e-15)


def test_wilcoxon_toutes_les_d_nulles_non_defini():
	resultat = wilcoxon_pre_inscrit(pd.Series(np.zeros(12)))
	assert np.isnan(resultat["W"]) and np.isnan(resultat["p_brut"])
	assert (resultat["n_jeux"], resultat["n_effectifs"], resultat["egalites"]) == (12, 0, 12)


def test_wilcoxon_quelques_d_nulles_p_exact_par_enumeration():
	d = pd.Series([0.05, 0.04, -0.01, 0.03, 0.06, 0.02, 0.07, -0.015, 0.08, 0, 0, 0])
	# d nulles retirées ; rangs des |d| non nulles 1..9, négatives aux rangs 1 et 2 : T- = 3, T+ = 42
	rangs = range(1, 10)
	sommes = [sum(r for r, signe in zip(rangs, signes) if signe) for signes in itertools.product([0, 1], repeat=9)]
	p_enumere = 2 * sum(s <= 3 for s in sommes) / 2 ** 9
	assert p_enumere == 10 / 512
	resultat = wilcoxon_pre_inscrit(d)
	assert resultat["W"] == 3 and resultat["p_brut"] == pytest.approx(p_enumere, abs=1e-15)
	assert (resultat["n_jeux"], resultat["n_effectifs"], resultat["egalites"]) == (12, 9, 3)


def test_orientation_sur_une_campagne_aux_scores_parfaits(tmp_path):
	ecrire_campagne2(tmp_path, douze_jeux(), scores=scores_parfaits)
	resultat = analyser(tmp_path, tmp_path / "analyse")
	table = resultat["auroc"]
	assert set(table["score"]) == set(SENS)
	assert (table["auroc"] == 1.0).all()


def test_douze_jeux_verdicts_attendus(tmp_path):
	ecrire_campagne2(tmp_path, douze_jeux())
	resultat = analyser(tmp_path, tmp_path / "analyse")
	assert resultat["concluant"] == {"MLP": True, "RF": True}
	assert resultat["retenus"]["MLP"] == resultat["retenus"]["RF"] == [f"jeu{j:02d}" for j in range(12)]
	h = resultat["hypotheses"].set_index(["modele", "hypothese"])
	assert len(h) == 8
	for modele in ("MLP", "RF"):
		for nom in ("H11", "H13"):
			ligne = h.loc[(modele, nom)]
			assert (ligne["n_jeux"], ligne["n_effectifs"], ligne["victoires"]) == (12, 12, 12)
			assert ligne["W"] == 0 and ligne["p_brut"] == pytest.approx(P_EXACT, rel=1e-12)
			assert ligne["p_holm"] == pytest.approx(8 * P_EXACT, rel=1e-12)
			assert ligne["verdict"] == "confirmée"
		h12 = h.loc[(modele, "H12")]
		assert (h12["n_effectifs"], h12["egalites"]) == (0, 12) and np.isnan(h12["p_brut"]) and np.isnan(h12["p_holm"])
		assert np.isnan(h12["W"])
		assert h12["verdict"] == "p non défini, hypothèse rejetée (aucune différence)"
		h14 = h.loc[(modele, "H14")]
		assert h14["mediane_d"] == -1 and h14["p_holm"] == pytest.approx(8 * P_EXACT, rel=1e-12)
		assert h14["verdict"] == "rejetée (différence significative dans le sens contraire)"
	differences = pd.read_csv(tmp_path / "analyse" / "differences.csv")
	assert len(differences) == 2 * 4 * 12
	rapport = (tmp_path / "analyse" / "rapport.md").read_text(encoding="utf-8")
	assert "Friedman" in rapport and "ajout du 2026-12-04" in rapport


def test_moins_de_10_jeux_pour_un_modele_holm_garde_m_8(tmp_path):
	ecrire_campagne2(tmp_path, douze_jeux(mlp_29=3))
	resultat = analyser(tmp_path, tmp_path / "analyse")
	assert resultat["concluant"] == {"MLP": False, "RF": True}
	assert len(resultat["retenus"]["MLP"]) == 9 and len(resultat["retenus"]["RF"]) == 12
	h = resultat["hypotheses"].set_index(["modele", "hypothese"])
	for nom in HYPOTHESES:
		mlp = h.loc[("MLP", nom)]
		assert mlp["verdict"] == "non concluant (9 jeux retenus < 10)"
		assert np.isnan(mlp["p_brut"]) and np.isnan(mlp["p_holm"]) and np.isnan(mlp["W"])
	for nom in ("H11", "H13", "H14"):
		assert h.loc[("RF", nom), "p_holm"] == pytest.approx(8 * P_EXACT, rel=1e-12)
	rangs = pd.read_csv(tmp_path / "analyse" / "rangs.csv")
	assert set(rangs["modele"]) == {"MLP", "RF"}


def test_filtre_d_inclusion_par_modele_et_raisons(tmp_path):
	erreurs = {"ok": {"MLP": 30, "RF": 30}, "err29": {"MLP": 29, "RF": 30}, "corr29": {"MLP": 71, "RF": 70},
		"incomplet": {"MLP": 40, "RF": 40}, "abandon": {"MLP": 40, "RF": 40}}
	ecrire_campagne2(tmp_path, erreurs, nb_plis={"incomplet": 9, "abandon": 3}, abandons=("abandon",))
	resultat = analyser(tmp_path, tmp_path / "analyse")
	assert resultat["retenus"] == {"MLP": ["ok"], "RF": ["ok", "err29", "corr29"]}
	assert resultat["concluant"] == {"MLP": False, "RF": False}
	exclus = pd.read_csv(tmp_path / "analyse" / "jeux_exclus.csv").set_index(["modele", "jeu"])["raison"]
	assert exclus[("MLP", "err29")] == "29 erreurs < 30"
	assert exclus[("MLP", "corr29")] == "29 prédictions correctes < 30"
	assert exclus[("MLP", "incomplet")] == exclus[("RF", "incomplet")] == "9 plis calculés sur 10"
	assert exclus[("RF", "abandon")] == "GreConD au-delà de 1200 s (pli 3, 1250.0 s, 40 facteurs)"
	table = resultat["auroc"]
	assert set(table["jeu"]) == {"ok", "err29", "corr29"}
	err29 = table[(table["jeu"] == "err29") & (table["modele"] == "MLP")]
	assert len(err29) == len(SENS) and not err29["retenu"].any() and err29["auroc"].notna().all()


def test_trust_score_seulement_par_les_rangs(tmp_path):
	"""Une transformation strictement croissante du trust score ne change aucune sortie."""
	jeux = douze_jeux(mlp_29=3)
	ecrire_campagne2(tmp_path / "a" / "campagne", jeux)
	ecrire_campagne2(tmp_path / "b" / "campagne", jeux, transformer_trust=lambda t: np.log1p(1e9 * t))
	for cote in ("a", "b"):
		analyser(tmp_path / cote / "campagne", tmp_path / cote / "campagne" / "analyse")
	fichiers = sorted(p.name for p in (tmp_path / "a" / "campagne" / "analyse").iterdir())
	assert "rapport.md" in fichiers and not any(nom.endswith(".png") for nom in fichiers)
	for nom in fichiers:
		a = (tmp_path / "a" / "campagne" / "analyse" / nom).read_bytes()
		b = (tmp_path / "b" / "campagne" / "analyse" / nom).read_bytes()
		assert a == b, nom


def test_par_jeu_incoherent(tmp_path):
	ecrire_campagne2(tmp_path, {"ok": {"MLP": 30, "RF": 30}})
	par_jeu = pd.read_csv(tmp_path / "campagne2_par_jeu.csv")
	par_jeu.loc[0, "nb_erreurs"] += 1
	par_jeu.to_csv(tmp_path / "campagne2_par_jeu.csv", index=False)
	with pytest.raises(ResultatsIncoherents, match="nb_erreurs"):
		analyser(tmp_path, tmp_path / "analyse")


def test_tracabilite_commit_et_drapeau(tmp_path):
	trace = {"jeu01": {"commit": "autre"}, "jeu02": {"modifications_non_commitees": True}}
	ecrire_campagne2(tmp_path, douze_jeux(), trace=trace)
	anomalies = analyser(tmp_path, tmp_path / "analyse")["anomalies"]
	assert set(anomalies["type"]) == {"modifications_non_commitees", "écart de commit"}
	assert (anomalies["type"] == "modifications_non_commitees").sum() == 10


def test_descriptif_u_prime_part_D_et_defauts(tmp_path):
	ecrire_campagne2(tmp_path, {"ok": {"MLP": 30, "RF": 40}}, scores=scores_parfaits)
	analyser(tmp_path, tmp_path / "analyse")
	quartiles = pd.read_csv(tmp_path / "analyse" / "u_prime_quartiles.csv", float_precision="round_trip").set_index(
		["jeu", "modele", "erreur"])
	assert quartiles.loc[("ok", "MLP", 1), ["n", "q1", "mediane", "q3"]].tolist() == [30, 0.8, 0.8, 0.8]
	assert quartiles.loc[("ok", "RF", 0), ["n", "q1", "mediane", "q3"]].tolist() == [60, 0.2, 0.2, 0.2]
	descriptif = pd.read_csv(tmp_path / "analyse" / "descriptif_par_jeu.csv").set_index(["jeu", "modele"])
	ligne = descriptif.loc[("ok", "MLP")]
	assert ligne["part_D_inf_1"] == 0.25 and ligne["plis_defectueux"] == 0 and ligne["avertissements"] == 0
	assert ligne["nb_facteurs_moyen"] == 5 and ligne["nb_facteurs_egalite_moyen"] == 1
