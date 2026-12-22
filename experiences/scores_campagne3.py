"""Campagne 3 : scores S5 et COMB, définitions pré-inscrites (DECISIONS.md, 2026-12-22).

S5 : Laplace (r + 1) / (r + s + 2) pondéré par le Jaccard des signatures de facteurs, sur les 10 plus proches
voisins de V, toutes les égalités au 10e incluses, sans D (E3t de l'analyse exploratoire de la campagne 2).
Scores sur V : chaque v est évalué avec V \\ {v} pour référence ; pour eknn, γ appris sur V entier.
COMB(a, b)(x) = ½ (F_V^a(a(x)) + F_V^b(b(x))), F_V(t) = (#{a(v) < t} + ½ #{a(v) = t}) / |V|.
k-NN évidentiel : T. Denœux, IEEE SMC 25(5), 1995 (m5_confrontation/references.py).
"""

import numpy as np
from scipy.spatial.distance import cdist

from experiences.exploratoire_c2.voisinages import eknn_betp_masque, laplace_masque, voisins_avec_egalites

K = 10
CASES_PAR_BLOC = 5_000_000


def s5(similarites: np.ndarray, y_V, y_pred, k: int = K) -> tuple[np.ndarray, np.ndarray]:
	"""(S5, taille effective du voisinage) pour chaque ligne de `similarites` (n_x × n_V)."""
	masque = voisins_avec_egalites(-similarites, k)
	return laplace_masque(similarites, masque, y_V, y_pred), masque.sum(axis=1)


def s5_sur_V(similarites_VV: np.ndarray, y_V, y_pred_V, k: int = K, taille_bloc: int | None = None
		) -> tuple[np.ndarray, np.ndarray]:
	"""S5(v) avec V \\ {v} pour référence : clé infinie sur la diagonale, donc v n'est jamais son propre voisin."""
	n = len(similarites_VV)
	y_pred_V = np.asarray(y_pred_V)
	valeurs, tailles = np.empty(n), np.empty(n, dtype=int)
	for debut, fin in _blocs(n, taille_bloc):
		lignes = np.arange(fin - debut)
		cle = -similarites_VV[debut:fin].astype(float)
		cle[lignes, debut + lignes] = np.inf
		if n - 1 <= k:
			masque = np.isfinite(cle)
		else:
			masque = voisins_avec_egalites(cle, k)
		valeurs[debut:fin] = laplace_masque(similarites_VV[debut:fin], masque, y_V, y_pred_V[debut:fin])
		tailles[debut:fin] = masque.sum(axis=1)
	return valeurs, tailles


def eknn_sur_V(Z_V: np.ndarray, y_V, y_pred_V, classes: list, k: int = K, alpha: float = 0.95,
		taille_bloc: int | None = None) -> np.ndarray:
	"""BetP(ŷ(v)) sur les k plus proches voisins de v dans V \\ {v} ; tri stable (ordre de V à égalité, comme
	references.masses_eknn) ; γ appris sur V entier par eknn_betp_masque."""
	n = len(Z_V)
	k_eff = min(k, n - 1)
	y_pred_V = np.asarray(y_pred_V)
	valeurs = np.empty(n)
	for debut, fin in _blocs(n, taille_bloc):
		lignes = np.arange(fin - debut)
		distances = cdist(Z_V[debut:fin], Z_V)
		distances[lignes, debut + lignes] = np.inf
		voisins = np.argsort(distances, axis=1, kind="stable")[:, :k_eff]
		masque = np.zeros(distances.shape, dtype=bool)
		np.put_along_axis(masque, voisins, True, axis=1)
		valeurs[debut:fin] = eknn_betp_masque(Z_V, y_V, distances, masque, y_pred_V[debut:fin], classes, alpha)
	return valeurs


def repartition_V(score_V: np.ndarray, t: np.ndarray) -> np.ndarray:
	"""F_V(t) = (#{v : score(v) < t} + ½ #{v : score(v) = t}) / |V|, égalité exacte des flottants."""
	score_V, t = np.asarray(score_V, dtype=float), np.asarray(t, dtype=float)
	if np.isnan(score_V).any() or np.isnan(t).any():
		raise ValueError("score non défini (NaN) : F_V n'est pas définie")
	trie = np.sort(score_V)
	inferieurs = np.searchsorted(trie, t, side="left")
	egaux = np.searchsorted(trie, t, side="right") - inferieurs
	return (inferieurs + egaux / 2) / len(trie)


def comb(a_V: np.ndarray, a_x: np.ndarray, b_V: np.ndarray, b_x: np.ndarray) -> np.ndarray:
	"""COMB(a, b)(x) = ½ (F_V^a(a(x)) + F_V^b(b(x))) : sans aucune information du test, objet par objet."""
	return (repartition_V(a_V, a_x) + repartition_V(b_V, b_x)) / 2


def _blocs(n: int, taille_bloc: int | None):
	"""Blocs de lignes d'un tableau (n × n) ; par défaut au plus CASES_PAR_BLOC cases par bloc."""
	if taille_bloc is None:
		taille_bloc = max(1, CASES_PAR_BLOC // max(1, n))
	for debut in range(0, n, taille_bloc):
		yield debut, min(debut + taille_bloc, n)
