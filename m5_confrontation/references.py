"""Références de détection d'erreurs, concurrentes du score structurel : MSP, trust score, k-NN évidentiel.

Une valeur élevée signifie que ŷ est soutenue. Toutes travaillent dans l'espace du prétraitement commun
(modeles_ml/modeles_controles.py), avec la distance euclidienne. Choix et écarts : DECISIONS.md (2026-11-23).

- Trust score : H. Jiang, B. Kim, M. Guan, M. Gupta, « To Trust Or Not To Trust A Classifier », NeurIPS 2018 ;
  code de référence google/TrustScore (écart noté : plus proche voisin, et non le 2e).
- k-NN évidentiel : T. Denœux, « A k-nearest neighbor classification rule based on Dempster-Shafer theory »,
  IEEE SMC 25(5), 1995 ; L. M. Zouhal, T. Denœux, « An evidence-theoretic k-NN rule with parameter
  optimization », IEEE SMC C 28(2), 1998 ; paquet R evclass 2.0.2 (EkNNinit, EkNNval).
"""

import numpy as np
from scipy.spatial.distance import cdist, pdist


def msp(probabilites: np.ndarray) -> np.ndarray:
	return probabilites.max(axis=1)


def trust_score(Z_app: np.ndarray, y_app, Z_x: np.ndarray, y_pred, min_dist: float = 1e-12) -> np.ndarray:
	"""d(x, H_c') / (d(x, H_ŷ) + min_dist), d = distance au plus proche objet d'apprentissage de la classe."""
	y_app, y_pred = np.asarray(y_app), np.asarray(y_pred)
	classes = list(np.unique(y_app))
	distances = np.column_stack([cdist(Z_x, Z_app[y_app == c]).min(axis=1) for c in classes])
	lignes = np.arange(len(y_pred))
	colonne_pred = np.array([classes.index(c) for c in y_pred])
	d_pred = distances[lignes, colonne_pred]
	autres = distances.copy()
	autres[lignes, colonne_pred] = np.inf
	return autres.min(axis=1) / (d_pred + min_dist)


def gammas_eknn(Z_V: np.ndarray, y_V) -> dict:
	"""γ_q = 1 / distance moyenne entre objets de la classe q dans V (EkNNinit : γ'² = γ_q).
	Moins de 2 objets, ou distance moyenne nulle : moyenne sur toutes les paires de V."""
	y_V = np.asarray(y_V)
	moyenne_globale = pdist(Z_V).mean()
	gammas = {}
	for classe in np.unique(y_V):
		objets = Z_V[y_V == classe]
		moyenne = pdist(objets).mean() if len(objets) >= 2 else 0.0
		gammas[classe] = 1 / (moyenne if moyenne > 0 else moyenne_globale)
	return gammas


def masses_eknn(Z_V: np.ndarray, y_V, Z_x: np.ndarray, classes: list, k: int = 10, alpha: float = 0.95) -> np.ndarray:
	"""(n_x × (M + 1)) : m({q}) pour chaque classe de `classes`, puis m(Ω).

	Forme fermée de la combinaison de Dempster des k voisins (égale à la boucle d'EkNNval, testé) :
	m_q = 1 − Π_{i : y_i = q} (1 − s_i), s_i = α·exp(−γ_{y_i}·d_i²) ;
	m({q}) ∝ m_q · Π_{r≠q} (1 − m_r), m(Ω) ∝ Π_r (1 − m_r).
	"""
	y_V = np.asarray(y_V)
	gammas = gammas_eknn(Z_V, y_V)
	distances = cdist(Z_x, Z_V)
	# Tri stable : à distance égale au k-ième voisin, les premiers dans l'ordre de V sont gardés
	voisins = np.argsort(distances, axis=1, kind="stable")[:, :k]
	d2 = np.take_along_axis(distances, voisins, axis=1) ** 2
	classes_voisins = y_V[voisins]
	gamma_voisins = np.vectorize(gammas.get, otypes=[float])(classes_voisins)
	s = alpha * np.exp(-gamma_voisins * d2)
	m_q = np.column_stack([1 - np.prod(np.where(classes_voisins == q, 1 - s, 1), axis=1) for q in classes])
	reste = 1 - m_q
	singletons = np.column_stack([m_q[:, j] * np.prod(np.delete(reste, j, axis=1), axis=1) for j in range(len(classes))])
	masses = np.column_stack([singletons, reste.prod(axis=1)])
	return masses / masses.sum(axis=1, keepdims=True)


def eknn_betp(Z_V: np.ndarray, y_V, Z_x: np.ndarray, y_pred, classes: list, k: int = 10, alpha: float = 0.95) -> np.ndarray:
	"""BetP(ŷ) = m({ŷ}) + m(Ω) / M, M = nombre de classes du jeu (len(classes))."""
	masses = masses_eknn(Z_V, y_V, Z_x, classes, k, alpha)
	colonne_pred = np.array([classes.index(c) for c in np.asarray(y_pred)])
	return masses[np.arange(len(masses)), colonne_pred] + masses[:, -1] / len(classes)
