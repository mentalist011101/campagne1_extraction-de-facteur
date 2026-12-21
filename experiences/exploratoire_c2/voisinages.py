"""Analyse exploratoire de la campagne 2 (non pré-inscrite) : voisinages des échelons E1b à E3g et descriptifs.

Plan validé par l'étudiant (JOURNAL.md, 2026-12-19). Convention commune : k voisins dans V, somme pondérée par la
similarité, r = Σ sim·[y_g = ŷ], s = Σ sim·[y_g ≠ ŷ], score (r + 1) / (r + s + 2) ; sur tout V avec les
signatures, c'est S2 (m5_confrontation/score_structurel.py). Égalités au k-ième voisin : l'ordre de V départage
(tri stable, comme m5_confrontation/references.masses_eknn).
"""

import numpy as np
from scipy.spatial.distance import cdist

from m1_binarisation.binarisation import Binarisation
from m2_facteurs.fca import Concept
from m5_confrontation.references import gammas_eknn


def reconnaissance_graduee(facteurs: list[Concept], I: np.ndarray) -> np.ndarray:
	"""(objets × facteurs) : g_l(x) = |B_l ∩ x'| / |B_l|."""
	B = np.array([f.intention for f in facteurs], dtype=float)
	return (I.astype(float) @ B.T) / B.sum(axis=1)


def jaccard_pondere(G_x: np.ndarray, G_V: np.ndarray, taille_bloc: int | None = None) -> np.ndarray:
	"""(n_x × n_V) : Σ_l min(g_l(x), g_l(v)) / Σ_l max(g_l(x), g_l(v)), 0 si le dénominateur est nul.

	Calculé par blocs de lignes de G_x : un bloc occupe taille_bloc × n_V × L flottants.
	"""
	if taille_bloc is None:
		taille_bloc = max(1, 10_000_000 // max(1, G_V.shape[0] * G_V.shape[1]))
	resultat = np.zeros((len(G_x), len(G_V)))
	for debut in range(0, len(G_x), taille_bloc):
		bloc = G_x[debut:debut + taille_bloc, None, :]
		minimum = np.minimum(bloc, G_V[None, :, :]).sum(axis=2)
		maximum = np.maximum(bloc, G_V[None, :, :]).sum(axis=2)
		resultat[debut:debut + taille_bloc] = np.divide(minimum, maximum, out=np.zeros(minimum.shape), where=maximum > 0)
	return resultat


def plus_similaires(similarites: np.ndarray, k: int) -> np.ndarray:
	"""(n_x × k) : indices dans V par similarité décroissante ; à égalité, l'ordre de V."""
	return np.argsort(-similarites, axis=1, kind="stable")[:, :k]


def plus_proches(I_x: np.ndarray, I_V: np.ndarray, k: int) -> np.ndarray:
	"""(n_x × k) : les k voisins euclidiens sur 0/1 de E1 (même tri que masses_eknn)."""
	return np.argsort(cdist(I_x.astype(float), I_V.astype(float)), axis=1, kind="stable")[:, :k]


def distances_binaires(I_x: np.ndarray, I_V: np.ndarray) -> np.ndarray:
	return cdist(I_x.astype(float), I_V.astype(float))


def laplace_voisins(similarites: np.ndarray, voisins: np.ndarray, y_V, y_pred) -> np.ndarray:
	"""(r + 1) / (r + s + 2) sur les voisins donnés, pondérés par `similarites`."""
	poids = np.take_along_axis(similarites, voisins, axis=1)
	meme_classe = np.asarray(y_V)[voisins] == np.asarray(y_pred)[:, None]
	r = (poids * meme_classe).sum(axis=1)
	s = (poids * ~meme_classe).sum(axis=1)
	return (r + 1) / (r + s + 2)


def voisins_avec_egalites(cle: np.ndarray, k: int) -> np.ndarray:
	"""(n_x × n_V) : objets de V dont la clé (distance, ou −similarité) est au plus celle du k-ième voisin.

	Tous les voisins à égalité avec le k-ième sont gardés : k effectif variable, indépendant de l'ordre de V.
	"""
	if cle.shape[1] <= k:
		return np.ones(cle.shape, dtype=bool)
	return cle <= np.sort(cle, axis=1)[:, k - 1][:, None]


def laplace_masque(similarites: np.ndarray, masque: np.ndarray, y_V, y_pred) -> np.ndarray:
	"""(r + 1) / (r + s + 2) sur les voisins du masque, pondérés par `similarites`."""
	meme_classe = np.asarray(y_V)[None, :] == np.asarray(y_pred)[:, None]
	poids = similarites * masque
	r = (poids * meme_classe).sum(axis=1)
	s = (poids * ~meme_classe).sum(axis=1)
	return (r + 1) / (r + s + 2)


def eknn_betp_masque(Z_V: np.ndarray, y_V, distances: np.ndarray, masque: np.ndarray, y_pred, classes: list,
		alpha: float = 0.95) -> np.ndarray:
	"""BetP(ŷ) du k-NN évidentiel (même forme fermée et mêmes γ que references.masses_eknn) sur les voisins du masque."""
	y_V = np.asarray(y_V)
	gammas = gammas_eknn(Z_V, y_V)
	gamma_V = np.array([gammas[c] for c in y_V])
	s = np.where(masque, alpha * np.exp(-gamma_V[None, :] * distances ** 2), 0.0)
	m_q = np.column_stack([1 - np.prod(np.where(y_V[None, :] == q, 1 - s, 1), axis=1) for q in classes])
	reste = 1 - m_q
	singletons = np.column_stack([m_q[:, j] * np.prod(np.delete(reste, j, axis=1), axis=1) for j in range(len(classes))])
	masses = np.column_stack([singletons, reste.prod(axis=1)])
	masses = masses / masses.sum(axis=1, keepdims=True)
	colonne_pred = np.array([classes.index(c) for c in np.asarray(y_pred)])
	return masses[np.arange(len(masses)), colonne_pred] + masses[:, -1] / len(classes)


def egalite_au_kieme(cle: np.ndarray, k: int) -> np.ndarray:
	"""Vrai si le k-ième et le (k+1)-ième voisin ont la même clé (distance, ou −similarité) ; faux si |V| ≤ k."""
	if cle.shape[1] <= k:
		return np.zeros(len(cle), dtype=bool)
	triees = np.sort(cle, axis=1)
	return triees[:, k - 1] == triees[:, k]


def nb_voisins_signature(similarites: np.ndarray) -> np.ndarray:
	"""|N(x)| : objets de V de similarité > 0."""
	return (similarites > 0).sum(axis=1)


def poids_k_premiers(similarites: np.ndarray, k: int) -> np.ndarray:
	"""Somme des k plus grandes similarités / somme de toutes ; NaN si la somme est nulle."""
	total = similarites.sum(axis=1)
	premiers = -np.sort(-similarites, axis=1)[:, :k].sum(axis=1)
	return np.divide(premiers, total, out=np.full(len(total), np.nan), where=total > 0)


def d1_par_singletons(facteurs: list[Concept], I_x: np.ndarray) -> np.ndarray:
	"""Vrai si x' est non vide et si chaque attribut de x' est l'intention d'un facteur à un seul attribut."""
	singletons = np.zeros(I_x.shape[1], dtype=bool)
	for f in facteurs:
		if f.intention.sum() == 1:
			singletons |= f.intention
	return I_x.any(axis=1) & ~(I_x & ~singletons).any(axis=1)


def taille_voisinage_intension(I_x: np.ndarray, I_app: np.ndarray) -> np.ndarray:
	"""|x''|_app : objets g de l'apprentissage tels que x' ⊆ g' (tous si x' est vide)."""
	manquants = I_x.astype(int) @ (~I_app).T.astype(int)
	return (manquants == 0).sum(axis=1)


def variables_des_attributs(binarisation: Binarisation) -> list[str]:
	"""Variable d'origine de chaque attribut gardé (même parcours des colonnes que binariser_jeu)."""
	toutes = []
	for colonne in binarisation.colonnes:
		if colonne in binarisation.seuils:
			toutes += [colonne] * 4
		else:
			toutes += [colonne] * len(binarisation.modalites[colonne])
	return [toutes[j] for j in binarisation.gardes]
