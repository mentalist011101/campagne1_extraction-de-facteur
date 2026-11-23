"""M5 : score structurel de la prédiction ŷ d'un modèle, confrontée aux facteurs de GreConD.

Définitions : docs/instructions_campagne2.md (§4) et DECISIONS.md (campagne 2, 2026-11-21).
Facteurs : R. Belohlavek, V. Vychodil, « Discovery of optimal factors in binary data via a novel
method of matrix decomposition », JCSS 76(1), 2010. Règles de S4 : T. Makhalova, M. Trnecka,
« A Study of Boolean Matrix Factorization Under Supervised Settings », ICFCA 2019.

Forme générale : E'(a, η, κ) = a + D^κ · (r_η − a·n_η) / (n_η + 2) ; u' = 1 − D^κ · n_η / (n_η + 2).
S1 = E'(1/2, η, 1), S2 = E'(1/2, η, 0), S3 = E'(π(ŷ), η, 1) − π(ŷ). S4 : vote pondéré des facteurs.
"""

from dataclasses import dataclass

import numpy as np

from m2_facteurs.fca import Concept, extension
from m3_classifieurs.classifieur_factoriel import RAISON_EGALITE, Regle, construire_regles


@dataclass(frozen=True)
class PreparationScore:
	couverture: np.ndarray
	D: np.ndarray
	similarites: np.ndarray
	regles: tuple[Regle, ...]
	nb_facteurs_egalite: int


@dataclass(frozen=True)
class ScoresStructurels:
	S1: np.ndarray
	S2: np.ndarray
	S3: np.ndarray
	S4: np.ndarray
	u: np.ndarray
	D: np.ndarray
	r: np.ndarray
	s: np.ndarray


def couverture(facteurs: list[Concept], I: np.ndarray) -> np.ndarray:
	"""(objets × facteurs) : B_l ⊆ x'."""
	return np.column_stack([extension(I, f.intention) for f in facteurs])


def taux_reconstruction(facteurs: list[Concept], I: np.ndarray, couverture: np.ndarray) -> np.ndarray:
	"""D(x) = |x̂| / |x'|, x̂ = réunion des intentions des facteurs qui couvrent x ; 0 si x' est vide."""
	B = np.array([f.intention for f in facteurs])
	reconstruit = (couverture.astype(int) @ B.astype(int)) > 0
	taille = I.sum(axis=1)
	return np.divide(reconstruit.sum(axis=1), taille, out=np.zeros(len(I)), where=taille > 0)


def similarites_jaccard(S_x: np.ndarray, S_V: np.ndarray) -> np.ndarray:
	"""(n_x × n_V) : |S(x) ∩ S(g)| / |S(x) ∪ S(g)|, 0 si la réunion est vide."""
	intersection = S_x.astype(int) @ S_V.T.astype(int)
	reunion = S_x.sum(axis=1)[:, None] + S_V.sum(axis=1)[None, :] - intersection
	return np.divide(intersection, reunion, out=np.zeros(intersection.shape), where=reunion > 0)


def preparer_score(facteurs: list[Concept], y_app, I_V: np.ndarray, y_V, I_x: np.ndarray) -> PreparationScore:
	"""Partie facteurs, commune aux deux modèles. Couverture, D et similarités n'utilisent aucune étiquette ;
	y_app et y_V ne servent qu'aux règles de S4."""
	C_x = couverture(facteurs, I_x)
	regles, ecartes = construire_regles(facteurs, y_app, I_V, y_V, mesure="precision")
	return PreparationScore(
		couverture=C_x,
		D=taux_reconstruction(facteurs, I_x, C_x),
		similarites=similarites_jaccard(C_x, couverture(facteurs, I_V)),
		regles=tuple(regles),
		nb_facteurs_egalite=sum(raison == RAISON_EGALITE for raison in ecartes.values()),
	)


def score_general(a, D: np.ndarray, r: np.ndarray, n: np.ndarray, kappa: float) -> np.ndarray:
	return a + _ecart_au_taux_de_base(a, D, r, n, kappa)


def calculer_scores(preparation: PreparationScore, y_V, y_pred, y_app, eta: float = 1.0) -> ScoresStructurels:
	y_V, y_pred, y_app = np.asarray(y_V), np.asarray(y_pred), np.asarray(y_app)
	ponderees = preparation.similarites ** eta
	meme_classe = y_V[None, :] == y_pred[:, None]
	r = (ponderees * meme_classe).sum(axis=1)
	s = (ponderees * ~meme_classe).sum(axis=1)
	n = r + s
	D = preparation.D
	pi = np.array([np.mean(y_app == classe) for classe in y_pred])
	return ScoresStructurels(
		S1=score_general(0.5, D, r, n, 1),
		S2=score_general(0.5, D, r, n, 0),
		S3=_ecart_au_taux_de_base(pi, D, r, n, 1),
		S4=_vote_des_facteurs(preparation, y_pred),
		u=1 - D * n / (n + 2),
		D=D, r=r, s=s,
	)


def _ecart_au_taux_de_base(a, D, r, n, kappa):
	return D ** kappa * (r - a * n) / (n + 2)


def _vote_des_facteurs(preparation: PreparationScore, y_pred: np.ndarray) -> np.ndarray:
	"""S4 = S_ŷ / Σ_c S_c ; 1/2 si la somme est nulle (aucun vote, ou poids tous nuls)."""
	pour_y = np.zeros(len(y_pred))
	total = np.zeros(len(y_pred))
	for regle in preparation.regles:
		couverts = preparation.couverture[:, regle.numero_facteur - 1]
		total += couverts * regle.poids
		pour_y += couverts * (y_pred == regle.classe) * regle.poids
	return np.divide(pour_y, total, out=np.full(len(y_pred), 0.5), where=total > 0)
