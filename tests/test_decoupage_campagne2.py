"""Campagne 2, étape 2 : apprentissage / validation V / test à partir des plis figés de la campagne 1."""

import numpy as np
import pytest

from donnees.catalogue import JEUX, charger_jeu, charger_plis, decouper_campagne2


def plis_synthetiques() -> list[tuple[np.ndarray, np.ndarray]]:
	"""10 plis de 3 objets (pli j = 3j, 3j+1, 3j+2), au format de charger_plis ; partie évaluée non triée."""
	tous = np.arange(30)
	plis = []
	for j in range(10):
		evalues = np.array([3 * j + 2, 3 * j, 3 * j + 1])
		plis.append((np.setdiff1d(tous, evalues), evalues))
	return plis


@pytest.mark.parametrize("k, test, validation, apprentissage", [
	(0, [0, 1, 2], list(range(3, 9)), list(range(9, 30))),
	(8, [24, 25, 26], [0, 1, 2, 27, 28, 29], list(range(3, 24))),
	(9, [27, 28, 29], list(range(0, 6)), list(range(6, 27))),
])
def test_indices_attendus(k, test, validation, apprentissage):
	decoupage = decouper_campagne2(plis_synthetiques())[k]
	assert decoupage.test.tolist() == test
	assert decoupage.validation.tolist() == validation
	assert decoupage.apprentissage.tolist() == apprentissage


def test_parties_disjointes_completes_et_comptes_par_objet():
	verifier_proprietes(plis_synthetiques(), 30)


@pytest.mark.lent
@pytest.mark.parametrize("nom", [jeu.nom for jeu in JEUX])
def test_jeux_reels(nom):
	X, y = charger_jeu(nom)
	plis = charger_plis(nom, y)
	decoupages = verifier_proprietes(plis, len(y))
	for k, decoupage in enumerate(decoupages):
		assert decoupage.test.tolist() == sorted(plis[k][1])


def verifier_proprietes(plis, n: int):
	decoupages = decouper_campagne2(plis)
	assert len(decoupages) == 10
	fois_test, fois_validation, fois_apprentissage = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
	for d in decoupages:
		parties = [set(d.apprentissage), set(d.validation), set(d.test)]
		assert sum(len(p) for p in parties) == n
		assert set().union(*parties) == set(range(n))
		for partie in (d.apprentissage, d.validation, d.test):
			assert partie.tolist() == sorted(partie)
		fois_test[d.test] += 1
		fois_validation[d.validation] += 1
		fois_apprentissage[d.apprentissage] += 1
	assert (fois_test == 1).all()
	assert (fois_validation == 2).all()
	assert (fois_apprentissage == 7).all()
	return decoupages
