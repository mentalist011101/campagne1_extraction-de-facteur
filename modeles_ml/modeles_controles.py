"""Campagne 2 : les deux modèles contrôlés (MLP, forêt aléatoire) et leur prétraitement commun.

Ajustés sur l'apprentissage du pli seul, puis figés : le score ne les modifie jamais
(docs/instructions_campagne2.md, §3 ; DECISIONS.md, 2026-11-21). Le prétraitement est partagé
par les deux modèles et par les références de l'étape 4 (même espace pour les distances).
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NOMS_MODELES = ("MLP", "RF")
GRAINE = 42


@dataclass(frozen=True)
class ModelesControles:
	pretraitement: ColumnTransformer
	modeles: dict[str, ClassifierMixin]
	avertissements_convergence: dict[str, int]
	colonnes_vides: tuple[str, ...]


def creer_pretraitement(colonnes: list[str], types: dict[str, str]) -> ColumnTransformer:
	"""Types de variables.csv, sans la règle « au plus 5 valeurs → catégorielle » (propre à M1)."""
	numeriques = [c for c in colonnes if types[c] == "numerique"]
	categorielles = [c for c in colonnes if types[c] == "categorielle"]
	return ColumnTransformer([
		("numeriques", Pipeline([
			("imputation", SimpleImputer(strategy="median")),
			("standardisation", StandardScaler()),
		]), numeriques),
		("categorielles", Pipeline([
			("imputation", SimpleImputer(strategy="most_frequent")),
			("encodage", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
		]), categorielles),
	], remainder="drop")


def creer_modele(nom: str) -> ClassifierMixin:
	if nom == "MLP":
		# Sans arrêt précoce : sa validation interne (≈ 7 objets sur zoo) arrêtait l'apprentissage trop tôt (DECISIONS.md, 2026-12-04)
		return MLPClassifier(hidden_layer_sizes=(100,), max_iter=3000, early_stopping=False, random_state=GRAINE)
	if nom == "RF":
		return RandomForestClassifier(n_estimators=100, random_state=GRAINE)
	raise ValueError(f"Modèle inconnu : {nom}, attendu parmi {NOMS_MODELES}")


def ajuster_pretraitement(X_app: pd.DataFrame, types: dict[str, str]) -> tuple[ColumnTransformer, tuple[str, ...]]:
	"""Les colonnes entièrement manquantes dans X_app sont retirées (laissées au reste, abandonné) :
	sans valeur observée, elles n'apportent aucune information. Elles sont renvoyées pour être rapportées."""
	vides = tuple(c for c in X_app.columns if X_app[c].isna().all())
	gardees = [c for c in X_app.columns if c not in vides]
	return creer_pretraitement(gardees, types).fit(X_app), vides


def entrainer_modeles(X_app: pd.DataFrame, y_app: np.ndarray, types: dict[str, str]) -> ModelesControles:
	pretraitement, vides = ajuster_pretraitement(X_app, types)
	Z_app = pretraitement.transform(X_app)
	modeles, avertissements = {}, {}
	for nom in NOMS_MODELES:
		with warnings.catch_warnings(record=True) as captures:
			warnings.simplefilter("always", ConvergenceWarning)
			modeles[nom] = creer_modele(nom).fit(Z_app, y_app)
		avertissements[nom] = sum(issubclass(a.category, ConvergenceWarning) for a in captures)
	return ModelesControles(pretraitement, modeles, avertissements, vides)


def predire(controles: ModelesControles, nom: str, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
	"""(ŷ, probabilités), colonnes des probabilités dans l'ordre de classes_ du modèle."""
	modele = controles.modeles[nom]
	Z = controles.pretraitement.transform(X)
	return modele.predict(Z), modele.predict_proba(Z)
