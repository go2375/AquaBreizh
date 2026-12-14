"""Paramètres du modèle AquaBreizh, figés par le benchmark (docs/decisions.md).

Une seule définition, lue par l'entraînement, l'évaluation, l'API et le monitorage.
"""

import os
from pathlib import Path

import numpy as np

from features.build_features import GROUPES_VARIABLES

RACINE_PROJET = Path(__file__).resolve().parents[2]
FICHIER_FEATURES = Path(os.getenv("AQUABREIZH_FEATURES", RACINE_PROJET / "data" / "processed" / "features.parquet"))
DOSSIER_MODELES = Path(os.getenv("AQUABREIZH_MODELES", RACINE_PROJET / "models"))
DOSSIER_RAPPORTS = Path(os.getenv("AQUABREIZH_RAPPORTS", RACINE_PROJET / "reports" / "modele"))

# --- Ce que l'on prévoit ---
HORIZONS_JOURS = (7, 14, 30)
QUANTILES = (0.05, 0.5, 0.95)          # fourchette à 90 %
PAS_ORIGINES_JOURS = 7                 # une prévision par semaine et par station, comme au benchmark

# --- Modèles retenus (partie 11 du benchmark) ---
CONFIGURATIONS = {
    "retenu": ["socle", "meteo", "humidite_sol", "statique", "code_bss"],   # « XGBoost + statique + station »
    "secours": ["socle"],                                                    # « XGBoost socle » : Hub'Eau seulement
}

GRAINE = 42
PARAMETRES_XGB = dict(
    objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES), tree_method="hist",
    n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=5, random_state=GRAINE, enable_categorical=True,
)

# --- Règle de réussite (fixée avant les essais) ---
SEUIL_GAIN = 0.10                      # au moins 10 % d'erreur en moins que la persistance...
NB_REGIMES_A_GAGNER = 2                # ... dans au moins 2 régimes sur 3
COUVERTURE_CIBLE, TOLERANCE_COUVERTURE = 0.90, 0.10

# --- Découpage dans le temps de chaque entraînement (C12, C13) ---
#   apprentissage | validation (12 mois) | test (12 derniers mois)
# - validation : choisit le nombre d'arbres par arrêt précoce, puis mesure le modèle ;
# - test : jamais vu ni utilisé pour un choix, il décide seul de la livraison (règle de réussite).
DUREE_VALIDATION_JOURS = 365
DUREE_TEST_JOURS = 365
DUREE_CONTROLE_JOURS = DUREE_TEST_JOURS   # nom utilisé par le monitorage
ARRET_PRECOCE_TOURS = 50                  # on arrête si la validation ne progresse plus pendant 50 arbres

# --- Suivi des essais (service MLflow, C8) : l'expérience sur laquelle les comptes ont leurs droits ---
EXPERIENCE_MLFLOW = os.getenv("MLFLOW_EXPERIMENT", "aquabreizh-niveaux-nappes")


def colonnes_de(groupes):
    """Liste des variables d'une configuration ("code_bss" = identifiant de station)."""
    colonnes = []
    for g in groupes:
        colonnes += ["code_bss"] if g == "code_bss" else GROUPES_VARIABLES[g]
    return colonnes