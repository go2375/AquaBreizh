"""Le modèle AquaBreizh : un XGBoost quantile par horizon, qui apprend la variation du niveau.

prévision(t + H) = niveau(t) + variation prévue, avec une fourchette à 90 %.
Le modèle s'enregistre dans un dossier : un fichier JSON XGBoost par horizon
et un fichier metadata.json (variables, stations connues, version, métriques).
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from models import config


class ModeleNappe:
    def __init__(self, nom_configuration="retenu", horizons=config.HORIZONS_JOURS, parametres=None):
        if nom_configuration not in config.CONFIGURATIONS:
            raise ValueError(f"Configuration inconnue : {nom_configuration}")
        self.nom_configuration = nom_configuration
        self.colonnes = config.colonnes_de(config.CONFIGURATIONS[nom_configuration])
        self.horizons = tuple(horizons)
        self.parametres = {**config.PARAMETRES_XGB, **(parametres or {})}
        self.stations = []
        self.modeles = {}
        self.arbres = {}
        self.metadonnees = {}

    # ---------- préparation ----------
    def preparer_X(self, lignes):
        X = lignes[self.colonnes].copy()
        if "code_bss" in X:
            X["code_bss"] = pd.Categorical(X["code_bss"].astype(str), categories=self.stations)
        return X

    # ---------- entraînement ----------
    def entrainer(self, lignes_par_horizon, validation_par_horizon=None, arbres_par_horizon=None):
        """Un XGBoost par horizon.

        - lignes_par_horizon : {H: lignes d'apprentissage avec les variables et variation_jH} ;
        - validation_par_horizon : {H: lignes de validation}. Si donné, l'arrêt précoce choisit
          le nombre d'arbres : on s'arrête quand l'erreur de validation ne baisse plus ;
        - arbres_par_horizon : {H: nombre d'arbres} imposé (réentraînement final sur tout).
        """
        toutes = pd.concat(lignes_par_horizon.values())
        self.stations = sorted(toutes["code_bss"].astype(str).unique())
        self.arbres = {}
        for H in self.horizons:
            lignes = lignes_par_horizon[H]
            parametres = dict(self.parametres)
            if arbres_par_horizon:
                parametres["n_estimators"] = int(arbres_par_horizon[H])
            validation = validation_par_horizon.get(H) if validation_par_horizon else None
            modele = xgb.XGBRegressor(**parametres)
            if validation is not None and len(validation):
                modele.set_params(early_stopping_rounds=config.ARRET_PRECOCE_TOURS)
                modele.fit(self.preparer_X(lignes), lignes[f"variation_j{H}"],
                           eval_set=[(self.preparer_X(validation), validation[f"variation_j{H}"])], verbose=False)
                self.arbres[H] = modele.best_iteration + 1
                self.modeles[H] = modele.get_booster()[: self.arbres[H]]   # on garde les arbres utiles
            else:
                modele.fit(self.preparer_X(lignes), lignes[f"variation_j{H}"])
                self.arbres[H] = parametres["n_estimators"]
                self.modeles[H] = modele.get_booster()   # le Booster s'enregistre sans dépendre de scikit-learn
        self.metadonnees = {
            "configuration": self.nom_configuration,
            "variables": self.colonnes,
            "stations": self.stations,
            "horizons": list(self.horizons),
            "quantiles": list(config.QUANTILES),
            "arbres_par_horizon": {str(H): int(n) for H, n in self.arbres.items()},
            "entraine_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "nb_lignes": {str(H): int(len(lignes_par_horizon[H])) for H in self.horizons},
            "derniere_date_apprise": str(toutes["date"].max().date()),
        }
        return self

    # ---------- prévision ----------
    def prevoir(self, lignes, H):
        """Renvoie pred, bas, haut (en m) pour chaque ligne, à l'horizon H."""
        if H not in self.modeles:
            raise ValueError(f"Horizon non disponible : {H}")
        inconnues = set(lignes["code_bss"].astype(str)) - set(self.stations)
        if "code_bss" in self.colonnes and inconnues:
            raise ValueError(f"Stations inconnues du modèle : {sorted(inconnues)}")
        q = np.sort(self.modeles[H].inplace_predict(self.preparer_X(lignes)), axis=1)   # quantiles jamais croisés
        niveau = lignes["niveau"].to_numpy()
        return pd.DataFrame({"pred": niveau + q[:, 1], "bas": niveau + q[:, 0], "haut": niveau + q[:, 2]},
                            index=lignes.index)

    # ---------- explication (SHAP) ----------
    def expliquer(self, lignes, H, quantile=0.5):
        """Valeurs SHAP de la prévision médiane (par défaut), calculées nativement par XGBoost.

        Renvoie un tableau : une ligne par prévision, une colonne par variable (en mètres),
        plus « base » (la variation moyenne apprise). Pour chaque ligne :
            base + somme des contributions = variation prévue,
        donc niveau du jour + base + somme des contributions = niveau prévu.
        Une contribution positive fait monter la prévision, une négative la fait baisser.
        """
        if H not in self.modeles:
            raise ValueError(f"Horizon non disponible : {H}")
        X = self.preparer_X(lignes)
        contributions = self.modeles[H].predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
        if contributions.ndim == 3:   # (lignes, quantiles, variables + base) pour le modèle quantile
            contributions = contributions[:, list(config.QUANTILES).index(quantile), :]
        return pd.DataFrame(contributions, columns=[*self.colonnes, "base"], index=lignes.index)

    # ---------- enregistrement ----------
    def enregistrer(self, dossier):
        dossier = Path(dossier)
        dossier.mkdir(parents=True, exist_ok=True)
        for H, modele in self.modeles.items():
            modele.save_model(dossier / f"xgb_j{H}.json")
        (dossier / "metadata.json").write_text(json.dumps(self.metadonnees, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
        return dossier

    @classmethod
    def charger(cls, dossier):
        dossier = Path(dossier)
        meta = json.loads((dossier / "metadata.json").read_text(encoding="utf-8"))
        instance = cls(meta["configuration"], horizons=meta["horizons"])
        instance.stations = meta["stations"]
        instance.arbres = {int(H): n for H, n in meta.get("arbres_par_horizon", {}).items()}
        instance.metadonnees = meta
        for H in instance.horizons:
            booster = xgb.Booster()
            booster.load_model(dossier / f"xgb_j{H}.json")
            instance.modeles[H] = booster
        return instance