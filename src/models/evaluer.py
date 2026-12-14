"""Métriques et règle de réussite, identiques à celles du benchmark."""

import numpy as np
import pandas as pd

from models import config


def metriques(reel, pred, pred_persistance, bas=None, haut=None):
    reel, pred, persistance = (np.asarray(v, dtype=float) for v in (reel, pred, pred_persistance))
    if len(reel) == 0:
        raise ValueError("Aucune ligne à évaluer")
    mae = float(np.mean(np.abs(reel - pred)))
    mae_persistance = float(np.mean(np.abs(reel - persistance)))
    resultat = {
        "n": int(len(reel)),
        "mae_m": mae,
        "mae_persistance_m": mae_persistance,
        "gain_persistance": 1 - mae / mae_persistance if mae_persistance > 0 else float("nan"),
    }
    if bas is not None:
        bas, haut = np.asarray(bas, dtype=float), np.asarray(haut, dtype=float)
        resultat["couverture"] = float(np.mean((reel >= bas) & (reel <= haut)))
        resultat["largeur_m"] = float(np.mean(haut - bas))
    return resultat


def evaluer_horizon(lignes, prevision, H):
    """Métriques globales et par régime. `lignes` doit contenir la colonne regime."""
    table = lignes.join(prevision)
    globales = metriques(table[f"cible_j{H}"], table["pred"], table["niveau"], table["bas"], table["haut"])
    par_regime = {
        regime: metriques(g[f"cible_j{H}"], g["pred"], g["niveau"], g["bas"], g["haut"])
        for regime, g in table.groupby("regime")
    }
    return {"horizon": H, "global": globales, "regimes": par_regime}


def regle_tenue(evaluation, exiger_couverture=True):
    """La règle de réussite du benchmark, appliquée à un horizon.

    exiger_couverture=False : seul le gain sur la persistance est exigé. Utilisé par la
    chaîne de pull request sur l'échantillon versionné (4 stations), où la couverture
    n'est pas représentative ; la règle complète s'applique aux données complètes."""
    gains = [m["gain_persistance"] for m in evaluation["regimes"].values()]
    regimes_gagnes = int(sum(g >= config.SEUIL_GAIN for g in gains))
    couverture = evaluation["global"]["couverture"]
    couverture_ok = abs(couverture - config.COUVERTURE_CIBLE) <= config.TOLERANCE_COUVERTURE
    # Avec moins de 2 régimes présents (petit échantillon), on exige de gagner tous ceux présents.
    a_gagner = min(config.NB_REGIMES_A_GAGNER, len(gains))
    return {
        "regimes_gagnes": regimes_gagnes,
        "regimes_presents": len(gains),
        "couverture": couverture,
        "couverture_exigee": exiger_couverture,
        "tenue": bool(regimes_gagnes >= a_gagner and a_gagner > 0 and (couverture_ok or not exiger_couverture)),
    }


def tableau(evaluations):
    """Mise à plat pour le rapport CSV."""
    lignes = []
    for ev in evaluations:
        lignes.append({"horizon": ev["horizon"], "segment": "global", **ev["global"]})
        for regime, m in ev["regimes"].items():
            lignes.append({"horizon": ev["horizon"], "segment": regime, **m})
    return pd.DataFrame(lignes)