"""Chargement, validation et découpage des données du modèle.

La validation est la première étape de la chaîne du modèle (C13) : si elle
échoue, rien n'est entraîné.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import config  # noqa: E402

journal = logging.getLogger("aquabreizh.modele.donnees")


class DonneesInvalides(ValueError):
    """Les données ne respectent pas le contrat attendu par le modèle."""


# Plages plausibles : au-delà, c'est une erreur de collecte, pas une nappe.
PLAGES = {
    "niveau": (-50.0, 500.0),             # m NGF, Pays de Brest
    "pluie_7j": (0.0, 1000.0),            # mm
    "etp_7j": (0.0, 200.0),               # mm
    "taux_artificialisation": (0.0, 1.0),
}
TAUX_MANQUANTS_MAX = {"niveau": 0.30}     # au-delà, la station n'est plus exploitable


def colonnes_requises():
    colonnes = {"code_bss", "date"}
    for groupes in config.CONFIGURATIONS.values():
        colonnes |= {c for c in config.colonnes_de(groupes) if c != "code_bss"}
    colonnes |= {f"cible_j{h}" for h in config.HORIZONS_JOURS} | {f"variation_j{h}" for h in config.HORIZONS_JOURS}
    return colonnes


def valider_donnees(df):
    """Vérifie le contrat des données. Lève DonneesInvalides avec la liste de tous les problèmes."""
    problemes = []
    manquantes = colonnes_requises() - set(df.columns)
    if manquantes:
        problemes.append(f"colonnes manquantes : {sorted(manquantes)}")
    if df.empty:
        problemes.append("tableau vide")
    if not problemes:
        if not pd.api.types.is_datetime64_any_dtype(df["date"]):
            problemes.append("la colonne date n'est pas une date")
        doublons = int(df.duplicated(["code_bss", "date"]).sum())
        if doublons:
            problemes.append(f"{doublons} doublons station-date")
        for colonne, (bas, haut) in PLAGES.items():
            valeurs = df[colonne].dropna()
            hors = int(((valeurs < bas) | (valeurs > haut)).sum())
            if hors:
                problemes.append(f"{colonne} : {hors} valeurs hors de [{bas}, {haut}]")
        for colonne, taux_max in TAUX_MANQUANTS_MAX.items():
            taux = df[colonne].isna().mean()
            if taux > taux_max:
                problemes.append(f"{colonne} : {taux:.0%} de valeurs manquantes (max {taux_max:.0%})")
        # Anti-fuite : la variation doit être la cible moins le niveau du jour.
        for h in config.HORIZONS_JOURS:
            ecart = (df[f"cible_j{h}"] - df["niveau"] - df[f"variation_j{h}"]).abs().max()
            if pd.notna(ecart) and ecart > 1e-6:
                problemes.append(f"variation_j{h} incohérente avec cible_j{h} - niveau")
    if problemes:
        raise DonneesInvalides(" ; ".join(problemes))
    journal.info("Données valides : %d lignes, %d stations", len(df), df["code_bss"].nunique())
    return True


def charger(chemin=None):
    df = pd.read_parquet(chemin or config.FICHIER_FEATURES)
    df["code_bss"] = df["code_bss"].astype(str).astype("category")
    return df.sort_values(["code_bss", "date"]).reset_index(drop=True)


def origines(df):
    """Une origine de prévision par semaine, alignée sur la première date (comme au benchmark)."""
    premiere = df["date"].min()
    return df[((df["date"] - premiere).dt.days % config.PAS_ORIGINES_JOURS) == 0]


def lignes_horizon(df, H):
    """Lignes utilisables à l'horizon H : niveau du jour et niveau réel à t + H connus."""
    lignes = origines(df)
    lignes = lignes[lignes["niveau"].notna() & lignes[f"cible_j{H}"].notna()].copy()
    lignes["date_cible"] = lignes["date"] + pd.Timedelta(H, unit="D")
    return lignes


def bornes_periodes(fin_donnees, duree_validation=None, duree_test=None):
    """Dates de début de la validation et du test, en partant de la dernière date connue."""
    duree_validation = duree_validation or config.DUREE_VALIDATION_JOURS
    duree_test = duree_test or config.DUREE_TEST_JOURS
    debut_test = pd.Timestamp(fin_donnees) - pd.Timedelta(duree_test, unit="D")
    debut_validation = debut_test - pd.Timedelta(duree_validation, unit="D")
    return debut_validation, debut_test


def decouper_temporel(lignes, fin_donnees, duree_validation=None, duree_test=None):
    """Sépare apprentissage, validation et test, dans le temps et sans chevauchement :
    - apprentissage : la date cible (t + H) est avant le début de la validation ;
    - validation : prévision faite pendant la validation, cible connue avant le début du test ;
    - test : prévision faite pendant les derniers jours (par défaut 12 mois).
    Les lignes à cheval entre deux périodes sont jetées (anti-fuite)."""
    debut_validation, debut_test = bornes_periodes(fin_donnees, duree_validation, duree_test)
    apprentissage = lignes[lignes["date_cible"] <= debut_validation]
    validation = lignes[(lignes["date"] > debut_validation) & (lignes["date_cible"] <= debut_test)]
    test = lignes[lignes["date"] > debut_test]
    return apprentissage, validation, test


def seuils_regime(df_reference):
    """Quantiles 10 % et 30 % du niveau de chaque station, sur la période de référence."""
    seuils = df_reference.groupby("code_bss", observed=True)["niveau"].quantile([0.10, 0.30]).unstack()
    seuils.columns = ["q10", "q30"]
    return seuils


def ajouter_regime(lignes, seuils, H):
    lignes = lignes.join(seuils, on="code_bss")
    reel = lignes[f"cible_j{H}"]
    lignes["regime"] = np.select([reel < lignes["q10"], reel < lignes["q30"]], ["très bas", "bas"], default="normal")
    return lignes


if __name__ == "__main__":   # étape « test des données » de la chaîne : python src/models/donnees.py fichier.parquet
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s : %(message)s")
    try:
        valider_donnees(charger(sys.argv[1] if len(sys.argv) > 1 else None))
    except DonneesInvalides as erreur:
        journal.error("Données invalides : %s", erreur)
        sys.exit(2)