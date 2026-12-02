"""Tests de l'assemblage, sur de petits fichiers fabriqués dans un dossier temporaire."""
import json

import pandas as pd
import pytest

from etl.transform import Chemins, assembler


def preparer(tmp_path, mesures_a=None, meteo_en_double=False, avec_artificialisation=True):
    """Crée deux stations, A et B, avec leurs fichiers d'entrée."""
    (tmp_path / "chroniques").mkdir()
    mesures_a = mesures_a or [
        {"date_mesure": "2024-01-01", "niveau_nappe_eau": 10.0, "qualification": "Correcte"},
        {"date_mesure": "2024-01-03", "niveau_nappe_eau": 12.0, "qualification": "Correcte"},  # le 2 manque
    ]
    mesures_b = [{"date_mesure": f"2024-01-0{j}", "niveau_nappe_eau": 20.0, "qualification": "Correcte"} for j in (1, 2, 3)]
    for code, mesures in (("A", mesures_a), ("B", mesures_b)):
        (tmp_path / "chroniques" / f"{code}.json").write_text(json.dumps({"code_bss": code, "data": mesures}))

    stations = [{"code_bss": c, "code_departement": "29", "code_commune_insee": "29019", "x": -4.5, "y": 48.4} for c in "AB"]
    (tmp_path / "stations.json").write_text(json.dumps({"data": stations}))

    jours = pd.date_range("2024-01-01", "2024-01-03")
    meteo = pd.DataFrame([
        {"code_bss": c, "date": d, "precipitation_mm": pluie, "temperature_moyenne_c": 8.0,
         "et0_fao_mm": 0.5, "soil_moisture_0_to_7cm": 0.3}
        for c, pluie in (("A", 5.0), ("B", 1.0)) for d in jours
    ])
    if meteo_en_double:
        meteo = pd.concat([meteo, meteo.head(1)])
    meteo.to_parquet(tmp_path / "meteo.parquet")

    pd.DataFrame({"code_bss": ["A", "B"], "CodeEH": ["E1", "E2"], "natureeh": [5, 6],
                  "nb_entites_bdlisa": [1, 1]}).to_parquet(tmp_path / "bdlisa.parquet")
    if avec_artificialisation:
        pd.DataFrame({"code_bss": ["A", "B"], "annee_clc": [2018, 2018],
                      "taux_artificialisation": [0.1, 0.4]}).to_parquet(tmp_path / "artif.parquet")

    return Chemins(chroniques=tmp_path / "chroniques", stations=tmp_path / "stations.json",
                   meteo=tmp_path / "meteo.parquet", bdlisa=tmp_path / "bdlisa.parquet",
                   artificialisation=tmp_path / "artif.parquet", sortie=tmp_path / "sortie.parquet")


def test_un_jour_sans_mesure_garde_sa_ligne_et_sa_pluie(tmp_path):
    tableau = assembler(preparer(tmp_path))
    jour_2 = tableau[(tableau["code_bss"] == "A") & (tableau["date"] == "2024-01-02")]
    assert len(jour_2) == 1
    assert pd.isna(jour_2["niveau"].item())          # niveau vide, jamais comblé
    assert jour_2["precipitation_mm"].item() == 5.0   # la pluie de ce jour est gardée


def test_une_ligne_par_station_et_par_jour(tmp_path):
    tableau = assembler(preparer(tmp_path))
    assert len(tableau) == 6
    assert not tableau.duplicated(subset=["code_bss", "date"]).any()


def test_chaque_station_recoit_sa_propre_meteo(tmp_path):
    tableau = assembler(preparer(tmp_path))
    pluie = tableau.groupby("code_bss")["precipitation_mm"].first()
    assert pluie["A"] == 5.0 and pluie["B"] == 1.0


def test_deux_mesures_le_meme_jour_donnent_leur_moyenne(tmp_path):
    mesures = [{"date_mesure": "2024-01-01", "niveau_nappe_eau": 10.0, "qualification": "Correcte"},
               {"date_mesure": "2024-01-01", "niveau_nappe_eau": 12.0, "qualification": "Correcte"}]
    tableau = assembler(preparer(tmp_path, mesures_a=mesures))
    assert tableau.loc[tableau["code_bss"] == "A", "niveau"].tolist() == [11.0]


def test_une_mesure_incorrecte_est_retiree(tmp_path):
    mesures = [{"date_mesure": "2024-01-01", "niveau_nappe_eau": 10.0, "qualification": "Correcte"},
               {"date_mesure": "2024-01-02", "niveau_nappe_eau": 99.0, "qualification": "Incorrecte"},
               {"date_mesure": "2024-01-03", "niveau_nappe_eau": 12.0, "qualification": "Correcte"}]
    tableau = assembler(preparer(tmp_path, mesures_a=mesures))
    assert 99.0 not in tableau["niveau"].tolist()


def test_une_meteo_en_double_arrete_l_assemblage(tmp_path):
    with pytest.raises(pd.errors.MergeError):
        assembler(preparer(tmp_path, meteo_en_double=True))


def test_sans_artificialisation_l_assemblage_continue(tmp_path):
    tableau = assembler(preparer(tmp_path, avec_artificialisation=False))
    assert tableau["taux_artificialisation"].isna().all()