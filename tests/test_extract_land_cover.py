"""Tests du calcul du taux d'artificialisation."""
import pandas as pd
import pytest

from etl.extract_land_cover import calculer_taux, filtrer_bretagne, garder_dernier_millesime


def clc_exemple():
    return pd.DataFrame({
        "NUM_COM": ["29019", "29019", "1004", "35238"],
        "ANNEE": [2012, 2018, 2018, 2018],
        "CLC_1": [10, 20, 5, 0],
        "CLC_2": [60, 50, 45, 0],
        "CLC_3": [20, 20, 50, 0],
        "CLC_4": [5, 5, 0, 0],
        "CLC_5": [5, 5, 0, 0],
    })


def test_le_taux_est_la_part_de_surface_artificialisee():
    taux = calculer_taux(clc_exemple())
    assert taux.loc[1, "taux_artificialisation"] == pytest.approx(0.20)


def test_le_tableau_recu_n_est_pas_modifie():
    clc = clc_exemple()
    copie = clc.copy()
    calculer_taux(clc)
    pd.testing.assert_frame_equal(clc, copie)


def test_une_surface_totale_nulle_donne_un_taux_vide():
    taux = calculer_taux(clc_exemple())
    assert pd.isna(taux.loc[3, "taux_artificialisation"])


def test_le_code_insee_est_complete_sur_cinq_caracteres():
    taux = calculer_taux(clc_exemple())
    assert taux.loc[2, "code_insee"] == "01004"


def test_on_garde_le_millesime_le_plus_recent():
    dernier = garder_dernier_millesime(calculer_taux(clc_exemple()))
    assert dernier.loc[dernier["code_insee"] == "29019", "annee_clc"].item() == 2018


def test_seules_les_communes_bretonnes_sont_gardees():
    bretagne = filtrer_bretagne(calculer_taux(clc_exemple()))
    assert set(bretagne["code_insee"].str[:2]) <= {"22", "29", "35", "56"}