"""Tests anti-fuite et tests de calcul des variables."""
import numpy as np
import pandas as pd
import pytest

from features.build_features import COLONNES_CIBLES, GROUPES_VARIABLES, construire_variables

DATE_ORIGINE = pd.Timestamp("2021-06-15")


def base_exemple(nb_jours=800, stations=("A", "B")):
    """Une ligne par station et par jour, comme la sortie de transform.py."""
    generateur = np.random.default_rng(0)
    jours = pd.date_range("2020-01-01", periods=nb_jours, freq="D")
    morceaux = []
    for numero, code in enumerate(stations):
        jour_annee = jours.dayofyear.to_numpy()
        morceaux.append(pd.DataFrame({
            "code_bss": code, "date": jours,
            "niveau": 10 + numero + np.cos(2 * np.pi * jour_annee / 365) + generateur.normal(0, 0.05, nb_jours),
            "precipitation_mm": generateur.gamma(0.6, 4.0, nb_jours),
            "temperature_moyenne_c": 12 + 6 * np.sin(2 * np.pi * jour_annee / 365),
            "et0_fao_mm": 1.5 + np.sin(2 * np.pi * jour_annee / 365),
            "soil_moisture_0_to_7cm": 0.3 + 0.05 * np.cos(2 * np.pi * jour_annee / 365),
            "themeeh": 3, "natureeh": 5, "milieueh": 2, "taux_artificialisation": 0.1 * (numero + 1),
        }))
    return pd.concat(morceaux, ignore_index=True)


def variables_du_jour(tableau, date, code="A"):
    colonnes = [c for groupe in GROUPES_VARIABLES.values() for c in groupe]
    return tableau.loc[(tableau["code_bss"] == code) & (tableau["date"] == date), colonnes].iloc[0]


def test_aucune_variable_ne_change_si_on_modifie_le_futur():
    base = base_exemple()
    avant = construire_variables(base)
    modifiee = base.copy()
    futur = modifiee["date"] > DATE_ORIGINE
    modifiee.loc[futur, ["niveau", "precipitation_mm", "temperature_moyenne_c", "et0_fao_mm", "soil_moisture_0_to_7cm"]] = 999.0
    apres = construire_variables(modifiee)
    pd.testing.assert_series_equal(variables_du_jour(avant, DATE_ORIGINE), variables_du_jour(apres, DATE_ORIGINE))


def test_aucune_cible_n_est_dans_les_groupes_de_variables():
    variables = {c for groupe in GROUPES_VARIABLES.values() for c in groupe}
    assert not variables & set(COLONNES_CIBLES)


def test_la_cible_j30_est_le_niveau_trente_jours_plus_tard():
    tableau = construire_variables(base_exemple())
    a = tableau[tableau["code_bss"] == "A"].set_index("date")
    assert a.loc[DATE_ORIGINE, "cible_j30"] == a.loc[DATE_ORIGINE + pd.Timedelta(days=30), "niveau"]
    assert a.loc[DATE_ORIGINE, "variation_j30"] == pytest.approx(a.loc[DATE_ORIGINE, "cible_j30"] - a.loc[DATE_ORIGINE, "niveau"])


def test_les_retards_et_les_cibles_ne_passent_pas_d_une_station_a_l_autre():
    tableau = construire_variables(base_exemple())
    premier_jour_b = tableau[(tableau["code_bss"] == "B")].iloc[0]
    dernier_jour_a = tableau[(tableau["code_bss"] == "A")].iloc[-1]
    assert pd.isna(premier_jour_b["niveau_j1"])
    assert pd.isna(dernier_jour_a["cible_j7"])


def test_la_pluie_sur_sept_jours_est_la_somme_des_sept_derniers_jours():
    base = base_exemple()
    tableau = construire_variables(base)
    a = base[base["code_bss"] == "A"].set_index("date")["precipitation_mm"]
    attendu = a.loc[DATE_ORIGINE - pd.Timedelta(days=6):DATE_ORIGINE].sum()
    assert variables_du_jour(tableau, DATE_ORIGINE)["pluie_7j"] == pytest.approx(attendu)


def test_l_indice_de_pluie_anterieure_suit_sa_formule():
    tableau = construire_variables(base_exemple())
    a = tableau[tableau["code_bss"] == "A"].set_index("date")
    veille = DATE_ORIGINE - pd.Timedelta(days=1)
    attendu = a.loc[DATE_ORIGINE, "precipitation_mm"] + 0.94 * a.loc[veille, "indice_pluie_anterieure"]
    assert a.loc[DATE_ORIGINE, "indice_pluie_anterieure"] == pytest.approx(attendu)


def test_un_calendrier_avec_un_trou_est_refuse():
    base = base_exemple().drop(index=10)
    with pytest.raises(ValueError, match="continu"):
        construire_variables(base)


def test_les_codes_bdlisa_deviennent_des_libelles():
    tableau = construire_variables(base_exemple())
    assert tableau["theme_label"].iloc[0] == "Socle"


def test_le_tableau_recu_n_est_pas_modifie():
    base = base_exemple()
    copie = base.copy()
    construire_variables(base)
    pd.testing.assert_frame_equal(base, copie)


def test_les_stations_exclues_sont_retirees_et_les_autres_gardees():
    from features.build_features import exclure_stations
    tableau = pd.DataFrame({"code_bss": ["A", "A", "B"], "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-01"])})
    resultat = exclure_stations(tableau, {"A": "test"})
    assert resultat["code_bss"].tolist() == ["B"]
    assert len(tableau) == 3