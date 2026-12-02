"""Tests de l'extraction météo, sans appel à internet."""
import pandas as pd
import pytest
import requests

from etl import extract_meteo_avec_humidite as meteo


def reponse_exemple(nb_jours=3):
    jours = pd.date_range("2024-01-01", periods=nb_jours, freq="D")
    heures = pd.date_range("2024-01-01", periods=24 * nb_jours, freq="h")
    return {
        "daily": {
            "time": [j.strftime("%Y-%m-%d") for j in jours],
            "precipitation_sum": [1.0, 0.0, 2.5][:nb_jours],
            "temperature_2m_mean": [8.0, 9.0, 7.5][:nb_jours],
            "et0_fao_evapotranspiration": [0.5, 0.6, 0.4][:nb_jours],
        },
        "hourly": {
            "time": [h.strftime("%Y-%m-%dT%H:%M") for h in heures],
            # humidité 0,30 le premier jour, 0,40 le deuxième, 0,50 le troisième
            "soil_moisture_0_to_7cm": [0.30] * 24 + [0.40] * 24 + [0.50] * 24,
        },
    }


def test_une_ligne_par_jour_avec_les_noms_aquabreizh():
    tableau = meteo.reponse_en_tableau(reponse_exemple(), "BSS_A")
    assert list(tableau.columns) == meteo.COLONNES_SORTIE
    assert len(tableau) == 3


def test_l_humidite_horaire_devient_une_moyenne_journaliere():
    tableau = meteo.reponse_en_tableau(reponse_exemple(), "BSS_A")
    assert tableau["soil_moisture_0_to_7cm"].tolist() == pytest.approx([0.30, 0.40, 0.50])


def test_une_reponse_sans_bloc_journalier_est_refusee():
    with pytest.raises(ValueError):
        meteo.reponse_en_tableau({"hourly": {}}, "BSS_A")


def test_un_jour_manquant_est_detecte():
    tableau = meteo.reponse_en_tableau(reponse_exemple(), "BSS_A").drop(index=1)
    with pytest.raises(ValueError, match="jour"):
        meteo.controler_meteo(tableau, {"BSS_A"})


def test_une_pluie_negative_est_detectee():
    tableau = meteo.reponse_en_tableau(reponse_exemple(), "BSS_A")
    tableau.loc[0, "precipitation_mm"] = -1
    with pytest.raises(ValueError, match="négatives"):
        meteo.controler_meteo(tableau, {"BSS_A"})


def test_une_station_sans_meteo_est_detectee():
    tableau = meteo.reponse_en_tableau(reponse_exemple(), "BSS_A")
    with pytest.raises(ValueError, match="BSS_B"):
        meteo.controler_meteo(tableau, {"BSS_A", "BSS_B"})


class FausseReponse:
    def __init__(self, code, contenu=None, entetes=None):
        self.status_code, self._contenu, self.headers = code, contenu, entetes or {}

    def json(self):
        return self._contenu

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"erreur {self.status_code}")


class FausseSession:
    """Renvoie d'abord une limite d'appels (429), puis une vraie réponse."""
    def __init__(self):
        self.reponses = [FausseReponse(429, entetes={"Retry-After": "0"}), FausseReponse(200, {"ok": True})]
        self.appels = 0

    def get(self, url, params, timeout):
        self.appels += 1
        return self.reponses.pop(0)


def test_apres_une_limite_d_appels_on_reessaie(monkeypatch):
    monkeypatch.setattr(meteo.time, "sleep", lambda _: None)
    session = FausseSession()
    assert meteo.appeler_api("https://exemple", {}, session=session) == {"ok": True}
    assert session.appels == 2
