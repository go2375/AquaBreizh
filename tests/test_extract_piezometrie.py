"""Tests de l'extraction piézométrique, avec un faux Hub'Eau (aucun appel à internet)."""
import json

import pytest

from etl import extract_piezometrie as piezo


@pytest.fixture(autouse=True)
def sans_pause(monkeypatch):
    monkeypatch.setattr(piezo.time, "sleep", lambda _: None)


class FausseReponse:
    def __init__(self, code, contenu=None):
        self.status_code, self._contenu, self.text = code, contenu or {}, "message de Hub'Eau"

    def json(self):
        return self._contenu


class FauxHubEau:
    """Simule l'API : `mesures` est la chronique complète d'une station."""
    def __init__(self, mesures, compte_annonce=None, erreurs=()):
        self.mesures, self.compte = mesures, compte_annonce
        self.erreurs = list(erreurs)  # codes HTTP renvoyés avant de répondre normalement
        self.appels = []

    def get(self, url, params, timeout):
        self.appels.append(params)
        if self.erreurs:
            return FausseReponse(self.erreurs.pop(0))
        choisies = [m for m in self.mesures
                    if params.get("date_debut_mesure", "") <= m["date_mesure"] <= params.get("date_fin_mesure", "9999")]
        debut = (params["page"] - 1) * params["size"]
        compte = self.compte if self.compte is not None else len(choisies)
        return FausseReponse(200, {"count": compte, "data": choisies[debut:debut + params["size"]]})


def mesures(nb, depart="2020-01-01"):
    from datetime import date, timedelta
    d0 = date.fromisoformat(depart)
    return [{"date_mesure": (d0 + timedelta(days=i)).isoformat(), "niveau_nappe_eau": 10.0 + i / 100} for i in range(nb)]


def test_la_pagination_recupere_toutes_les_mesures(monkeypatch):
    monkeypatch.setattr(piezo, "TAILLE_PAGE", 3)
    hub = FauxHubEau(mesures(7))
    assert len(piezo.telecharger_mesures(hub, "A", "2020-01-01", "2020-12-31")) == 7


def test_une_chronique_incomplete_est_detectee(monkeypatch):
    monkeypatch.setattr(piezo, "TAILLE_PAGE", 3)
    hub = FauxHubEau(mesures(7), compte_annonce=10)  # Hub'Eau annonce 10 mais n'en donne que 7
    with pytest.raises(ValueError, match="incomplète"):
        piezo.telecharger_mesures(hub, "A", "2020-01-01", "2020-12-31")


def test_au_dela_de_la_limite_on_coupe_la_periode(monkeypatch):
    monkeypatch.setattr(piezo, "LIMITE_LIGNES_PAR_REQUETE", 100)
    hub = FauxHubEau(mesures(400))  # 400 jours, plus que la limite de 100
    resultat = piezo.telecharger_mesures(hub, "A", "2020-01-01", "2021-12-31")
    assert len(resultat) == 400
    assert len({m["date_mesure"] for m in resultat}) == 400  # aucune mesure en double


def test_les_deux_moities_couvrent_la_periode_sans_trou_ni_chevauchement():
    assert piezo.couper_en_deux("2020-01-01", "2020-01-10") == [
        ("2020-01-01", "2020-01-05"), ("2020-01-06", "2020-01-10")]


def test_une_journee_au_dela_de_la_limite_est_signalee(monkeypatch):
    monkeypatch.setattr(piezo, "LIMITE_LIGNES_PAR_REQUETE", 1)
    hub = FauxHubEau([{"date_mesure": "2020-01-01"}] * 3)
    with pytest.raises(ValueError, match="seule journée"):
        piezo.telecharger_mesures(hub, "A", "2020-01-01", "2020-01-01")


def test_une_erreur_serveur_est_reessayee():
    hub = FauxHubEau(mesures(2), erreurs=[503])
    assert piezo.appeler_api(hub, "url", {"page": 1, "size": 10})["count"] == 2
    assert len(hub.appels) == 2


def test_une_requete_refusee_n_est_pas_reessayee():
    hub = FauxHubEau(mesures(2), erreurs=[400, 400, 400])
    with pytest.raises(ValueError, match="400"):
        piezo.appeler_api(hub, "url", {"page": 1, "size": 10})
    assert len(hub.appels) == 1


def test_la_fusion_ajoute_sans_doublon_et_trie():
    anciennes = mesures(3)
    nouvelles = mesures(3, depart="2020-01-03")  # le 3 janvier est en commun
    fusion = piezo.fusionner_mesures(anciennes, nouvelles)
    dates = [m["date_mesure"] for m in fusion]
    assert dates == sorted(set(dates)) and len(dates) == 5


def test_la_mise_a_jour_ne_demande_que_les_dates_recentes(tmp_path, monkeypatch):
    monkeypatch.setattr(piezo, "DOSSIER_CHRONIQUES", tmp_path)
    chemin = piezo.fichier_chronique("A/F1")
    chemin.write_text(json.dumps({"data": mesures(3)}), encoding="utf-8")
    hub = FauxHubEau(mesures(5))
    assert piezo.traiter_station(hub, "A/F1", mise_a_jour=True) == "mise_a_jour"
    assert hub.appels[0]["date_debut_mesure"] == "2020-01-04"  # lendemain de la dernière mesure
    assert len(json.loads(chemin.read_text(encoding="utf-8"))["data"]) == 5


def test_une_chronique_deja_presente_n_est_pas_retelechargee(tmp_path, monkeypatch):
    monkeypatch.setattr(piezo, "DOSSIER_CHRONIQUES", tmp_path)
    piezo.fichier_chronique("A").write_text(json.dumps({"data": []}), encoding="utf-8")
    hub = FauxHubEau(mesures(5))
    assert piezo.traiter_station(hub, "A", mise_a_jour=False) == "deja_presente"
    assert hub.appels == []


def test_le_nom_de_fichier_remplace_la_barre_oblique():
    assert piezo.fichier_chronique("02388X0060/F1").name == "02388X0060_F1.json"


def test_l_ecriture_ne_laisse_pas_de_fichier_temporaire(tmp_path):
    chemin = tmp_path / "x.json"
    piezo.ecrire_json(chemin, {"data": [1]})
    assert json.loads(chemin.read_text(encoding="utf-8")) == {"data": [1]}
    assert not list(tmp_path.glob("*.tmp"))