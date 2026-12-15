"""Tests de l'API AquaBreizh : chaque point de terminaison, ses cas normaux et ses cas d'erreur.

Les tests utilisent un petit modèle entraîné sur des données synthétiques (4 stations),
un fichier de comptes temporaire et une clé de test : ils ne touchent ni aux vraies données ni aux vrais comptes.
"""

import json
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient
from test_build_features import base_exemple

from api import securite
from api.main import creer_app
from api.parametres import ConfigurationInvalide, Parametres
from api.service import ServicePrevision
from features.build_features import construire_variables
from models import config, donnees
from models.modele import ModeleNappe

SECRET = "cle-de-test-uniquement-0123456789abcdef"  # noqa: S105 (clé de test, jamais utilisée en vrai)
MDP = {"jean.depuis": "mot-de-passe-jean-123", "admin.api": "mot-de-passe-admin-456"}


# ---------- préparation (une fois pour tous les tests) ----------
@pytest.fixture(scope="session")
def fichiers(tmp_path_factory):
    dossier = tmp_path_factory.mktemp("api")
    df = construire_variables(base_exemple(1500, ("A", "B", "C", "D")), exclues={})
    features = dossier / "features.parquet"
    df.to_parquet(features)
    df = donnees.charger(features)
    lignes = {H: donnees.lignes_horizon(df, H) for H in config.HORIZONS_JOURS}
    ModeleNappe("retenu", parametres={"n_estimators": 20}).entrainer(lignes).enregistrer(dossier / "retenu")
    utilisateurs = dossier / "utilisateurs.json"
    utilisateurs.write_text(json.dumps({
        "jean.depuis": {"hash": securite.hacher_mot_de_passe(MDP["jean.depuis"]), "role": "consultation"},
        "admin.api": {"hash": securite.hacher_mot_de_passe(MDP["admin.api"]), "role": "admin"},
    }))
    return {"modele": dossier / "retenu", "features": features, "utilisateurs": utilisateurs}


def parametres(fichiers, **autres):
    return Parametres(secret_jwt=SECRET, fichier_utilisateurs=fichiers["utilisateurs"],
                      dossier_modele=fichiers["modele"], fichier_features=fichiers["features"], **autres)


@pytest.fixture
def client(fichiers):
    with TestClient(creer_app(parametres(fichiers))) as c:
        yield c


def entete(client, nom="jean.depuis"):
    reponse = client.post("/v1/auth/jeton", data={"username": nom, "password": MDP[nom]})
    assert reponse.status_code == 200
    return {"Authorization": f"Bearer {reponse.json()['access_token']}"}


# ---------- /v1/sante ----------
def test_sante_publique(client):
    r = client.get("/v1/sante")
    assert r.status_code == 200
    assert r.json() == {"statut": "ok", "modele_charge": True, "version_api": "1.0.0"}


def test_sante_signale_un_modele_absent(fichiers, tmp_path):
    p = Parametres(secret_jwt=SECRET, fichier_utilisateurs=fichiers["utilisateurs"],
                   dossier_modele=tmp_path / "absent", fichier_features=fichiers["features"])
    with TestClient(creer_app(p)) as c:
        assert c.get("/v1/sante").json()["modele_charge"] is False
        assert c.get("/v1/stations", headers=entete(c)).status_code == 503


# ---------- /v1/auth/jeton ----------
def test_jeton_valide(client):
    r = client.post("/v1/auth/jeton", data={"username": "jean.depuis", "password": MDP["jean.depuis"]})
    assert r.status_code == 200
    corps = r.json()
    assert corps["token_type"] == "bearer"  # noqa: S105 (type de jeton, pas un secret)
    assert corps["expire_dans_secondes"] == 1800
    contenu = jwt.decode(corps["access_token"], SECRET, algorithms=["HS256"])
    assert contenu["sub"] == "jean.depuis" and contenu["role"] == "consultation"


@pytest.mark.parametrize("nom, mdp", [("jean.depuis", "mauvais"), ("inconnu", "mot-de-passe-jean-123")])
def test_jeton_refuse(client, nom, mdp):
    r = client.post("/v1/auth/jeton", data={"username": nom, "password": mdp})
    assert r.status_code == 401
    assert r.json()["detail"] == "Identifiants incorrects"   # même message : on ne révèle pas si le compte existe


def test_jeton_formulaire_incomplet(client):
    assert client.post("/v1/auth/jeton", data={"username": "jean.depuis"}).status_code == 422


def test_trop_de_tentatives_de_connexion(fichiers):
    with TestClient(creer_app(parametres(fichiers, limite_connexion_par_minute=3))) as c:
        codes = [c.post("/v1/auth/jeton", data={"username": "x", "password": "y"}).status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]


# ---------- protection des routes ----------
ROUTES_PROTEGEES = [("get", "/v1/stations"), ("get", "/v1/previsions?code_bss=A"),
                    ("get", "/v1/explications?code_bss=A"), ("get", "/v1/modele"), ("post", "/v1/modele/recharger")]


@pytest.mark.parametrize("methode, route", ROUTES_PROTEGEES)
def test_sans_jeton_401(client, methode, route):
    r = getattr(client, methode)(route)
    assert r.status_code == 401
    assert r.headers["WWW-Authenticate"] == "Bearer"


def test_jeton_invalide_401(client):
    r = client.get("/v1/stations", headers={"Authorization": "Bearer nimporte.quoi.ici"})
    assert (r.status_code, r.json()["detail"]) == (401, "Jeton invalide")


def test_jeton_signe_avec_une_autre_cle_401(client):
    faux = securite.creer_jeton("admin.api", "admin", "une-autre-cle-de-meme-longueur-0123456789", 30)
    assert client.get("/v1/stations", headers={"Authorization": f"Bearer {faux}"}).status_code == 401


def test_jeton_expire_401(client):
    passe = datetime.now(timezone.utc) - timedelta(hours=1)
    expire = jwt.encode({"sub": "jean.depuis", "role": "consultation", "iat": passe,
                         "exp": passe + timedelta(minutes=30)}, SECRET, algorithm="HS256")
    r = client.get("/v1/stations", headers={"Authorization": f"Bearer {expire}"})
    assert (r.status_code, r.json()["detail"]) == (401, "Jeton expiré")


def test_trop_de_requetes_429(fichiers):
    with TestClient(creer_app(parametres(fichiers, limite_par_minute=3))) as c:
        e = entete(c)
        codes = [c.get("/v1/stations", headers=e).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


# ---------- /v1/stations ----------
def test_stations(client):
    r = client.get("/v1/stations", headers=entete(client))
    assert r.status_code == 200
    assert sorted(s["code_bss"] for s in r.json()) == ["A", "B", "C", "D"]


# ---------- /v1/previsions ----------
def test_prevision(client):
    r = client.get("/v1/previsions", params={"code_bss": "B"}, headers=entete(client))
    assert r.status_code == 200
    corps = r.json()
    assert corps["code_bss"] == "B" and corps["configuration"] == "retenu"
    assert [p["horizon_jours"] for p in corps["previsions"]] == [7, 14, 30]
    for p in corps["previsions"]:
        assert p["borne_basse_m"] <= p["niveau_prevu_m"] <= p["borne_haute_m"]


def test_prevision_station_inconnue_404(client):
    r = client.get("/v1/previsions", params={"code_bss": "ZZZ"}, headers=entete(client))
    assert (r.status_code, r.json()["detail"]) == (404, "Station inconnue du modèle")


@pytest.mark.parametrize("code", ["A;DROP TABLE", "<script>", "x" * 41, ""])
def test_prevision_code_mal_forme_422(client, code):
    assert client.get("/v1/previsions", params={"code_bss": code}, headers=entete(client)).status_code == 422


# ---------- /v1/explications ----------
def test_explication_somme_exacte(client):
    e = entete(client)
    r = client.get("/v1/explications", params={"code_bss": "C", "horizon": 30, "nombre": 3}, headers=e)
    assert r.status_code == 200
    corps = r.json()
    assert len(corps["contributions"]) == 4 and corps["contributions"][-1]["variable"] == "autres"
    total = corps["niveau_actuel_m"] + corps["base_m"] + sum(c["contribution_m"] for c in corps["contributions"])
    assert total == pytest.approx(corps["niveau_prevu_m"], abs=2e-3)
    prevision = client.get("/v1/previsions", params={"code_bss": "C"}, headers=e).json()
    assert corps["niveau_prevu_m"] == pytest.approx(prevision["previsions"][2]["niveau_prevu_m"], abs=2e-3)


@pytest.mark.parametrize("params", [{"code_bss": "A", "horizon": 10}, {"code_bss": "A", "nombre": 0},
                                    {"code_bss": "A", "nombre": 21}])
def test_explication_parametres_invalides_422(client, params):
    assert client.get("/v1/explications", params=params, headers=entete(client)).status_code == 422


def test_explication_station_inconnue_404(client):
    assert client.get("/v1/explications", params={"code_bss": "ZZZ"}, headers=entete(client)).status_code == 404


# ---------- /v1/modele ----------
def test_informations_modele(client):
    r = client.get("/v1/modele", headers=entete(client))
    assert r.status_code == 200
    corps = r.json()
    assert corps["configuration"] == "retenu" and corps["horizons"] == [7, 14, 30] and corps["nb_stations"] == 4


# ---------- /v1/modele/recharger ----------
def test_recharger_interdit_au_role_consultation_403(client):
    r = client.post("/v1/modele/recharger", headers=entete(client, "jean.depuis"))
    assert (r.status_code, r.json()["detail"]) == (403, "Droit insuffisant")


def test_recharger_par_admin(client):
    r = client.post("/v1/modele/recharger", headers=entete(client, "admin.api"))
    assert r.status_code == 200 and r.json()["nb_stations"] == 4


# ---------- sécurité générale ----------
def test_entetes_de_securite(client):
    r = client.get("/v1/sante")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and r.headers["Cache-Control"] == "no-store"


def test_erreur_interne_sans_trace(client, monkeypatch):
    def panne(*_):
        raise RuntimeError("détail technique secret")
    monkeypatch.setattr(client.app.state.service, "prevoir", panne)
    r = client.get("/v1/previsions", params={"code_bss": "A"}, headers=entete(client))
    assert r.status_code == 500 and r.json() == {"detail": "Erreur interne"}
    assert "secret" not in r.text


def test_cors_limite_a_l_application(client):
    autorise = client.options("/v1/stations", headers={"Origin": "http://localhost:8501",
                                                         "Access-Control-Request-Method": "GET"})
    refuse = client.options("/v1/stations", headers={"Origin": "http://site-pirate.example",
                                                       "Access-Control-Request-Method": "GET"})
    assert autorise.headers.get("access-control-allow-origin") == "http://localhost:8501"
    assert "access-control-allow-origin" not in refuse.headers


def test_documentation_openapi(client):
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "API AquaBreizh"
    assert {"/v1/sante", "/v1/auth/jeton", "/v1/stations", "/v1/previsions", "/v1/explications",
            "/v1/modele", "/v1/modele/recharger"} <= set(schema["paths"])


def test_documentation_coupee_en_production(fichiers):
    with TestClient(creer_app(parametres(fichiers, docs_actives=False))) as c:
        assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


@pytest.mark.parametrize("secret", ["", "trop-courte"])
def test_secret_trop_faible_refuse(secret):
    with pytest.raises(ConfigurationInvalide):
        Parametres(secret_jwt=secret)


def test_service_direct_station_inconnue(fichiers):
    srv = ServicePrevision(fichiers["modele"], fichiers["features"]).charger()
    with pytest.raises(KeyError):
        srv.prevoir("ZZZ")


def test_openapi_conforme_au_standard(client):
    """La description générée respecte la spécification OpenAPI 3.1 (critère « standards d'un modèle choisi »)."""
    from openapi_spec_validator import validate
    schema = client.get("/openapi.json").json()
    validate(schema)   # lève une exception si le document n'est pas conforme
    assert schema["openapi"].startswith("3.1")
    securite_declaree = schema["components"]["securitySchemes"]["OAuth2PasswordBearer"]
    assert securite_declaree["flows"]["password"]["tokenUrl"] == "/v1/auth/jeton"


# ---------- cas limites de la configuration et de la sécurité ----------
def test_parametres_lus_dans_l_environnement(monkeypatch):
    monkeypatch.setenv("API_SECRET_JWT", SECRET)
    monkeypatch.setenv("API_DUREE_JETON_MINUTES", "15")
    monkeypatch.setenv("API_ORIGINES_CORS", "http://a.example, http://b.example")
    p = Parametres.depuis_environnement()
    assert p.duree_jeton_minutes == 15 and p.origines_cors == ["http://a.example", "http://b.example"]


def test_duree_de_jeton_negative_refusee():
    with pytest.raises(ConfigurationInvalide):
        Parametres(secret_jwt=SECRET, duree_jeton_minutes=0)


def test_fichier_de_comptes_absent_personne_ne_se_connecte(tmp_path):
    assert securite.charger_utilisateurs(tmp_path / "absent.json") == {}


def test_fichier_de_comptes_mal_forme_refuse(tmp_path):
    fichier = tmp_path / "comptes.json"
    fichier.write_text(json.dumps({"pirate": {"hash": "x", "role": "superadmin"}}))
    with pytest.raises(ValueError):
        securite.charger_utilisateurs(fichier)


def test_jeton_avec_un_role_inconnu_401(client):
    faux = securite.creer_jeton("jean.depuis", "superadmin", SECRET, 30)
    assert client.get("/v1/stations", headers={"Authorization": f"Bearer {faux}"}).status_code == 401


def test_limiteur_oublie_les_appels_anciens():
    limiteur = securite.LimiteurDebit(fenetre_secondes=0)   # fenêtre nulle : chaque appel ancien est oublié
    assert all(limiteur.autoriser("cle", 1) for _ in range(3))