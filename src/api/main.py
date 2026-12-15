"""API REST AquaBreizh : prévision des niveaux de nappes du Pays de Brest à J+7, J+14 et J+30.

Lancement en développement (depuis la racine du projet, variables de .env chargées) :
    uvicorn api.main:creer_app --factory --app-dir src --host 127.0.0.1 --port 8000
Documentation interactive (OpenAPI) : http://127.0.0.1:8000/docs

Points de terminaison (préfixe /v1) :
    GET  /sante                      public          l'API répond-elle, le modèle est-il chargé ?
    POST /auth/jeton                 public          nom + mot de passe -> jeton JWT
    GET  /stations                   connecté        stations connues du modèle
    GET  /previsions?code_bss=…      connecté        prévisions J+7, J+14, J+30 avec fourchette à 90 %
    GET  /explications?code_bss=…    connecté        variables qui pèsent le plus (SHAP)
    GET  /modele                     connecté        version et scores du modèle
    POST /modele/recharger           admin           recharge le modèle après un nouvel entraînement
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordRequestForm

from api import schemas, securite
from api.parametres import VERSION_API, Parametres
from api.service import ServicePrevision, StationInconnue

journal = logging.getLogger("aquabreizh.api")

FORMAT_CODE_BSS = r"^[A-Za-z0-9/_.\-]{1,40}$"   # lettres, chiffres, / _ . - : rien d'autre n'est accepté
REPONSES_PROTEGEES = {401: {"model": schemas.Erreur, "description": "Jeton absent, invalide ou expiré"},
                      429: {"model": schemas.Erreur, "description": "Trop de requêtes"}}
CodeBss = Annotated[str, Query(pattern=FORMAT_CODE_BSS, description="Code BSS de la station",
                               examples=["02762X0012/S1"])]

routeur = APIRouter(prefix="/v1")


def service(request: Request) -> ServicePrevision:
    srv = request.app.state.service
    if not srv.pret:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="Modèle non chargé")
    return srv


# Dépendances communes : chaque route les déclare dans sa signature, FastAPI les exécute avant la route.
Connecte = Annotated[dict, Depends(securite.utilisateur_courant)]   # jeton valide exigé (sinon 401)
Admin = Annotated[dict, Depends(securite.exiger_admin)]              # rôle admin exigé (sinon 403)
Service = Annotated[ServicePrevision, Depends(service)]              # modèle chargé exigé (sinon 503)


def station_ou_404(fonction, *args):
    try:
        return fonction(*args)
    except StationInconnue:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Station inconnue du modèle") from None


# ---------- public ----------
@routeur.get("/sante", response_model=schemas.Sante, tags=["Supervision"],
             summary="État de l'API (public, pour le monitorage)")
def sante(request: Request):
    return {"statut": "ok", "modele_charge": request.app.state.service.pret, "version_api": VERSION_API}


@routeur.post("/auth/jeton", response_model=schemas.Jeton, tags=["Authentification"],
              summary="Obtenir un jeton d'accès (OAuth2, mot de passe)",
              responses={401: {"model": schemas.Erreur, "description": "Identifiants incorrects"},
                         429: {"model": schemas.Erreur, "description": "Trop de tentatives"}})
def obtenir_jeton(request: Request, formulaire: Annotated[OAuth2PasswordRequestForm, Depends()]):
    parametres = request.app.state.parametres
    adresse = request.client.host if request.client else "inconnue"
    securite.limiter(request, f"connexion:{adresse}", parametres.limite_connexion_par_minute)
    compte = securite.authentifier(request.app.state.utilisateurs, formulaire.username, formulaire.password)
    if not compte:
        journal.warning("Connexion refusée pour « %s » depuis %s", formulaire.username, adresse)
        raise securite.erreur_401("Identifiants incorrects")
    jeton = securite.creer_jeton(formulaire.username, compte["role"], parametres.secret_jwt,
                                 parametres.duree_jeton_minutes)
    return {"access_token": jeton, "token_type": "bearer", "expire_dans_secondes": parametres.duree_jeton_minutes * 60}


# ---------- connecté ----------
@routeur.get("/stations", response_model=list[schemas.Station], tags=["Prévision"],
             summary="Stations connues du modèle", responses=REPONSES_PROTEGEES)
def lister_stations(_: Connecte, srv: Service):
    return srv.stations()


@routeur.get("/previsions", response_model=schemas.Prevision, tags=["Prévision"],
             summary="Prévisions J+7, J+14 et J+30 d'une station, avec la fourchette à 90 %",
             responses={**REPONSES_PROTEGEES, 404: {"model": schemas.Erreur, "description": "Station inconnue"}})
def prevoir(code_bss: CodeBss, _: Connecte, srv: Service):
    return station_ou_404(srv.prevoir, code_bss)


@routeur.get("/explications", response_model=schemas.Explication, tags=["Prévision"],
             summary="Variables qui pèsent le plus sur la prévision (SHAP)",
             responses={**REPONSES_PROTEGEES, 404: {"model": schemas.Erreur, "description": "Station inconnue"}})
def expliquer(code_bss: CodeBss, _: Connecte, srv: Service,
              horizon: Annotated[int, Query(description="Horizon en jours : 7, 14 ou 30")] = 30,
              nombre: Annotated[int, Query(ge=1, le=20, description="Nombre de variables détaillées")] = 5):
    if horizon not in srv.modele.horizons:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            detail=f"Horizon non disponible ; valeurs possibles : {list(srv.modele.horizons)}")
    return station_ou_404(srv.expliquer, code_bss, horizon, nombre)


@routeur.get("/modele", response_model=schemas.InfosModele, tags=["Modèle"],
             summary="Version, date d'entraînement et scores de test du modèle", responses=REPONSES_PROTEGEES)
def informations_modele(_: Connecte, srv: Service):
    return srv.informations()


# ---------- administration ----------
@routeur.post("/modele/recharger", response_model=schemas.InfosModele, tags=["Modèle"],
              summary="Recharger le modèle et les données (administrateurs)",
              responses={**REPONSES_PROTEGEES, 403: {"model": schemas.Erreur, "description": "Droit insuffisant"}})
def recharger_modele(request: Request, admin: Admin):
    srv = request.app.state.service
    srv.charger()
    journal.info("Modèle rechargé par %s", admin["nom"])
    return srv.informations()


# ---------- application ----------
def creer_app(parametres: Parametres | None = None, service_prevision: ServicePrevision | None = None):
    """Fabrique l'application. Les tests passent leurs propres réglages et leur propre service."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    parametres = parametres or Parametres.depuis_environnement()

    @asynccontextmanager
    async def cycle_de_vie(app):
        if not app.state.service.pret:
            try:
                app.state.service.charger()
                journal.info("Modèle chargé depuis %s", parametres.dossier_modele)
            except Exception:   # l'API démarre quand même : /sante indique modele_charge = false
                journal.exception("Chargement du modèle impossible")
        yield

    app = FastAPI(
        title="API AquaBreizh",
        version=VERSION_API,
        description=("Prévision des niveaux de nappes du Pays de Brest à J+7, J+14 et J+30, "
                     "avec une fourchette à 90 %. Authentification : jeton JWT (Bearer) obtenu sur /v1/auth/jeton."),
        lifespan=cycle_de_vie,
        docs_url="/docs" if parametres.docs_actives else None,
        redoc_url=None,
        openapi_url="/openapi.json" if parametres.docs_actives else None,
    )
    app.state.parametres = parametres
    app.state.utilisateurs = securite.charger_utilisateurs(parametres.fichier_utilisateurs)
    app.state.limiteur = securite.LimiteurDebit()
    app.state.service = service_prevision or ServicePrevision(parametres.dossier_modele, parametres.fichier_features)

    app.add_middleware(CORSMiddleware, allow_origins=parametres.origines_cors, allow_methods=["GET", "POST"],
                       allow_headers=["Authorization", "Content-Type"], allow_credentials=False)

    @app.middleware("http")
    async def journal_et_entetes(request: Request, call_next):
        debut = time.perf_counter()
        try:
            reponse = await call_next(request)
        except Exception:   # aucune trace technique n'est renvoyée au client
            journal.exception("Erreur interne sur %s %s", request.method, request.url.path)
            reponse = JSONResponse({"detail": "Erreur interne"}, status_code=500)
        reponse.headers["X-Content-Type-Options"] = "nosniff"
        reponse.headers["Cache-Control"] = "no-store"
        journal.info("%s %s %s %.0f ms compte=%s", request.method, request.url.path, reponse.status_code,
                     (time.perf_counter() - debut) * 1000, getattr(request.state, "utilisateur", "-"))
        return reponse

    app.include_router(routeur)
    return app