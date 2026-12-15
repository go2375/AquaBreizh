"""Formats des réponses de l'API (Pydantic). Ils servent à valider les sorties et à écrire la documentation OpenAPI."""

from datetime import date

from pydantic import BaseModel, Field


class Sante(BaseModel):
    statut: str = Field(examples=["ok"])
    modele_charge: bool
    version_api: str = Field(examples=["1.0.0"])


class Jeton(BaseModel):
    access_token: str
    token_type: str = Field(examples=["bearer"])
    expire_dans_secondes: int = Field(examples=[1800])


class Station(BaseModel):
    code_bss: str
    derniere_date: date
    niveau_m: float = Field(description="Dernier niveau mesuré, en mètres")


class PrevisionHorizon(BaseModel):
    horizon_jours: int = Field(examples=[30])
    date_cible: date
    niveau_prevu_m: float = Field(description="Prévision médiane, en mètres")
    borne_basse_m: float = Field(description="Bas de la fourchette à 90 % (quantile 0,05)")
    borne_haute_m: float = Field(description="Haut de la fourchette à 90 % (quantile 0,95)")


class Prevision(BaseModel):
    code_bss: str
    date_origine: date = Field(description="Date des dernières données utilisées")
    niveau_actuel_m: float
    configuration: str = Field(examples=["retenu"])
    previsions: list[PrevisionHorizon]


class Contribution(BaseModel):
    variable: str = Field(examples=["tendance_7j"])
    contribution_m: float = Field(description="Effet sur la prévision, en mètres (positif : fait monter)")


class Explication(BaseModel):
    code_bss: str
    horizon_jours: int
    niveau_actuel_m: float
    base_m: float = Field(description="Variation moyenne apprise par le modèle")
    contributions: list[Contribution]
    niveau_prevu_m: float = Field(description="niveau actuel + base + somme des contributions")


class InfosModele(BaseModel):
    configuration: str | None
    entraine_le: str | None
    derniere_date_apprise: str | None
    horizons: list[int] | None
    quantiles: list[float] | None
    arbres_par_horizon: dict[str, int] | None
    nb_stations: int
    scores_test: dict


class Erreur(BaseModel):
    detail: str | list = Field(examples=["Authentification requise"])