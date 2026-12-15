"""Le lien entre l'API et le modèle : chargement, prévision, explication, informations.

Au démarrage, le service charge :
- le modèle enregistré par la chaîne d'entraînement (models/retenu/, aussi archivé dans MLflow) ;
- la dernière ligne de variables connue de chaque station (features.parquet).
Les routes de l'API n'appellent que les méthodes de cette classe : elles ne touchent jamais au modèle directement.
"""

import threading

import pandas as pd

from models import donnees
from models.modele import ModeleNappe


class StationInconnue(KeyError):
    """La station demandée n'est pas connue du modèle."""


class ServicePrevision:
    def __init__(self, dossier_modele, fichier_features):
        self.dossier_modele = dossier_modele
        self.fichier_features = fichier_features
        self.modele = None
        self.dernieres = None          # une ligne par station : la dernière date avec un niveau mesuré
        self.verrou = threading.Lock()

    # ---------- chargement ----------
    def charger(self):
        """Charge (ou recharge) le modèle et les dernières données. Remplace l'ancien seulement si tout a réussi."""
        modele = ModeleNappe.charger(self.dossier_modele)
        df = donnees.charger(self.fichier_features)
        df = df[df["niveau"].notna() & df["code_bss"].astype(str).isin(modele.stations)]
        dernieres = df.groupby("code_bss", observed=True).tail(1).copy()
        dernieres["code_bss"] = dernieres["code_bss"].astype(str)
        dernieres = dernieres.set_index("code_bss", drop=False)
        with self.verrou:
            self.modele, self.dernieres = modele, dernieres
        return self

    @property
    def pret(self):
        return self.modele is not None

    def _ligne(self, code_bss):
        if code_bss not in self.dernieres.index:
            raise StationInconnue(code_bss)
        return self.dernieres.loc[[code_bss]]

    # ---------- fonctions exposées ----------
    def stations(self):
        return [{"code_bss": code, "derniere_date": ligne["date"].date(), "niveau_m": round(float(ligne["niveau"]), 3)}
                for code, ligne in self.dernieres.iterrows()]

    def prevoir(self, code_bss):
        ligne = self._ligne(code_bss)
        date = pd.Timestamp(ligne["date"].iloc[0])
        horizons = []
        for H in self.modele.horizons:
            p = self.modele.prevoir(ligne, H).iloc[0]
            horizons.append({"horizon_jours": H, "date_cible": (date + pd.Timedelta(H, unit="D")).date(),
                             "niveau_prevu_m": round(float(p["pred"]), 3),
                             "borne_basse_m": round(float(p["bas"]), 3), "borne_haute_m": round(float(p["haut"]), 3)})
        return {"code_bss": code_bss, "date_origine": date.date(),
                "niveau_actuel_m": round(float(ligne["niveau"].iloc[0]), 3),
                "configuration": self.modele.nom_configuration, "previsions": horizons}

    def expliquer(self, code_bss, horizon, nombre):
        """Les `nombre` variables qui pèsent le plus sur la prévision médiane, plus « autres » pour le reste.
        niveau actuel + base + somme des contributions (y compris « autres ») = niveau prévu."""
        ligne = self._ligne(code_bss)
        shap = self.modele.expliquer(ligne, horizon).iloc[0]
        base = float(shap.pop("base"))
        tri = shap.reindex(shap.abs().sort_values(ascending=False).index)
        principales, reste = tri.iloc[:nombre], tri.iloc[nombre:]
        contributions = [{"variable": v, "contribution_m": round(float(c), 4)} for v, c in principales.items()]
        if len(reste):
            contributions.append({"variable": "autres", "contribution_m": round(float(reste.sum()), 4)})
        niveau = float(ligne["niveau"].iloc[0])
        return {"code_bss": code_bss, "horizon_jours": horizon, "niveau_actuel_m": round(niveau, 3),
                "base_m": round(base, 4), "contributions": contributions,
                "niveau_prevu_m": round(niveau + base + float(shap.sum()), 3)}

    def informations(self):
        meta = self.modele.metadonnees
        return {"configuration": meta.get("configuration"), "entraine_le": meta.get("entraine_le"),
                "derniere_date_apprise": meta.get("derniere_date_apprise"), "horizons": meta.get("horizons"),
                "quantiles": meta.get("quantiles"), "arbres_par_horizon": meta.get("arbres_par_horizon"),
                "nb_stations": len(self.modele.stations), "scores_test": meta.get("test", {})}