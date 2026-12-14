"""Chaîne du modèle : valider les données, entraîner, contrôler, enregistrer.

Utilisation :
    python src/models/pipeline.py                       # modèle retenu et secours, données complètes
    python src/models/pipeline.py --echantillon 4 --arbres 50   # version rapide (chaîne CI)

Étapes :
1. validation des données (contrat de features.parquet) ;
2. pour chaque configuration, découpage dans le temps :
   apprentissage | validation (12 mois) | test (12 derniers mois) ;
   la validation choisit le nombre d'arbres (arrêt précoce), le test décide avec la règle de réussite ;
3. si la règle tient à tous les horizons : réentraînement final sur toutes les données,
   avec le nombre d'arbres choisi, et enregistrement dans models/<configuration>/ ;
4. rapports dans reports/modele/ (JSON, CSV, Markdown joint à la pull request)
   et suivi MLflow si MLFLOW_TRACKING_URI est défini.

Code de sortie : 0 si le modèle retenu est validé, 1 sinon (la chaîne s'arrête), 2 si les données sont invalides.
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lancement direct : src/ dans le chemin

from models import config, donnees, evaluer  # noqa: E402
from models.modele import ModeleNappe  # noqa: E402

journal = logging.getLogger("aquabreizh.modele")


def controler_configuration(df, nom, parametres=None, exiger_couverture=True):
    """Apprentissage, validation, test, comme pour tout modèle professionnel.

    1. apprend sur la période d'apprentissage ;
    2. la validation choisit le nombre d'arbres (arrêt précoce), puis on mesure le modèle dessus ;
    3. le test, jamais vu, décide : la règle de réussite y est appliquée.
    Renvoie (évaluations test, évaluations validation, règles, arbres retenus par horizon).
    """
    fin = pd.Timestamp(df["date"].max())
    debut_validation, _ = donnees.bornes_periodes(fin)
    seuils = donnees.seuils_regime(df[df["date"] <= debut_validation])   # seuils appris sur l'apprentissage seul
    apprentissage, validation, test = {}, {}, {}
    for H in config.HORIZONS_JOURS:
        a, v, t = donnees.decouper_temporel(donnees.lignes_horizon(df, H), fin)
        if a.empty or v.empty or t.empty:
            raise donnees.DonneesInvalides(
                f"Pas assez de données pour J+{H} (apprentissage {len(a)}, validation {len(v)}, test {len(t)})")
        apprentissage[H] = a
        validation[H] = donnees.ajouter_regime(v, seuils, H)
        test[H] = donnees.ajouter_regime(t, seuils, H)
    modele = ModeleNappe(nom, parametres=parametres).entrainer(apprentissage, validation_par_horizon=validation)
    evaluations_test, evaluations_validation, regles = [], [], {}
    for H in config.HORIZONS_JOURS:
        evaluations_validation.append(evaluer.evaluer_horizon(validation[H], modele.prevoir(validation[H], H), H))
        ev = evaluer.evaluer_horizon(test[H], modele.prevoir(test[H], H), H)
        evaluations_test.append(ev)
        regles[H] = evaluer.regle_tenue(ev, exiger_couverture)
    return evaluations_test, evaluations_validation, regles, dict(modele.arbres)


def entrainer_production(df, nom, parametres=None, arbres_par_horizon=None):
    """Réentraînement final sur TOUTES les données, avec le nombre d'arbres choisi par la validation."""
    lignes = {H: donnees.lignes_horizon(df, H) for H in config.HORIZONS_JOURS}
    return ModeleNappe(nom, parametres=parametres).entrainer(lignes, arbres_par_horizon=arbres_par_horizon)


def rapport_markdown(resultats):
    """Rapport lisible joint à la pull request de livraison du modèle."""
    sortie = ["# Rapport d'évaluation du modèle AquaBreizh", "",
              f"Découpage : apprentissage | validation ({config.DUREE_VALIDATION_JOURS} jours) | "
              f"test ({config.DUREE_TEST_JOURS} derniers jours, jamais vus).",
              f"Règle, appliquée au test : gain ≥ {config.SEUIL_GAIN:.0%} sur la persistance dans au moins "
              f"{config.NB_REGIMES_A_GAGNER} régimes, couverture {config.COUVERTURE_CIBLE:.0%} "
              f"± {config.TOLERANCE_COUVERTURE:.0%}.", ""]
    if resultats and not next(iter(resultats.values()))["regles"]["7"].get("couverture_exigee", True):
        sortie += ["> Règle « gain » (échantillon CI) : la couverture est affichée mais pas exigée.", ""]
    for nom, r in resultats.items():
        validation = {ev["horizon"]: ev["global"] for ev in r.get("evaluations_validation", [])}
        sortie += [f"## Modèle {nom} : {'validé' if r['valide'] else 'NON validé'}", "",
                   "| Horizon | Arbres | Gain validation | Gain test | MAE test (m) | MAE persistance test (m) "
                   "| Couverture test | Régimes gagnés | Règle |",
                   "|---|---|---|---|---|---|---|---|---|"]
        for ev in r["evaluations"]:
            H, g, regle = ev["horizon"], ev["global"], r["regles"][str(ev["horizon"])]
            gain_val = f"{validation[H]['gain_persistance']:.1%}" if H in validation else "—"
            arbres = r.get("arbres", {}).get(str(H), r.get("arbres", {}).get(H, "—"))
            sortie.append(f"| J+{H} | {arbres} | {gain_val} | {g['gain_persistance']:.1%} | {g['mae_m']:.3f} "
                          f"| {g['mae_persistance_m']:.3f} | {g['couverture']:.3f} "
                          f"| {regle['regimes_gagnes']}/{regle['regimes_presents']} "
                          f"| {'tenue' if regle['tenue'] else 'non tenue'} |")
        sortie.append("")
    return "\n".join(sortie)


def version_du_code():
    """Commit Git du code qui entraîne (GITHUB_SHA dans la chaîne, git en local)."""
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,  # noqa: S607
                              cwd=config.RACINE_PROJET).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu"


def empreinte_fichier(chemin):
    """Empreinte SHA-256 du fichier de données : prouve sur quelles données le modèle a appris."""
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def importance_shap(modele, df, nb_max=2000):
    """Importance globale des variables : moyenne de |SHAP| (en mètres) sur les prévisions récentes.

    Calculée sur les 12 derniers mois (au plus nb_max lignes par horizon, pour rester léger).
    Lecture : « en moyenne, cette variable déplace la prévision de X m ».
    """
    debut = pd.Timestamp(df["date"].max()) - pd.Timedelta(config.DUREE_CONTROLE_JOURS, unit="D")
    importance = {}
    for H in modele.horizons:
        lignes = donnees.lignes_horizon(df[df["date"] > debut], H)
        if lignes.empty:
            continue
        lignes = lignes.sample(min(nb_max, len(lignes)), random_state=config.GRAINE)
        shap = modele.expliquer(lignes, H).drop(columns="base")
        moyenne = shap.abs().mean().sort_values(ascending=False)
        importance[f"J+{H}"] = {variable: round(float(v), 5) for variable, v in moyenne.items()}
    return importance


def graphique_importance(importance, chemin, nb_variables=12):
    """Graphique en barres des variables les plus influentes (PNG), si matplotlib est installé."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    figure, axes = plt.subplots(1, len(importance), figsize=(5 * len(importance), 5), sharey=False)
    axes = axes if len(importance) > 1 else [axes]
    for ax, (horizon, valeurs) in zip(axes, importance.items(), strict=True):
        principales = list(valeurs.items())[:nb_variables][::-1]
        ax.barh([v for v, _ in principales], [x for _, x in principales], color="#0a4d8c")
        ax.set_title(f"{horizon} : influence moyenne (m)")
        ax.set_xlabel("moyenne de |SHAP| (m)")
    figure.tight_layout()
    figure.savefig(chemin, dpi=100)
    plt.close(figure)
    return chemin


def suivre_mlflow(nom, evaluations, regles, valide, dossier_modele, parametres, infos=None,
                  importance=None, rapport=None, evaluations_validation=None, arbres=None):
    """Trace l'essai dans le serveur MLflow (connecteur du service, C8).

    Actif seulement si MLFLOW_TRACKING_URI est défini. L'authentification passe par
    MLFLOW_TRACKING_USERNAME et MLFLOW_TRACKING_PASSWORD (compte data scientist en local,
    compte de service ci.aquabreizh dans la chaîne). L'essai va dans config.EXPERIENCE_MLFLOW.

    Un modèle validé est aussi enregistré dans le registre de modèles MLflow
    (« aquabreizh-retenu » ou « aquabreizh-secours ») avec l'alias « candidat ».
    Le passage en « production » reste une décision humaine.
    """
    if not os.getenv("MLFLOW_TRACKING_URI"):
        return None
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_experiment(config.EXPERIENCE_MLFLOW)
    with mlflow.start_run(run_name=f"{nom}") as run:
        mlflow.log_params({"configuration": nom, "quantiles": ",".join(map(str, config.QUANTILES)),
                           "duree_validation_jours": config.DUREE_VALIDATION_JOURS,
                           "duree_test_jours": config.DUREE_TEST_JOURS,
                           "arret_precoce_tours": config.ARRET_PRECOCE_TOURS,
                           **{f"arbres_j{H}": n for H, n in (arbres or {}).items()},
                           **{k: v for k, v in parametres.items() if k != "quantile_alpha"}})
        for prefixe, liste in (("test", evaluations), ("val", evaluations_validation or [])):
            for ev in liste:
                H = ev["horizon"]
                for cle in ("mae_m", "mae_persistance_m", "gain_persistance", "couverture", "largeur_m"):
                    mlflow.log_metric(f"{prefixe}_{cle}_j{H}", ev["global"][cle])
                for regime, m in ev["regimes"].items():
                    mlflow.log_metric(f"{prefixe}_gain_{regime.replace(' ', '_').replace('è', 'e')}_j{H}",
                                      m["gain_persistance"])
        for H, regle in regles.items():
            mlflow.log_metric(f"regle_tenue_j{H}", int(regle["tenue"]))
        mlflow.set_tags({"valide": str(valide), "source": "src/models/pipeline.py", **(infos or {})})
        mlflow.log_dict({"test": evaluations, "validation": evaluations_validation or [],
                         "regles": {str(h): r for h, r in regles.items()}}, "evaluation.json")
        if rapport:
            mlflow.log_text(rapport, "rapport.md")
        if dossier_modele:
            mlflow.log_artifacts(str(dossier_modele), artifact_path="modele")
        if importance:
            mlflow.log_dict(importance, "explicabilite/importance_shap.json")
            for horizon, valeurs in importance.items():   # la variable la plus influente, en étiquette
                mlflow.set_tag(f"variable_principale_{horizon.replace('+', '')}", next(iter(valeurs)))
            if dossier_modele:
                config.DOSSIER_RAPPORTS.mkdir(parents=True, exist_ok=True)
                image = graphique_importance(importance, config.DOSSIER_RAPPORTS / f"importance_shap_{nom}.png")
                if image:
                    mlflow.log_artifact(str(image), artifact_path="explicabilite")
        run_id = run.info.run_id
    if dossier_modele and valide:
        client = MlflowClient()
        nom_registre = f"aquabreizh-{nom}"
        try:
            client.get_registered_model(nom_registre)
        except mlflow.exceptions.MlflowException:
            client.create_registered_model(nom_registre, description=f"Modèle AquaBreizh « {nom} » (XGBoost quantile)")
        version = client.create_model_version(nom_registre, f"runs:/{run_id}/modele", run_id=run_id,
                                              tags={"regle": (infos or {}).get("regle", "")})
        client.set_registered_model_alias(nom_registre, "candidat", version.version)
        journal.info("Modèle enregistré : %s version %s (alias « candidat »)", nom_registre, version.version)
    return run_id


def parametres_rapides(arbres):
    """Moins d'arbres pour un essai rapide : le taux d'apprentissage est relevé d'autant
    (0,05 × 400 / arbres, au plus 0,3) pour garder un modèle comparable."""
    taux = min(0.3, config.PARAMETRES_XGB["learning_rate"] * config.PARAMETRES_XGB["n_estimators"] / arbres)
    return {"n_estimators": arbres, "learning_rate": taux}


def executer(chemin=None, configurations=("retenu", "secours"), echantillon=None, arbres=None,
             dossier_modeles=None, dossier_rapports=None, regle="complete"):
    dossier_modeles = Path(dossier_modeles or config.DOSSIER_MODELES)
    dossier_rapports = Path(dossier_rapports or config.DOSSIER_RAPPORTS)
    dossier_rapports.mkdir(parents=True, exist_ok=True)

    df = donnees.charger(chemin)
    if echantillon:
        stations = sorted(df["code_bss"].astype(str).unique())[:echantillon]
        df = df[df["code_bss"].astype(str).isin(stations)].copy()
        df["code_bss"] = df["code_bss"].astype(str).astype("category")
    journal.info("Étape 1 : validation des données")
    donnees.valider_donnees(df)

    parametres = parametres_rapides(arbres) if arbres else None
    resultats = {}
    for nom in configurations:
        journal.info("Étape 2 : apprentissage, validation (arrêt précoce) et test du modèle %s", nom)
        evaluations, evaluations_validation, regles, arbres = controler_configuration(
            df, nom, parametres, exiger_couverture=(regle == "complete"))
        journal.info("Arbres retenus par la validation : %s", {f"J+{H}": n for H, n in arbres.items()})
        valide = all(r["tenue"] for r in regles.values())
        dossier, importance = None, None
        if valide:
            journal.info("Étape 3 : réentraînement final sur toutes les données et enregistrement de %s", nom)
            modele = entrainer_production(df, nom, parametres, arbres_par_horizon=arbres)
            modele.metadonnees["validation"] = {str(ev["horizon"]): ev["global"] for ev in evaluations_validation}
            modele.metadonnees["test"] = {str(ev["horizon"]): ev["global"] for ev in evaluations}
            importance = importance_shap(modele, df)
            modele.metadonnees["importance_shap"] = importance
            dossier = modele.enregistrer(dossier_modeles / nom)
        resultat = {"valide": valide, "evaluations": evaluations, "evaluations_validation": evaluations_validation,
                    "regles": {str(H): r for H, r in regles.items()}, "arbres": {str(H): n for H, n in arbres.items()}}
        rapport = rapport_markdown({nom: resultat})
        try:
            run_id = suivre_mlflow(nom, evaluations, regles, valide, dossier,
                                   {**config.PARAMETRES_XGB, **(parametres or {})},
                                   infos={"regle": regle, "derniere_date_donnees": str(df["date"].max().date()),
                                          "nb_stations": str(df["code_bss"].nunique()),
                                          "commit_git": version_du_code(),
                                          "empreinte_donnees": empreinte_fichier(chemin or config.FICHIER_FEATURES)},
                                   importance=importance, rapport=rapport,
                                   evaluations_validation=evaluations_validation, arbres=arbres)
        except Exception as erreur:   # MLflow indisponible : on le signale, la chaîne continue
            journal.warning("Suivi MLflow impossible : %s", erreur)
            run_id = None
        resultats[nom] = {**resultat, "mlflow_run": run_id}
        journal.info("Modèle %s : %s", nom, "validé" if valide else "NON validé")

    (dossier_rapports / "evaluation.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2, default=float),
                                                      encoding="utf-8")
    pd.concat([evaluer.tableau(r[cle]).assign(modele=nom, periode=periode)
               for nom, r in resultats.items()
               for cle, periode in (("evaluations_validation", "validation"), ("evaluations", "test"))]) \
        .to_csv(dossier_rapports / "evaluation.csv", index=False)
    (dossier_rapports / "rapport.md").write_text(rapport_markdown(resultats), encoding="utf-8")
    return resultats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--donnees", help="chemin de features.parquet")
    parser.add_argument("--configurations", nargs="+", default=["retenu", "secours"], choices=list(config.CONFIGURATIONS))
    parser.add_argument("--echantillon", type=int, help="nombre de stations (chaîne CI rapide)")
    parser.add_argument("--arbres", type=int, help="nombre d'arbres (essai local rapide)")
    parser.add_argument("--regle", choices=["complete", "gain"], default="complete",
                        help="complete : gain ET couverture (données complètes) ; gain : gain seul (échantillon CI)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    try:
        resultats = executer(args.donnees, args.configurations, args.echantillon, args.arbres, regle=args.regle)
    except donnees.DonneesInvalides as erreur:
        journal.error("Données invalides : %s", erreur)
        return 2
    principal = "retenu" if "retenu" in resultats else next(iter(resultats))
    return 0 if resultats[principal]["valide"] else 1


if __name__ == "__main__":
    sys.exit(main())