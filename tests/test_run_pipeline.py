"""Tests de _run_pipeline.py : ordre des étapes, arrêt à la première erreur, contrôle des fichiers.

Aucun script réel n'est lancé : on remplace le lanceur par une fausse fonction.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from etl._run_pipeline import (
    ETAPES,
    Etape,
    ErreurPipeline,
    construire_commande,
    executer,
    selectionner_etapes,
    verifier_prerequis,
)


def fausses_etapes(dossier: Path) -> tuple[Etape, ...]:
    """Trois étapes dont les scripts existent et dont les sorties sont dans un dossier temporaire."""
    etapes = []
    for nom in ("a", "b", "c"):
        script = dossier / f"{nom}.py"
        script.write_text("")
        etapes.append(Etape(nom=nom, script=script, sorties=(dossier / f"{nom}.parquet",), description=nom))
    return tuple(etapes)


def lanceur_qui_cree(etapes, codes=None):
    """Faux lanceur : note les scripts lancés et crée leur fichier de sortie, sauf si le code est non nul."""
    lances = []
    codes = codes or {}

    def lanceur(commande, cwd=None, check=False):
        script = Path(commande[1])
        etape = next(e for e in etapes if e.script == script)
        lances.append(etape.nom)
        code = codes.get(etape.nom, 0)
        if code == 0:
            for sortie in etape.sorties:
                sortie.write_text("ok")
        return subprocess.CompletedProcess(commande, code)

    return lanceur, lances


def test_ordre_des_etapes_reelles():
    assert [e.nom for e in ETAPES] == [
        "piezometrie", "meteo", "bdlisa", "artificialisation", "transform", "variables",
    ]


def test_selection_depuis_et_jusqu_a():
    noms = [e.nom for e in selectionner_etapes(depuis="bdlisa", jusqu_a="transform")]
    assert noms == ["bdlisa", "artificialisation", "transform"]


def test_selection_sans_artificialisation():
    noms = [e.nom for e in selectionner_etapes(sans_artificialisation=True)]
    assert "artificialisation" not in noms
    assert len(noms) == len(ETAPES) - 1


def test_selection_refuse_un_ordre_inverse():
    with pytest.raises(ValueError):
        selectionner_etapes(depuis="variables", jusqu_a="meteo")


def test_mise_a_jour_seulement_pour_les_sources_qui_changent():
    piezo, meteo, bdlisa = ETAPES[0], ETAPES[1], ETAPES[2]
    assert construire_commande(piezo, mise_a_jour=True)[-1] == "--mise-a-jour"
    assert construire_commande(meteo, mise_a_jour=True)[-1] == "--mise-a-jour"
    assert "--mise-a-jour" not in construire_commande(bdlisa, mise_a_jour=True)
    assert "--mise-a-jour" not in construire_commande(piezo)
    assert construire_commande(meteo)[0] == sys.executable


def test_toutes_les_etapes_dans_l_ordre(tmp_path):
    etapes = fausses_etapes(tmp_path)
    lanceur, lances = lanceur_qui_cree(etapes)
    durees = executer(list(etapes), lanceur=lanceur)
    assert lances == ["a", "b", "c"]
    assert set(durees) == {"a", "b", "c"}


def test_arret_a_la_premiere_erreur(tmp_path):
    etapes = fausses_etapes(tmp_path)
    lanceur, lances = lanceur_qui_cree(etapes, codes={"b": 1})
    with pytest.raises(ErreurPipeline, match="« b » a échoué"):
        executer(list(etapes), lanceur=lanceur)
    assert lances == ["a", "b"]          # c n'est jamais lancée


def test_erreur_si_le_fichier_attendu_manque(tmp_path):
    etapes = fausses_etapes(tmp_path)

    def lanceur_sans_sortie(commande, cwd=None, check=False):
        return subprocess.CompletedProcess(commande, 0)   # succès annoncé, mais aucun fichier

    with pytest.raises(ErreurPipeline, match="n'a pas produit"):
        executer([etapes[0]], lanceur=lanceur_sans_sortie)


def test_prerequis_manquants_quand_on_saute_des_etapes(tmp_path):
    etapes = fausses_etapes(tmp_path)
    with pytest.raises(ErreurPipeline, match="introuvables"):
        verifier_prerequis([etapes[2]], etapes=etapes)

    for etape in etapes[:2]:
        etape.sorties[0].write_text("ok")
    verifier_prerequis([etapes[2]], etapes=etapes)