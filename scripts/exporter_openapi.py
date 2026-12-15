"""Écrit la description OpenAPI de l'API dans docs/openapi.json (versionnée avec le code).

    python3 scripts/exporter_openapi.py

Le fichier est la référence de l'API pour l'équipe et pour l'application qui l'intègre (C10).
Il est produit à partir du code : il ne peut pas être en désaccord avec lui.
"""

import json
import os
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE / "src"))
os.environ.setdefault("API_SECRET_JWT", "x" * 64)   # clé factice : on ne démarre pas l'API, on lit sa description

from openapi_spec_validator import validate  # noqa: E402

from api.main import creer_app  # noqa: E402

schema = creer_app().openapi()
validate(schema)
sortie = RACINE / "docs" / "openapi.json"
sortie.parent.mkdir(exist_ok=True)
sortie.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"OpenAPI {schema['openapi']} valide, {len(schema['paths'])} chemins : {sortie}")