from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from studypilot.planning.schemas import ConceptEdgeView, ConceptView
from studypilot.resources import load_package_text


class ConceptCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    subject: str
    concepts: list[ConceptView]
    edges: list[ConceptEdgeView]


def load_concept_catalog(name: str = "machine_learning_v1.json") -> ConceptCatalog:
    return ConceptCatalog.model_validate_json(
        load_package_text("studypilot.planning.catalogs", name, suffix=".json")
    )
