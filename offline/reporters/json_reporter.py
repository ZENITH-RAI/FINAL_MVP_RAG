"""
JSON reporter for offline ingestion run records.
"""

import json
from pathlib import Path
from ..schemas import IngestionRunRecord


def export_ingestion_json(record: IngestionRunRecord, output_path: Path) -> Path:
    """
    Serializes IngestionRunRecord to formatted JSON.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(record.model_dump(), f, indent=2, ensure_ascii=False)
    return output_path
