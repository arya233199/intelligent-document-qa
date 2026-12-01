
import json

from pathlib import Path

from datetime import datetime, timezone

from document_hash import calculate_file_hash


SCHEMA_VERSION = 1


# -----------------------------------
# Create manifest
# -----------------------------------

def create_manifest(
    pdf_path,
    chunk_size,
    overlap,
    model_name,
    embedding_dimension,
    index_type,
    normalised=True
):

    pdf_path = Path(pdf_path)

    manifest = {

        "schema_version": SCHEMA_VERSION,

        "document_name": pdf_path.name,

        "document_hash": calculate_file_hash(
            pdf_path
        ),

        "chunk_size": chunk_size,

        "overlap": overlap,

        "model_name": model_name,

        "embedding_dimension": embedding_dimension,

        "index_type": index_type,

        "normalised": normalised,

        "created_at": datetime.now(
            timezone.utc
        ).isoformat()

    }

    return manifest


# -----------------------------------
# Save manifest
# -----------------------------------

def save_manifest(manifest, manifest_path):

    manifest_path = Path(manifest_path)

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write to a temporary file first
    temp_path = manifest_path.with_suffix(
        ".tmp"
    )

    with open(
        temp_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    # Replace the previous manifest
    temp_path.replace(manifest_path)


# -----------------------------------
# Load manifest
# -----------------------------------

def load_manifest(manifest_path):

    manifest_path = Path(manifest_path)

    if not manifest_path.is_file():

        return None

    try:

        with open(
            manifest_path,
            "r",
            encoding="utf-8"
        ) as file:

            manifest = json.load(file)

        if not isinstance(manifest, dict):

            return None

        return manifest

    except (
        OSError,
        json.JSONDecodeError,
        UnicodeError
    ):

        return None


# -----------------------------------
# Validate cache
# -----------------------------------

def validate_cache(
    saved_manifest,
    current_manifest
):

    if saved_manifest is None:

        return False, [
            "Saved manifest missing or invalid."
        ]

    required_fields = [

        "schema_version",

        "document_name",

        "document_hash",

        "chunk_size",

        "overlap",

        "model_name",

        "embedding_dimension",

        "index_type",

        "normalised"

    ]

    reasons = []

    for field in required_fields:

        if field not in saved_manifest:

            reasons.append(
                f"Missing saved field: {field}"
            )

            continue

        if field not in current_manifest:

            reasons.append(
                f"Missing current field: {field}"
            )

            continue

        saved_value = saved_manifest[field]

        current_value = current_manifest[field]

        if saved_value != current_value:

            reasons.append(

                f"{field} changed: "

                f"{saved_value} -> {current_value}"

            )

    is_valid = len(reasons) == 0

    return is_valid, reasons
