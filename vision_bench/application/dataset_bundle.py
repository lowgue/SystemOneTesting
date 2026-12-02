"""Dataset validation, portable bundle packing, and verified extraction use cases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
import zipfile

from ..domain.manifest import validate_manifest_structure
from ..infrastructure.storage import load_json, resolve_image, sha256


def validate_manifest(
    path: str | Path,
    data_root: str | Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Validate dataset IDs, domains, labels, image paths, and SHA-256 checksums."""
    document = load_json(path)
    items = validate_manifest_structure(document, contract)
    for item in items:
        image_path = resolve_image(data_root, item["rel_path"])
        if not image_path.is_file():
            raise ValueError(
                f"Missing image: {item['rel_path']}; import the dataset bundle "
                "or use benchmarks/datasets/vehicles/portable.json"
            )
        if not item.get("sha256") or sha256(image_path) != item["sha256"]:
            raise ValueError(f"Image checksum mismatch: {item['id']}")
    return document


def pack_dataset(
    manifest: str | Path,
    data_root: str | Path,
    output: str | Path,
    contract: dict[str, Any],
) -> dict[str, Any]:
    """Create a verified ZIP containing a manifest and each unique image once."""
    document = validate_manifest(manifest, data_root, contract)
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    transformed_items = []
    written_names: set[str] = set()
    with zipfile.ZipFile(output_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in document["items"]:
            transformed_item = dict(item)
            source_path = resolve_image(data_root, transformed_item["rel_path"])
            archive_name = (
                "images/"
                + transformed_item["sha256"]
                + source_path.suffix.lower()
            )
            transformed_item["rel_path"] = archive_name
            transformed_items.append(transformed_item)
            if archive_name not in written_names:
                archive.write(source_path, archive_name)
                written_names.add(archive_name)

        copied_document = {
            **document,
            "items": transformed_items,
            "source_manifest_sha256": sha256(manifest),
        }
        archive.writestr(
            "manifest.json",
            json.dumps(copied_document, ensure_ascii=False, indent=2) + "\n",
        )

    return dict(
        events=len(transformed_items),
        unique_images=len(written_names),
        sha256=sha256(output_path),
    )


def unpack_dataset(
    bundle: str | Path,
    destination: str | Path,
    contract: dict[str, Any],
) -> Path:
    """Verify a dataset bundle before extracting it into a new directory."""
    target = Path(destination).resolve()
    if target.exists():
        raise ValueError("Destination exists; use a new directory")

    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or "manifest.json" not in names:
            raise ValueError("Invalid or duplicate archive entries")

        for member in archive.infolist():
            resolve_image(target, member.filename)
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Symlinks are not allowed in dataset bundles")

        document = json.loads(archive.read("manifest.json"))
        required_names = {"manifest.json"} | {
            item["rel_path"] for item in document["items"]
        }
        if set(names) != required_names:
            raise ValueError("Archive contents differ from manifest")

        # Verify every image before writing anything.
        for item in document["items"]:
            image_hash = hashlib.sha256(archive.read(item["rel_path"])).hexdigest()
            if image_hash != item["sha256"]:
                raise ValueError("Dataset archive checksum mismatch")

        target.mkdir(parents=True)
        for name in names:
            path = resolve_image(target, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))

    validate_manifest(target / "manifest.json", target, contract)
    return target / "manifest.json"
