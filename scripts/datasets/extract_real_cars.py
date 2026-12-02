"""Extract a diverse set of real car photos from the Stanford Cars parquet."""

from __future__ import annotations

import io
from pathlib import Path
import sys
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from vision_bench.infrastructure.env import load_dotenv  # noqa: E402
from vision_bench.infrastructure.storage import (  # noqa: E402
    ROOT as REPO_ROOT,
    write_json,
)

TARGET_MAKES = [
    "toyota",
    "ford",
    "honda",
    "chevrolet",
    "volkswagen",
    "bmw",
    "audi",
    "dodge",
    "jeep",
    "hyundai",
]
BODY_KEYWORDS = (
    ("sedan", "sedan"),
    ("suv", "suv"),
    ("hatchback", "hatch"),
    ("hatch", "hatch"),
    ("cab", "truck"),
    ("truck", "truck"),
    ("pickup", "truck"),
    ("van", "van"),
    ("coupe", "coupe"),
    ("convertible", "convertible"),
)


def infer_body_type(full_name: str) -> str:
    """Infer a canonical vehicle body style from a Stanford Cars class title."""
    lowered = full_name.lower()
    for keyword, body in BODY_KEYWORDS:
        if keyword in lowered:
            return body
    return "other"


def extract_cars(root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Download the Stanford Cars parquet and export two photos per target make."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    target_dir = root / "benchmarks/datasets/vehicles/images/cars"
    target_dir.mkdir(parents=True, exist_ok=True)
    fpath = hf_hub_download(
        repo_id="Multimodal-Fatima/StanfordCars_train",
        filename="data/train-00000-of-00003-0a0d1552d15aa359.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(fpath)
    num_rows = table.num_rows
    print(f"Lendo {num_rows} exemplos de carros reais do Stanford Cars...")

    found_per_make: dict[str, list[dict[str, Any]]] = {make: [] for make in TARGET_MAKES}
    extracted: list[dict[str, Any]] = []
    batch_size = 500
    for start in range(0, min(num_rows, 2000), batch_size):
        sub = table.slice(start, batch_size).to_pylist()
        for row in sub:
            full_name = row["clip_tags_ViT_L_14_simple_specific"].strip()
            parts = full_name.split()
            if not parts:
                continue
            make = parts[0].lower()
            if make not in found_per_make or len(found_per_make[make]) >= 2:
                continue
            filename = f"real_{make}_{len(found_per_make[make]) + 1}.jpg"
            save_path = target_dir / filename
            with Image.open(io.BytesIO(row["image"]["bytes"])) as opened:
                im = opened.convert("RGB")
                im.save(save_path, "JPEG", quality=92)
                size = im.size
            info = {
                "filename": filename,
                "full_name": full_name.title(),
                "make": make,
                "body_type": infer_body_type(full_name),
                "caption": row.get("blip_caption_beam_5", ""),
                "width": size[0],
                "height": size[1],
            }
            found_per_make[make].append(info)
            extracted.append(info)
            print(f"Salvo: {filename} -> {full_name} ({size})")
    write_json(root / "benchmarks/datasets/vehicles/real_cars_metadata.json", extracted)
    return extracted


def main() -> int:
    """Load environment configuration and extract the real-cars sample."""
    load_dotenv()
    extracted = extract_cars()
    print(f"\nTotal de fotos reais extraídas: {len(extracted)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
