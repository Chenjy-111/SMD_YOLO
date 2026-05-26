"""Download Singapore Maritime Dataset (SMD) from official source.

SMD dataset structure (after extraction):
    data/raw/
    ├── VIS/
    │   ├── Onshore/
    │   │   ├── MVI_XXXX_VIS/
    │   │   │   ├── img/          # frame images (000001.jpg, ...)
    │   │   │   └── gt/           # ground truth (.mat per sequence)
    │   │   └── ...
    │   └── Onboard/
    │       └── ...
    └── NIR/                      # discarded, we only use VIS
"""

import os
import sys
import zipfile
import argparse
from pathlib import Path

import yaml
import requests
from tqdm import tqdm


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_file(url: str, dest: Path, chunk_size: int = 8192) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=dest.name, total=total, unit="B", unit_scale=True, unit_divisor=1024
    ) as bar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            bar.update(len(chunk))


def extract_zip(zip_path: Path, dest: Path) -> None:
    print(f"Extracting {zip_path} -> {dest}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    print(f"Extraction complete. Contents: {os.listdir(dest)}")


def validate_smd_structure(raw_dir: Path) -> bool:
    """Check that extracted data contains expected VIS/ directory with sequences."""
    vis_dir = raw_dir / "VIS"
    if not vis_dir.exists():
        print(f"ERROR: VIS/ directory not found in {raw_dir}")
        print(f"Contents: {list(raw_dir.iterdir())[:10]}")
        return False
    sequences = list(vis_dir.rglob("img"))
    if not sequences:
        print(f"ERROR: No 'img/' subdirectories found under VIS/")
        return False
    print(f"Found {len(sequences)} VIS sequences with frame images")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download SMD dataset")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to config YAML"
    )
    args = parser.parse_args()

    config = load_config(args.config)
    url = config["download"]["url"]
    local_zip = config["download"]["local_zip"]
    raw_dir = Path(config["paths"]["raw_data"])

    if local_zip:
        zip_path = Path(local_zip)
        if not zip_path.exists():
            print(f"ERROR: Local zip not found: {local_zip}")
            sys.exit(1)
    elif url:
        zip_path = raw_dir / "smd_dataset.zip"
        if zip_path.exists():
            print(f"Zip already downloaded: {zip_path}")
        else:
            print(f"Downloading SMD from: {url}")
            download_file(url, zip_path)
    else:
        print("ERROR: Set either download.url or download.local_zip in config.yaml")
        sys.exit(1)

    extract_zip(zip_path, raw_dir)

    if validate_smd_structure(raw_dir):
        print("SMD dataset ready.")
        if not local_zip:
            print(f"You may delete the zip to save space: {zip_path}")
    else:
        print("Dataset validation failed. Check the extraction output.")
        sys.exit(1)


if __name__ == "__main__":
    main()
