"""Verify upstream archives and unpack only the files needed by ToolWOZ."""
import hashlib
import os
from pathlib import Path
import shutil
import zipfile


ARCHIVES = {
    "dataset.zip": "8cc9aa20b9eeb342ced649ed196a6d1302423ca19539e64df002c545995100bb",
    "llama3-josh-toolwoz-for-KTO.zip": "137aec7c516853fd8ea402900455f0a8dc63ef226ffe379a4e43ff51f39fccb3",
}


def main():
    root = Path(os.environ.get("TOOLWOZ_ROOT", "runs/toolwoz")).expanduser().resolve()
    upstream = Path(os.environ.get("TOOLWOZ_UPSTREAM", root / "upstream")).expanduser().resolve()
    for name, expected in ARCHIVES.items():
        path = upstream / "data" / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}. Check the pinned upstream revision.")
    with zipfile.ZipFile(upstream / "data/dataset.zip") as archive:
        for name in ("data.json", "delex.json"):
            path = upstream / "data" / name
            temp = path.with_suffix(".partial")
            with archive.open(name) as source, temp.open("wb") as target:
                shutil.copyfileobj(source, target)
            temp.replace(path)
    (root / "data").mkdir(parents=True, exist_ok=True)
    print(f"Verified ToolWOZ archives. Run src/official.py to build the splits under {root / 'data'}.")


if __name__ == "__main__":
    main()
