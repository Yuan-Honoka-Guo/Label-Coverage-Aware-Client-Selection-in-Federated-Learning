"""Download official FashionMNIST gzip files; keep raw data out of Git."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from .make_splits import DATA_DIR, MD5, verify_source


SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


def download(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in MD5.items():
        destination = data_dir / name
        if destination.exists() and hashlib.md5(destination.read_bytes()).hexdigest() == expected:
            print("Verified existing:", name)
            continue
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=data_dir, suffix=".part", delete=False) as output:
                temporary = Path(output.name)
                with urlopen(SOURCE + name, timeout=60) as response:
                    shutil.copyfileobj(response, output)
            if hashlib.md5(temporary.read_bytes()).hexdigest() != expected:
                raise ValueError("Downloaded file failed official MD5: " + name)
            temporary.replace(destination)
            print("Downloaded and verified:", name)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    verify_source(data_dir)
    print("All four source files verified:", data_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    download(args.data_dir)


if __name__ == "__main__":
    main()
