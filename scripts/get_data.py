"""Download the Sephora product file and check it is the expected version.

Source: "Sephora Products and Skincare Reviews" by Nady Inky on Kaggle
(https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews),
license CC BY 4.0. If you have the Kaggle CLI set up, this script uses it.
Otherwise it falls back to a public GitHub copy of the same file. Either way
the SHA-256 must match, so you always analyse the exact same data.
"""
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

DEST = Path("data/raw/product_info.csv")
SHA256 = "d5ddb391be522e7bfcecbba93dd61129217c1381bf14a7580c0f6097ac8da063"
MIRROR = "https://raw.githubusercontent.com/cathiasth/Sephora-products-reviews-ml/master/product_info.csv"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def from_kaggle(tmp: Path) -> Path | None:
    if not shutil.which("kaggle"):
        return None
    r = subprocess.run(["kaggle", "datasets", "download", "nadyinky/sephora-products-and-skincare-reviews",
                        "-f", "product_info.csv", "-p", str(tmp), "--unzip"], capture_output=True, text=True)
    f = tmp / "product_info.csv"
    return f if r.returncode == 0 and f.exists() else None


def main():
    if DEST.exists() and sha256(DEST) == SHA256:
        print(f"{DEST} already present and verified.")
        return 0
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        f = from_kaggle(tmp)
        if f is None:
            print("Kaggle CLI not available; downloading the public GitHub copy.")
            f = tmp / "product_info.csv"
            urllib.request.urlretrieve(MIRROR, f)
        got = sha256(f)
        if got != SHA256:
            print(f"Checksum mismatch ({got}). Not using this file.", file=sys.stderr)
            return 1
        shutil.move(str(f), DEST)
    print(f"Saved and verified {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
