"""Télécharge uniquement les entrées brutes nécessaires ; aucun fichier n'est redistribué."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "raw"
FILES = {
    "cifar10_test.parquet": (
        "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet",
        "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"),
    "pgd.pt": (
        "https://huggingface.co/datasets/amanyagami/cifar32-weights-adv/resolve/main/adversarial/cifar10/resnet18/pgd.pt",
        "f5855154f24f3bc537e0fdd1cdbdd9e8a0e79ea5e684cc3ed54cfb1e93e7d89c"),
    "resnet18.pth": (
        "https://huggingface.co/edadaltocg/resnet18_cifar10/resolve/main/pytorch_model.bin",
        "f656242526b567dbd46857276acbcfcb4ee74a7f8a7ae5e56557b7e8fa5d914a"),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        target = DESTINATION / name
        if target.exists() and digest(target) == expected:
            print(f"OK {name}")
            continue
        temporary = target.with_suffix(target.suffix + ".part")
        print(f"Téléchargement de {name}…", flush=True)
        urllib.request.urlretrieve(url, temporary)
        if digest(temporary) != expected:
            temporary.unlink(missing_ok=True)
            raise ValueError(f"Empreinte SHA-256 incorrecte pour {name}")
        temporary.replace(target)
        print(f"OK {name}")


if __name__ == "__main__":
    main()
