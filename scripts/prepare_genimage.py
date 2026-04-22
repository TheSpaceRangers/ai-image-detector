"""
prepare_genimage.py — Organise le dataset GenImage en structure REAL/FAKE.

GenImage brut (Kaggle) :
  genimage/
  ├── imagenet_ai_0419_sdv4/train/ai/      ← FAKE
  ├── imagenet_ai_0419_sdv4/train/nature/  ← REAL
  ├── imagenet_ai_0419_sdv5/...
  └── ...

Structure cible pour detector_v2.py :
  data/genimage/
  ├── train/
  │   ├── REAL/   (symlinks ou copies)
  │   └── FAKE/
  │       ├── sdv4/
  │       ├── sdv5/
  │       └── ...
  └── val/
      ├── REAL/
      └── FAKE/

Usage :
  python scripts/prepare_genimage.py --src /path/to/genimage/raw --dst backend/data/genimage
"""

import argparse
import os
from pathlib import Path


GENERATOR_DIRS = [
    "imagenet_ai_0419_sdv4",
    "imagenet_ai_0419_sdv5",
    "imagenet_ai_0424_sdxl",
    "imagenet_ai_0419_wukong",
    "imagenet_ai_0419_dalle",
    "imagenet_ai_0419_glide",
    "imagenet_ai_0508_adm",
    "imagenet_ai_0424_midjourneyv5",
]
REAL_DIR = "imagenet_val"


def link_or_copy(src: Path, dst: Path, use_symlink: bool = True) -> int:
    """Crée des symlinks (ou copies) de src vers dst. Retourne le nb de fichiers."""
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    for img in src.rglob("*"):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        target = dst / img.name
        if target.exists():
            continue
        if use_symlink:
            target.symlink_to(img.resolve())
        else:
            import shutil
            shutil.copy2(img, target)
        count += 1
    return count


def prepare(src: Path, dst: Path, use_symlink: bool = True) -> None:
    print(f"Source : {src}")
    print(f"Dest   : {dst}")
    print(f"Mode   : {'symlinks' if use_symlink else 'copies'}\n")

    for split in ("train", "val"):
        real_src = src / REAL_DIR / split
        if not real_src.exists():
            real_src = src / REAL_DIR  # fallback sans split
        real_dst = dst / split / "REAL"
        n = link_or_copy(real_src, real_dst, use_symlink)
        print(f"[{split}/REAL] {n} images ← {real_src.name}")

        for gen in GENERATOR_DIRS:
            gen_src = src / gen / split / "ai"
            if not gen_src.exists():
                gen_src = src / gen / "ai"  # fallback
            if not gen_src.exists():
                print(f"  ⚠ introuvable : {gen_src}")
                continue
            slug = gen.replace("imagenet_ai_", "").replace("imagenet_ai_0419_", "").replace("imagenet_ai_0424_", "").replace("imagenet_ai_0508_", "")
            fake_dst = dst / split / "FAKE" / slug
            n = link_or_copy(gen_src, fake_dst, use_symlink)
            print(f"[{split}/FAKE/{slug}] {n} images")

    print("\nTerminé.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Dossier GenImage brut")
    parser.add_argument("--dst", default="backend/data/genimage", help="Destination")
    parser.add_argument("--copy", action="store_true", help="Copier au lieu de symlinkter")
    args = parser.parse_args()

    prepare(Path(args.src), Path(args.dst), use_symlink=not args.copy)
