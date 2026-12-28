"""Split a class-folder image dataset into train/valid/test folders."""
from pathlib import Path
import random, shutil, argparse
EXTS={".jpg",".jpeg",".png",".bmp",".webp"}
def split_dataset(source_dir, output_dir, train_ratio=.8, valid_ratio=.1, seed=42):
    src=Path(source_dir); out=Path(output_dir)
    if not src.is_dir(): raise FileNotFoundError(src)
    classes=sorted(p for p in src.iterdir() if p.is_dir())
    if not classes: raise ValueError("No class subfolders found.")
    rng=random.Random(seed)
    for split in ("train","valid","test"): (out/split).mkdir(parents=True,exist_ok=True)
    for cls in classes:
        images=[p for p in cls.iterdir() if p.is_file() and p.suffix.lower() in EXTS]
        rng.shuffle(images); n=len(images); a=int(n*train_ratio); b=int(n*valid_ratio)
        for split, items in {"train":images[:a],"valid":images[a:a+b],"test":images[a+b:]}.items():
            dest=out/split/cls.name; dest.mkdir(parents=True,exist_ok=True)
            for item in items: shutil.copy2(item,dest/item.name)
    print("Created split at",out)
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--source_dir",required=True); p.add_argument("--output_dir",required=True)
    a=p.parse_args(); split_dataset(a.source_dir,a.output_dir)
