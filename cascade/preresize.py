"""preresize.py -- resize every image to 256x256 once (ISIC originals are huge; this makes training ~5-10x faster).
Run after prep_data.py:  python preresize.py
"""
import os
from multiprocessing import Pool
import pandas as pd
from PIL import Image
from common import CACHE_DIR, cache_path


def work(args):
    src, image = args
    dst = cache_path(image)
    if os.path.exists(dst):
        return
    Image.open(src).convert("RGB").resize((256, 256), Image.BILINEAR).save(dst, quality=95)


if __name__ == "__main__":
    os.makedirs(CACHE_DIR, exist_ok=True)
    src = pd.read_csv("source_split_seed0.csv")
    ext = pd.read_csv("external.csv")
    jobs = list(zip(src["path"], src["image"])) + list(zip(ext["path"], ext["image"]))
    with Pool(os.cpu_count()) as p:
        for i, _ in enumerate(p.imap_unordered(work, jobs, chunksize=64)):
            if i % 2000 == 0:
                print(i, "/", len(jobs))
    print("done ->", CACHE_DIR)
