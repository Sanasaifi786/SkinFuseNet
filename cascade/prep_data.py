"""
prep_data.py  --  Step 1 of the cascade pipeline.

Builds two CSVs with harmonized labels + metadata:
  source_split.csv    (ISIC 2019, with a `split` column: train/val/cal/test)
  external.csv        (PAD-UFES-20, all rows = external test)

Expected files (edit the paths in CONFIG):
  ISIC 2019:  ISIC_2019_Training_GroundTruth.csv, ISIC_2019_Training_Metadata.csv,
              images in ISIC_2019_Training_Input/<image>.jpg
  PAD-UFES-20: metadata.csv, images in imgs_part_*/<img_id>

Usage:
  python prep_data.py --seed 0
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA_ROOT = "C:/Users/samee/Downloads/cascade_data"
CONFIG = dict(
    isic_gt=f"{DATA_ROOT}/isic2019/ISIC_2019_Training_GroundTruth.csv",
    isic_meta=f"{DATA_ROOT}/isic2019/ISIC_2019_Training_Metadata.csv",
    isic_img_dir=f"{DATA_ROOT}/isic2019/ISIC_2019_Training_Input",
    pad_meta=f"{DATA_ROOT}/pad_ufes_20/metadata.csv",
    pad_img_dir=f"{DATA_ROOT}/pad_ufes_20/images",   # flatten the imgs_part_* folders here
)

CLASSES = ["MEL", "NEV", "BCC", "AK", "SCC", "BK"]   # harmonized, Table I
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# ISIC 2019 label column -> harmonized class (DF, VASC, UNK excluded)
ISIC_MAP = {"MEL": "MEL", "NV": "NEV", "BCC": "BCC", "AK": "AK", "SCC": "SCC", "BKL": "BK"}
# PAD-UFES-20 diagnostic -> harmonized class
PAD_MAP = {"MEL": "MEL", "NEV": "NEV", "BCC": "BCC", "ACK": "AK", "SCC": "SCC", "SEK": "BK"}

# Coarse region set shared by both datasets. REVIEW: hand/foot vs palms/soles is approximate.
REGIONS = ["head_neck", "torso", "upper_ext", "lower_ext", "other"]
ISIC_REGION = {
    "head/neck": "head_neck",
    "anterior torso": "torso", "posterior torso": "torso", "lateral torso": "torso",
    "upper extremity": "upper_ext",
    "lower extremity": "lower_ext",
    "palms/soles": "other", "oral/genital": "other",
}
PAD_REGION = {
    "FACE": "head_neck", "NOSE": "head_neck", "EAR": "head_neck", "LIP": "head_neck",
    "SCALP": "head_neck", "NECK": "head_neck",
    "CHEST": "torso", "BACK": "torso", "ABDOMEN": "torso",
    "ARM": "upper_ext", "FOREARM": "upper_ext", "HAND": "upper_ext",
    "THIGH": "lower_ext", "FOOT": "lower_ext",
}


def load_isic():
    gt = pd.read_csv(CONFIG["isic_gt"])
    meta = pd.read_csv(CONFIG["isic_meta"])
    df = gt.merge(meta, on="image", how="left")

    # label = argmax over the 8 one-hot columns; keep only the 6 shared classes
    label_cols = ["MEL", "NV", "BCC", "AK", "BKL", "SCC", "DF", "VASC"]
    df["raw_label"] = df[label_cols].idxmax(axis=1)
    df = df[df["raw_label"].isin(ISIC_MAP)].copy()
    df["label"] = df["raw_label"].map(ISIC_MAP)

    df["age"] = df["age_approx"]
    df["sex"] = df["sex"].str.lower().map({"male": 0, "female": 1})
    df["region"] = df["anatom_site_general"].str.lower().map(ISIC_REGION)

    # group id for leakage control: lesion_id when present (HAM10000 part), else image
    df["group"] = df["lesion_id"].fillna(df["image"]).astype(str)
    df["path"] = CONFIG["isic_img_dir"] + "/" + df["image"] + ".jpg"
    return df[["image", "path", "label", "age", "sex", "region", "group"]]


def load_pad():
    df = pd.read_csv(CONFIG["pad_meta"])
    df = df[df["diagnostic"].isin(PAD_MAP)].copy()
    df["label"] = df["diagnostic"].map(PAD_MAP)
    df["image"] = df["img_id"]
    df["age"] = df["age"]
    df["sex"] = df["gender"].str.upper().map({"MALE": 0, "FEMALE": 1})
    df["region"] = df["region"].str.upper().map(PAD_REGION)
    df["group"] = df["patient_id"].astype(str)   # patient-level groups (bootstrap + no leakage)
    df["path"] = CONFIG["pad_img_dir"] + "/" + df["img_id"]
    return df[["image", "path", "label", "age", "sex", "region", "group"]]


def add_availability(df, rng_seed=0):
    """Missing-value mask a in {0,1}^3 for (age, sex, region)."""
    df = df.copy()
    df["a_age"] = df["age"].notna().astype(int)
    df["a_sex"] = df["sex"].notna().astype(int)
    df["a_region"] = df["region"].notna().astype(int)
    return df


def make_split(df, seed):
    """70/10/10/10 grouped + stratified split via 10-fold StratifiedGroupKFold."""
    y = df["label"].map(CLASS_TO_ID).values
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, idx) in enumerate(sgkf.split(df, y, groups=df["group"].values)):
        fold[idx] = k
    split = np.select([fold <= 6, fold == 7, fold == 8], ["train", "val", "cal"], default="test")
    out = df.copy()
    out["split"] = split
    return out


def check_no_group_leak(df):
    g = df.groupby("group")["split"].nunique()
    assert (g == 1).all(), "Some lesion groups appear in more than one split!"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = add_availability(load_isic())
    src = make_split(src, args.seed)
    check_no_group_leak(src)
    ext = add_availability(load_pad())

    src.to_csv(f"source_split_seed{args.seed}.csv", index=False)
    ext.to_csv("external.csv", index=False)

    print("\n=== Table III: class distribution ===")
    t3 = pd.DataFrame({
        "ISIC2019": src["label"].value_counts(),
        "PAD-UFES-20": ext["label"].value_counts(),
    }).reindex(CLASSES)
    t3.loc["Total"] = t3.sum()
    print(t3)

    print("\nSplit sizes:\n", src["split"].value_counts())
    print("\nMetadata availability (ISIC):", src[["a_age", "a_sex", "a_region"]].mean().round(3).to_dict())
    print("Metadata availability (PAD): ", ext[["a_age", "a_sex", "a_region"]].mean().round(3).to_dict())
