"""sanity.py -- verify seed npz keys and print Stage 1 / Stage 2 BAcc at masks 111 and 000."""
import argparse
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from common import MASK_COMBOS


def check_keys(z, has_phi=False):
    for sp in ["val", "cal", "test", "ext"]:
        assert f"{sp}_y" in z, f"Missing {sp}_y"
        for c in MASK_COMBOS:
            assert f"{sp}_{c}_logits" in z, f"Missing {sp}_{c}_logits"
            if has_phi:
                assert f"{sp}_{c}_phi" in z, f"Missing {sp}_{c}_phi"
    if has_phi:
        assert "train_111_logits" in z and "train_111_phi" in z, "Missing train_111 keys"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="vits14")
    args = ap.parse_args()

    s1 = np.load(f"runs/seed{args.seed}/stage1.npz")
    s2 = np.load(f"runs/seed{args.seed}/stage2_{args.arch}.npz")
    check_keys(s1, has_phi=True)
    check_keys(s2, has_phi=False)
    print(f"Key check passed for seed {args.seed} (stage1.npz & stage2_{args.arch}.npz).")

    for split_name, sp in [("Source test", "test"), ("External (PAD)", "ext")]:
        assert np.array_equal(s1[f"{sp}_y"], s2[f"{sp}_y"]), f"Label mismatch on {sp}"
        y = s1[f"{sp}_y"]
        for mask in ["111", "000"]:
            b1 = balanced_accuracy_score(y, s1[f"{sp}_{mask}_logits"].argmax(1))
            b2 = balanced_accuracy_score(y, s2[f"{sp}_{mask}_logits"].argmax(1))
            print(f"{split_name:15s} | mask {mask} | Stage1 BAcc={b1:.4f} | Stage2 BAcc={b2:.4f}")


if __name__ == "__main__":
    main()
