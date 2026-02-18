from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from main import (
    load,
    split_80_10_10,
    labeled_unlabeled_split,
    zscore_stats,
    save_splits_npz,
    minmax,
    random_shift,
    noise_injection,
)

from stat1 import (
    save_split_summary_csv,
    save_class_counts_csv,
    plot_class_distribution,
    save_preprocess_stats_csv,
    save_augmentation_examples,
)

def main(seed=123):
    # Output folder
    out_dir = Path("results/1")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load full dataset pool
    X, y = load()

    # Splits
    train_pool_idx, val_idx, test_idx = split_80_10_10(y, seed=seed)
    labeled_idx, unlabeled_idx = labeled_unlabeled_split(
        y, train_pool_idx, labeled_fraction=0.20, seed=seed
    )

    # Preprocessing stats
    z_mean, z_std = zscore_stats(X, train_pool_idx)

    # Save indices
    out_npz = out_dir / "result.npz"
    save_splits_npz(out_npz, train_pool_idx, val_idx, test_idx, labeled_idx, unlabeled_idx, seed)

    d = np.load(out_npz, allow_pickle=False)
    np.savez(
        out_npz,
        **{k: d[k] for k in d.files},
        zscore_mean=np.float32(z_mean),
        zscore_std=np.float32(z_std),
    )

    print("Saved splits to:", out_npz)
    print("Sizes:", len(train_pool_idx), len(val_idx), len(test_idx), len(labeled_idx), len(unlabeled_idx))
    print("Z-score mean/std:", float(z_mean), float(z_std))

    X_mm = minmax(X)

    save_split_summary_csv(out_dir / "split_summary.csv", seed, train_pool_idx, val_idx, test_idx, labeled_idx, unlabeled_idx)
    save_class_counts_csv(out_dir / "class_counts.csv", y, train_pool_idx, val_idx, test_idx, labeled_idx, unlabeled_idx)
    plot_class_distribution(out_dir / "class_distribution.png", y, train_pool_idx, val_idx, test_idx, labeled_idx, unlabeled_idx)
    save_preprocess_stats_csv(out_dir / "preprocess_stats.csv", X, X_mm, y, train_pool_idx, val_idx, test_idx, z_mean, z_std)

    save_augmentation_examples(
        out_dir=out_dir / "augment_examples",
        X_train_mm=X_mm[train_pool_idx[:12]],
        seed=seed,
        shift_fn=random_shift,
        noise_fn=noise_injection
    )

    print("Saved Stage 1 stats/plots to:", out_dir)

if __name__ == "__main__":
    main(seed=123)
