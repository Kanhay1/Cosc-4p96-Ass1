from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def _counts(y, idx):
    return np.bincount(y[idx], minlength=10)

def save_split_summary_csv(path, seed, train_pool_idx, val_idx, test_idx, labeled_idx, unlabeled_idx):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("seed,train_pool,val,test,labeled,unlabeled\n")
        f.write(f"{seed},{len(train_pool_idx)},{len(val_idx)},{len(test_idx)},{len(labeled_idx)},{len(unlabeled_idx)}\n")

def save_class_counts_csv(path, y, train_pool_idx, val_idx, test_idx, labeled_idx, unlabeled_idx):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows = {
        "train_pool": _counts(y, train_pool_idx),
        "val": _counts(y, val_idx),
        "test": _counts(y, test_idx),
        "labeled": _counts(y, labeled_idx),
        "unlabeled": _counts(y, unlabeled_idx),
    }

    with open(path, "w") as f:
        f.write("split," + ",".join([f"class{i}" for i in range(10)]) + "\n")
        for split, c in rows.items():
            f.write(split + "," + ",".join(map(str, c.tolist())) + "\n")

def plot_class_distribution(path, y, train_pool_idx, val_idx, test_idx, labeled_idx, unlabeled_idx):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    splits = {
        "train_pool": _counts(y, train_pool_idx),
        "val": _counts(y, val_idx),
        "test": _counts(y, test_idx),
        "labeled": _counts(y, labeled_idx),
        "unlabeled": _counts(y, unlabeled_idx),
    }

    x = np.arange(10)
    plt.figure()
    for name, c in splits.items():
        plt.plot(x, c, marker="o", label=name)

    plt.xticks(x, [str(i) for i in range(10)])
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.title("Fashion-MNIST Class Distribution by Split")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def save_preprocess_stats_csv(path, X_raw, X_mm, y, train_pool_idx, val_idx, test_idx, z_mean, z_std):
    """
    Saves basic pixel stats before/after min-max and the z-score parameters.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def stats(X, idx):
        Xi = X[idx]
        return float(Xi.min()), float(Xi.max()), float(Xi.mean()), float(Xi.std())

    raw_train = stats(X_raw, train_pool_idx)
    mm_train  = stats(X_mm, train_pool_idx)
    raw_val   = stats(X_raw, val_idx)
    mm_val    = stats(X_mm, val_idx)
    raw_test  = stats(X_raw, test_idx)
    mm_test   = stats(X_mm, test_idx)

    with open(path, "w") as f:
        f.write("split,raw_min,raw_max,raw_mean,raw_std,mm_min,mm_max,mm_mean,mm_std\n")
        f.write(f"train_pool,{raw_train[0]},{raw_train[1]},{raw_train[2]},{raw_train[3]},{mm_train[0]},{mm_train[1]},{mm_train[2]},{mm_train[3]}\n")
        f.write(f"val,{raw_val[0]},{raw_val[1]},{raw_val[2]},{raw_val[3]},{mm_val[0]},{mm_val[1]},{mm_val[2]},{mm_val[3]}\n")
        f.write(f"test,{raw_test[0]},{raw_test[1]},{raw_test[2]},{raw_test[3]},{mm_test[0]},{mm_test[1]},{mm_test[2]},{mm_test[3]}\n")
        f.write(f"\n# zscore_mean (train_pool only),{float(z_mean)}\n")
        f.write(f"# zscore_std (train_pool only),{float(z_std)}\n")

def save_augmentation_examples(out_dir, X_train_mm, seed, shift_fn, noise_fn):

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_orig = X_train_mm.astype(np.float32)
    X_shift = shift_fn(X_orig, max_shift=2, seed=seed)
    X_noise = noise_fn(X_orig, sigma=0.02, seed=seed)

    # Save one grid image
    n = min(len(X_orig), 12)
    plt.figure(figsize=(9, 6))

    for i in range(n):
        # original
        ax = plt.subplot(3, n, i + 1)
        ax.imshow(X_orig[i], cmap="gray")
        ax.axis("off")
        if i == 0: ax.set_title("orig")

        # shifted
        ax = plt.subplot(3, n, n + i + 1)
        ax.imshow(X_shift[i], cmap="gray")
        ax.axis("off")
        if i == 0: ax.set_title("shift")

        # noise
        ax = plt.subplot(3, n, 2*n + i + 1)
        ax.imshow(X_noise[i], cmap="gray")
        ax.axis("off")
        if i == 0: ax.set_title("noise")

    plt.tight_layout()
    plt.savefig(out_dir / "augment_grid.png")
    plt.close()
