from pathlib import Path
import numpy as np
import pandas as pd

def load_fashion_mnist_csv(data_dir="data/fashion-mnist"):
    # Load the Fashion-MNIST dataset
    data_dir = Path(data_dir)
    train_path = data_dir / "fashion-mnist_train.csv"
    test_path = data_dir / "fashion-mnist_test.csv"
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    # Splits column 0 (labels) and columns 1..784 (pixels), reshaping pixels into 28x28 images.
    y_train = train_df.iloc[:, 0].to_numpy(dtype=np.int64)
    x_train = train_df.iloc[:, 1:].to_numpy(dtype=np.float32).reshape(-1, 28, 28)
    
    y_test = test_df.iloc[:, 0].to_numpy(dtype=np.int64)
    x_test = test_df.iloc[:, 1:].to_numpy(dtype=np.float32).reshape(-1, 28, 28)
    
    return (x_train, y_train), (x_test, y_test)

def load(data_dir="data/fashion-mnist"):
     # Combines the dataset’s provided train and test sets into one pool (70,000 samples).
    (X_tr, y_tr), (X_te, y_te) = load_fashion_mnist_csv(data_dir)
    X=np.concatenate([X_tr, X_te], axis=0)
    y=np.concatenate([y_tr, y_te], axis=0)
    return X, y

def split_80_10_10(y, seed=123):
    # data set split into 80% train, 10% validation, and 10% test sets.
    rng = np.random.default_rng(seed)
    y = np.asarray(y)

    train_parts = []
    val_parts = []
    test_parts = []

    classes = np.unique(y)

    for c in classes:
        idx_c = np.where(y == c)[0]      
        rng.shuffle(idx_c)               

        n = len(idx_c)
        n_test = int(round(0.10 * n))
        n_val  = int(round(0.10 * n))
        n_train = n - n_val - n_test     # remainder goes to train_pool

        train_c = idx_c[:n_train]
        val_c   = idx_c[n_train:n_train + n_val]
        test_c  = idx_c[n_train + n_val:]

        train_parts.append(train_c)
        val_parts.append(val_c)
        test_parts.append(test_c)

    train_pool_idx = np.concatenate(train_parts)
    val_idx        = np.concatenate(val_parts)
    test_idx       = np.concatenate(test_parts)

    rng.shuffle(train_pool_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return train_pool_idx, val_idx, test_idx

def labeled_unlabeled_split(y, train_pool_idx, labeled_fraction=0.20, seed=123):
   # splits the data set into a labeled set (20%) and an unlabeled set (80%).
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
 
    labeled_parts = []
    unlabeled_parts = []

    classes = np.unique(y[train_pool_idx])

    for c in classes:
        idx_c = train_pool_idx[y[train_pool_idx] == c]  
        idx_c = idx_c.copy()
        rng.shuffle(idx_c)

        n = len(idx_c)
        n_labeled = int(round(labeled_fraction * n))
        labeled_c = idx_c[:n_labeled]
        unlabeled_c = idx_c[n_labeled:]

        labeled_parts.append(labeled_c)
        unlabeled_parts.append(unlabeled_c)

    labeled_idx = np.concatenate(labeled_parts)
    unlabeled_idx = np.concatenate(unlabeled_parts)

    # shuffle so it's mixed
    rng.shuffle(labeled_idx)
    rng.shuffle(unlabeled_idx)

    return labeled_idx, unlabeled_idx

# preprocessing
def minmax(X):
    return X.astype(np.float32) / 255.0


def zscore_stats(X, train_pool_idx):
   # Compute mean and std ONLY on the train_pool
    X_train = X[train_pool_idx].astype(np.float32)

    mean = np.float32(X_train.mean())
    std = np.float32(X_train.std())
    if std < 1e-8:
        std = np.float32(1e-8)
    return mean, std


def zscore(X, mean, std):
    X = X.astype(np.float32)
    return (X - mean) / std

# Augmentations
def random_shift(X, max_shift=2, seed=123):
    rng = np.random.default_rng(seed)
    N, H, W = X.shape
    out = np.empty_like(X)

    for i in range(N):
        dx = rng.integers(-max_shift, max_shift + 1)
        dy = rng.integers(-max_shift, max_shift + 1)

        img = X[i]
        shifted = np.zeros_like(img)

        x_src0 = max(0, -dx)
        x_src1 = min(W, W - dx)
        x_dst0 = max(0, dx)
        x_dst1 = min(W, W + dx)

        y_src0 = max(0, -dy)
        y_src1 = min(H, H - dy)
        y_dst0 = max(0, dy)
        y_dst1 = min(H, H + dy)

        shifted[y_dst0:y_dst1, x_dst0:x_dst1] = img[y_src0:y_src1, x_src0:x_src1]
        out[i] = shifted
    return out

def noise_injection(X, sigma=0.02, seed=123):
    # Random noise injection
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=X.shape).astype(np.float32)
    return np.clip(X + noise, 0.0, 1.0).astype(np.float32)

def save_splits_npz(filepath, train_pool_idx, val_idx, test_idx, labeled_idx, unlabeled_idx, seed):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        filepath,
        seed=np.int64(seed),
        train_pool_idx=train_pool_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        labeled_idx=labeled_idx,
        unlabeled_idx=unlabeled_idx,
    )