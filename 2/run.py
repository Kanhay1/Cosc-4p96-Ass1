from pathlib import Path
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import torch

# Import Stage 1 functions from folder "1/"
sys.path.append("1")
from main import load, minmax  

from model import MLP
from train import train_supervised, evaluate


def plot_curves(out_path, history, title):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title + " (Loss)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path.with_suffix(".loss.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title + " (Accuracy)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path.with_suffix(".acc.png"))
    plt.close()


def Labeled_10per(y, labeled_idx, seed):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    labeled_idx = np.asarray(labeled_idx)

    picked_parts = []
    classes = np.unique(y[labeled_idx])

    for c in classes:
        idx_c = labeled_idx[y[labeled_idx] == c].copy()
        rng.shuffle(idx_c)

        n_pick = int(round(0.5 * len(idx_c)))  # half of 20% = 10%
        picked_parts.append(idx_c[:n_pick])

    labeled10_idx = np.concatenate(picked_parts)
    rng.shuffle(labeled10_idx)
    return labeled10_idx


def main():
    seeds = [1, 123, 12345]
    init_types = ["uniform", "normal", "he"]   
    lrs = [0.001, 0.01, 0.1]                 
    momentums = [0.5, 0.9, 0.99]             

    batch_size = 128
    max_epochs = 50
    early_stop_window = 10

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Stage 1 splits
    splits = np.load("results/1/result.npz", allow_pickle=False)
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]
    labeled_idx = splits["labeled_idx"]

    # Load and preprocess dataset
    X, y = load()          # (70000, 28, 28)
    X = minmax(X)          # [0,1]
    X_flat = X.reshape(X.shape[0], -1).astype(np.float32)

    X_t = torch.from_numpy(X_flat)
    y_t = torch.from_numpy(y.astype(np.int64))

    # Validation and test sets
    X_val = X_t[val_idx]
    y_val = y_t[val_idx]
    X_test = X_t[test_idx]
    y_test = y_t[test_idx]

    out_dir = Path("results/2")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    best_overall = None  # best by val_acc

    for seed in seeds:
        labeled10_idx = Labeled_10per(y, labeled_idx, seed=seed)
        X_train = X_t[labeled10_idx]
        y_train = y_t[labeled10_idx]

        print(f"\n[seed {seed}] labeled10 size = {len(labeled10_idx)}")

        for init_type in init_types:
            for lr in lrs:
                for momentum in momentums:
                    net = MLP(hidden_dims=(256, 128), init_type=init_type)

                    net, history = train_supervised(
                        net,
                        X_train, y_train,
                        X_val, y_val,
                        lr=lr,
                        momentum=momentum,
                        batch_size=batch_size,
                        max_epochs=max_epochs,
                        early_stop_window=early_stop_window,
                        seed=seed,
                        device=device,
                    )

                    # final eval on val and test
                    val_loss, val_acc = evaluate(net, X_val, y_val, device=device)
                    test_loss, test_acc = evaluate(net, X_test, y_test, device=device)

                    tag = f"seed{seed}_init{init_type}_lr{lr}_mom{momentum}"

                    result = {
                        "seed": seed,
                        "init_type": init_type,
                        "preprocessing": "minmax",
                        "lr": lr,
                        "momentum": momentum,
                        "batch_size": batch_size,
                        "max_epochs": max_epochs,
                        "early_stop_window": early_stop_window,
                        "train_labeled_size": int(len(labeled10_idx)),
                        "epochs_ran": int(history["epochs"]),
                        "early_stopped": bool(history["early_stopped"]),
                        "training_time": float(history["time_sec"]),
                        "val_loss": float(val_loss),
                        "val_acc": float(val_acc),
                        "test_loss": float(test_loss),
                        "test_acc": float(test_acc),
                    }
                    all_results.append(result)

                    print(tag, f"val_acc={val_acc:.4f}", f"test_acc={test_acc:.4f}")

                    # Track best overall config by val_acc
                    if best_overall is None or (result["val_acc"] > best_overall["val_acc"]) or (
                        result["val_acc"] == best_overall["val_acc"] and result["val_loss"] < best_overall["val_loss"]
                    ):
                        best_overall = result

    # Calculate total training time across all runs
    total_training_time = sum(r["training_time"] for r in all_results)
    print(f"\nTotal training time for Stage 2: {total_training_time:.2f} seconds ({total_training_time/60:.2f} minutes)")
    print(f"Number of runs: {len(all_results)}")
    print(f"Average time per run: {total_training_time/len(all_results):.2f} seconds")

    with open(out_dir / "stage2_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    with open(out_dir / "stage2_best_overall.json", "w") as f:
        json.dump(best_overall, f, indent=2)

    print("\nSaved Stage 2 sweep results to:", out_dir)
    print("Best overall by val_acc:", best_overall)

    best_seed = best_overall["seed"]
    best_init = best_overall["init_type"]
    best_lr = best_overall["lr"]
    best_mom = best_overall["momentum"]

    labeled10_idx = Labeled_10per(y, labeled_idx, seed=best_seed)
    X_train = X_t[labeled10_idx]
    y_train = y_t[labeled10_idx]

    best_net = MLP(hidden_dims=(256, 128), init_type=best_init)

    best_net, best_history = train_supervised(
        best_net,
        X_train, y_train,
        X_val, y_val,
        lr=best_lr,
        momentum=best_mom,
        batch_size=batch_size,
        max_epochs=max_epochs,
        early_stop_window=early_stop_window,
        seed=best_seed,
        device=device,
    )

    best_tag = f"BEST_seed{best_seed}_init{best_init}_lr{best_lr}_mom{best_mom}"
    plot_curves(out_dir / best_tag, best_history, title=best_tag)

if __name__ == "__main__":
    main()
