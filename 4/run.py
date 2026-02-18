from pathlib import Path
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import torch

sys.path.append("1")
from main import load, minmax  

from model import MLP
from train import train_semi_supervised_consistency, evaluate


def plot_curves(out_path, history, title):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history["val_loss"]) + 1))

    plt.figure()
    if "train_total_loss" in history:
        plt.plot(epochs, history["train_total_loss"], label="train_total_loss")
    if "train_sup_loss" in history:
        plt.plot(epochs, history["train_sup_loss"], label="train_sup_loss")
    if "train_cons_loss" in history:
        plt.plot(epochs, history["train_cons_loss"], label="train_cons_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title + " (Loss)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path.with_suffix(".loss.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title + " (Validation Accuracy)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path.with_suffix(".acc.png"))
    plt.close()

    if "weight_l2" in history:
        plt.figure()
        plt.plot(epochs, history["weight_l2"], label="weight_l2")
        plt.xlabel("Epoch")
        plt.ylabel("L2 norm")
        plt.title(title + " (Weight magnitude)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path.with_suffix(".wL2.png"))
        plt.close()

    if "lambda_t" in history:
        plt.figure()
        plt.plot(epochs, history["lambda_t"], label="lambda_t")
        plt.xlabel("Epoch")
        plt.ylabel("Lambda")
        plt.title(title + " (Consistency weight schedule)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path.with_suffix(".lambda.png"))
        plt.close()


def Labeled_10per(y, labeled_idx_20, seed):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    labeled_idx_20 = np.asarray(labeled_idx_20)

    parts = []
    classes = np.unique(y[labeled_idx_20])

    for c in classes:
        idx_c = labeled_idx_20[y[labeled_idx_20] == c].copy()
        rng.shuffle(idx_c)
        n_pick = int(round(0.5 * len(idx_c)))  # half of 20% = 10%
        parts.append(idx_c[:n_pick])

    labeled10_idx = np.concatenate(parts)
    rng.shuffle(labeled10_idx)
    return labeled10_idx


def is_better(result, best):
    if best is None:
        return True
    if result["val_acc"] > best["val_acc"]:
        return True
    if result["val_acc"] == best["val_acc"] and result["val_loss"] < best["val_loss"]:
        return True
    return False


def main():
    # Base hyperparams
    lr = 0.01
    momentum = 0.9
    batch_size_l = 128
    batch_size_u = 256
    max_epochs = 50
    early_stop_window = 10
    init_type = "he"
    dropout_p = 0.25
    weight_decay_lambda = 1e-4 

    seeds = [1, 123, 12345]

    # SSL sweep params
    lambda_max_list = [0.25, 0.5, 1.0]
    warmup_epochs_list = [5, 10]
    max_shift_list = [2]
    noise_std_list = [0.05, 0.15]

    # Variants: SSL-only vs Full Pipeline
    variants = [
        {"name": "SSL_ONLY", "dropout_p": 0.0, "weight_decay_lambda": 0.0},
        {"name": "FULL",     "dropout_p": 0.25, "weight_decay_lambda": 1e-4},
    ]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Part 1 splits
    splits = np.load("results/1/result.npz", allow_pickle=False)
    val_idx = splits["val_idx"]
    test_idx = splits["test_idx"]
    labeled_idx_20 = splits["labeled_idx"]
    unlabeled_idx = splits["unlabeled_idx"]

    # Load and preprocess dataset
    X, y = load()
    X = minmax(X)
    X_flat = X.reshape(X.shape[0], -1).astype(np.float32)

    X_t = torch.from_numpy(X_flat)
    y_t = torch.from_numpy(y.astype(np.int64))

    # Validation and test set
    X_val = X_t[val_idx]
    y_val = y_t[val_idx]
    X_test = X_t[test_idx]
    y_test = y_t[test_idx]

    out_dir = Path("results/4")
    out_dir.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        vname = variant["name"]
        dropout_p = float(variant["dropout_p"])
        weight_decay_lambda = float(variant["weight_decay_lambda"])

        print(f"\n===== Running Variant: {vname} (dropout={dropout_p}, wd={weight_decay_lambda}) =====")

        all_results = []
        best_overall = None

        for seed in seeds:
            labeled10_idx = Labeled_10per(y, labeled_idx_20, seed=seed)
            X_l = X_t[labeled10_idx]
            y_l = y_t[labeled10_idx]
            X_u = X_t[unlabeled_idx]

            for lambda_max in lambda_max_list:
                for warmup_epochs in warmup_epochs_list:
                    for max_shift in max_shift_list:
                        for noise_std in noise_std_list:

                            net = MLP(hidden_dims=(256, 128), init_type=init_type, dropout_p=dropout_p)

                            # IMPORTANT: pass weight_decay_lambda into SSL trainer
                            net, history = train_semi_supervised_consistency(
                                net,
                                X_l, y_l,
                                X_u,
                                X_val, y_val,
                                lr=lr,
                                momentum=momentum,
                                batch_size_l=batch_size_l,
                                batch_size_u=batch_size_u,
                                max_epochs=max_epochs,
                                early_stop_window=early_stop_window,
                                seed=seed,
                                device=device,
                                lambda_max=lambda_max,
                                warmup_epochs=warmup_epochs,
                                max_shift=max_shift,
                                noise_std=noise_std,
                                weight_decay_lambda=weight_decay_lambda,
                            )

                            val_loss, val_acc = evaluate(net, X_val, y_val, device=device)
                            test_loss, test_acc = evaluate(net, X_test, y_test, device=device)

                            result = {
                                "variant": vname,
                                "seed": seed,
                                "init_type": init_type,
                                "preprocessing": "minmax",
                                "lr": lr,
                                "momentum": momentum,
                                "batch_size_l": batch_size_l,
                                "batch_size_u": batch_size_u,
                                "max_epochs": max_epochs,
                                "early_stop_window": early_stop_window,
                                "dropout_p": dropout_p,
                                "weight_decay_lambda": weight_decay_lambda,
                                "train_labeled_size": int(len(labeled10_idx)),
                                "train_unlabeled_size": int(len(unlabeled_idx)),
                                "lambda_max": float(lambda_max),
                                "warmup_epochs": int(warmup_epochs),
                                "max_shift": int(max_shift),
                                "noise_std": float(noise_std),
                                "epochs_ran": int(history["epochs"]),
                                "early_stopped": bool(history["early_stopped"]),
                                "training_time": float(history["time_sec"]),
                                "val_loss": float(val_loss),
                                "val_acc": float(val_acc),
                                "test_loss": float(test_loss),
                                "test_acc": float(test_acc),
                            }
                            all_results.append(result)

                            if is_better(result, best_overall):
                                best_overall = result

                            tag = f"{vname}_seed{seed}_lam{lambda_max}_wu{warmup_epochs}_shift{max_shift}_noise{noise_std}"
                            print(tag, f"val_acc={val_acc:.4f}", f"test_acc={test_acc:.4f}")

        # Calculate total training time for this variant
        total_training_time = sum(r["training_time"] for r in all_results)
        print(f"\nStage 4 {vname} - Total training time: {total_training_time:.2f} seconds ({total_training_time/60:.2f} minutes)")
        print(f"Number of runs: {len(all_results)}")
        print(f"Average time per run: {total_training_time/len(all_results):.2f} seconds")

        # Save sweep outputs per variant
        with open(out_dir / f"stage4_results_{vname}.json", "w") as f:
            json.dump(all_results, f, indent=2)

        with open(out_dir / f"stage4_best_{vname}.json", "w") as f:
            json.dump(best_overall, f, indent=2)

        print(f"\nSaved Stage 4 {vname} results to:", out_dir)
        print(f"Best {vname} config:", best_overall)

        # Prints Results
        best_seed = int(best_overall["seed"])
        best_lambda_max = float(best_overall["lambda_max"])
        best_warmup = int(best_overall["warmup_epochs"])
        best_shift = int(best_overall["max_shift"])
        best_noise = float(best_overall["noise_std"])

        labeled10_idx = Labeled_10per(y, labeled_idx_20, seed=best_seed)
        X_l = X_t[labeled10_idx]
        y_l = y_t[labeled10_idx]
        X_u = X_t[unlabeled_idx]

        best_net = MLP(hidden_dims=(256, 128), init_type=init_type, dropout_p=dropout_p)

        best_net, best_history = train_semi_supervised_consistency(
            best_net,
            X_l, y_l,
            X_u,
            X_val, y_val,
            lr=lr,
            momentum=momentum,
            batch_size_l=batch_size_l,
            batch_size_u=batch_size_u,
            max_epochs=max_epochs,
            early_stop_window=early_stop_window,
            seed=best_seed,
            device=device,
            lambda_max=best_lambda_max,
            warmup_epochs=best_warmup,
            max_shift=best_shift,
            noise_std=best_noise,
            weight_decay_lambda=weight_decay_lambda,
        )

        best_tag = f"BEST_{vname}_seed{best_seed}_drop{dropout_p}_wd{weight_decay_lambda}_lam{best_lambda_max}_wu{best_warmup}"
        plot_curves(out_dir / best_tag, best_history, title=best_tag)


if __name__ == "__main__":
    main()
