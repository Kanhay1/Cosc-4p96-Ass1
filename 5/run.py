from pathlib import Path
import json
import numpy as np

# Helpers
def load_json(path: Path):
    with open(path, "r") as f:
        return json.load(f)

def mean_std(values):
    values = np.asarray(values, dtype=np.float64)
    mu = float(values.mean())
    sigma = float(values.std(ddof=0))  # population std
    return mu, sigma

def filter_runs(runs, required_fields: dict):
    kept = []
    for r in runs:
        ok = True
        for k, v in required_fields.items():
            if k not in r or r[k] != v:
                ok = False
                break
        if ok:
            kept.append(r)
    return kept

def summarize(runs):
    accs = [float(r["test_acc"]) for r in runs]
    if len(accs) == 0:
        return {"mu": None, "sigma": None, "n": 0}
    mu, sigma = mean_std(accs)
    return {"mu": mu, "sigma": sigma, "n": len(accs)}

def fmt_mu_sigma(mu, sigma):
    if mu is None:
        return "N/A"
    return f"{mu:.4f} ± {sigma:.4f}"

def fmt_improve(mu_base, mu_new):
    if mu_base is None or mu_new is None:
        return "N/A"
    imp = (mu_new - mu_base) * 100.0
    sign = "+" if imp >= 0 else ""
    return f"{sign}{imp:.2f}%"


def main():
    out_dir = Path("results/5")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load stage result files
    stage2_path = Path("results/2/stage2_results.json")
    stage3_path = Path("results/3/stage3_results.json")

    # stage4 has TWO result files
    stage4_ssl_path = Path("results/4/stage4_results_SSL_ONLY.json")
    stage4_full_path = Path("results/4/stage4_results_FULL.json")

    for p in [stage2_path, stage3_path, stage4_ssl_path, stage4_full_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")

    stage2 = load_json(stage2_path)
    stage3 = load_json(stage3_path)
    stage4_ssl = load_json(stage4_ssl_path)
    stage4_full = load_json(stage4_full_path)

    # Baseline (Stage 2): uniform init (still 10% labeled)
    baseline_filter = {"init_type": "uniform"}

    # Better Initialization (Stage 2)
    better_init_filter = {"init_type": "he"}

    # Regularization Technique 1 (Stage 3): L2 only (no dropout)
    reg1_filter = {"lambda": 1e-5, "dropout_p": 0.0, "init_type": "he"}

    # Regularization Technique 2 (Stage 3): Dropout only (no L2)
    reg2_filter = {"lambda": 0.0, "dropout_p": 0.25, "init_type": "he"}

    # SSL_ONLY (Stage 4): 
    ssl_filter = {
        "lambda_max": 0.25,
        "warmup_epochs": 5,
        "max_shift": 2,
        "noise_std": 0.05,
    }

    # FULL PIPELINE (Stage 4): 
    full_filter = {
        "lambda_max": 0.25,
        "warmup_epochs": 5,
        "max_shift": 2,
        "noise_std": 0.05,
    }

    baseline_runs = filter_runs(stage2, baseline_filter)
    better_init_runs = filter_runs(stage2, better_init_filter)

    reg1_runs = filter_runs(stage3, reg1_filter)
    reg2_runs = filter_runs(stage3, reg2_filter)

    ssl_runs = filter_runs(stage4_ssl, ssl_filter)
    full_runs = filter_runs(stage4_full, full_filter)

    baseline_sum = summarize(baseline_runs)
    better_init_sum = summarize(better_init_runs)
    reg1_sum = summarize(reg1_runs)
    reg2_sum = summarize(reg2_runs)
    ssl_sum = summarize(ssl_runs)
    full_sum = summarize(full_runs)

    mu_base = baseline_sum["mu"]

    preproc_filter = {"preprocessing": "minmax"} 
    preproc_runs = filter_runs(stage2, preproc_filter)
    preproc_sum = summarize(preproc_runs)
    
    rows = [
        {
            "Configuration": "Baseline (10% labeled)",
            "Test Accuracy (mu ± sigma)": fmt_mu_sigma(baseline_sum["mu"], baseline_sum["sigma"]),
            "Improvement": "—",
            "n_runs": baseline_sum["n"],
            "filter": baseline_filter,
        },
        {
            "Configuration": "+ Preprocessing (MinMax)",
            "Test Accuracy (mu ± sigma)": fmt_mu_sigma(preproc_sum["mu"], preproc_sum["sigma"]),
            "Improvement": fmt_improve(mu_base, preproc_sum["mu"]),
            "n_runs": preproc_sum["n"],
            "filter": preproc_filter,
        },
        {
            "Configuration": "+ Better Initialization",
            "Test Accuracy (mu ± sigma)": fmt_mu_sigma(better_init_sum["mu"], better_init_sum["sigma"]),
            "Improvement": fmt_improve(mu_base, better_init_sum["mu"]),
            "n_runs": better_init_sum["n"],
            "filter": better_init_filter,
        },
        {
            "Configuration": "+ Regularization Technique 1 (L2)",
            "Test Accuracy (mu ± sigma)": fmt_mu_sigma(reg1_sum["mu"], reg1_sum["sigma"]),
            "Improvement": fmt_improve(mu_base, reg1_sum["mu"]),
            "n_runs": reg1_sum["n"],
            "filter": reg1_filter,
        },
        {
            "Configuration": "+ Regularization Technique 2 (Dropout)",
            "Test Accuracy (mu ± sigma)": fmt_mu_sigma(reg2_sum["mu"], reg2_sum["sigma"]),
            "Improvement": fmt_improve(mu_base, reg2_sum["mu"]),
            "n_runs": reg2_sum["n"],
            "filter": reg2_filter,
        },
        {
            "Configuration": "+ Semi-Supervised Learning",
            "Test Accuracy (mu ± sigma)": fmt_mu_sigma(ssl_sum["mu"], ssl_sum["sigma"]),
            "Improvement": fmt_improve(mu_base, ssl_sum["mu"]),
            "n_runs": ssl_sum["n"],
            "filter": ssl_filter,
            "source": str(stage4_ssl_path),
        },
        {
            "Configuration": "Full Pipeline",
            "Test Accuracy (mu ± sigma)": fmt_mu_sigma(full_sum["mu"], full_sum["sigma"]),
            "Improvement": fmt_improve(mu_base, full_sum["mu"]),
            "n_runs": full_sum["n"],
            "filter": full_filter,
            "source": str(stage4_full_path),
        },
    ]

    # Save JSON output (same folder 5)
    out_json = out_dir / "stage5_ablation.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "rows": rows,
                "notes": "If any row shows n=0 or N/A, the filter didn't match any runs. Edit the filters in results/5/run.py.",
            },
            f,
            indent=2,
        )

    # Print table
    print("\n=== Stage 5: Component Contribution Table ===\n")
    print(f"{'Configuration':45s} | {'Test Accuracy (mu ± sigma)':25s} | {'Improvement':12s}| ")
    print("-" * 90)
    for r in rows:
        print(
            f"{r['Configuration'][:45]:45s} | "
            f"{r['Test Accuracy (mu ± sigma)'][:25]:25s} | "
            f"{r['Improvement'][:12]:12s} | "
        )

    print(f"\nSaved table JSON to: {out_json}\n")
    print("If any row shows n=0 or N/A, your filter didn't match any runs. Update the filters.\n")


if __name__ == "__main__":
    main()
