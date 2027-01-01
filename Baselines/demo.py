"""Compare validation results or run the three fitted XGBoost models again."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
METHODS = {"Plain": "Original", "Under": "Undersampling", "Over": "Oversampling"}


def predict(rows, results, data, cost):
    """Score seed 11 at each model's saved threshold and check against runs.csv."""
    from experiment import DATA_FILE, FEATURES, load_data, measure, split_by_time
    from xgboost import XGBClassifier

    _, valid, _ = split_by_time(load_data(data or DATA_FILE))
    actual = {}
    for row in rows:
        if int(row["seed"]) != 11:
            continue
        name = row["method"]
        model = XGBClassifier(n_jobs=2)
        model.load_model(results / "models" / f"{name}.json")
        scores = model.predict_proba(valid[FEATURES])[:, 1]
        metrics = measure(valid.Class.to_numpy(), valid.Amount.to_numpy(),
                          scores, float(row["threshold"]), cost)
        for key in ("TP", "FP", "FN", "TN", "missed_amount", "saved"):
            if abs(float(row[key]) - metrics[key]) > 0.00001:
                raise ValueError(f"{name} differs from the saved result for {key}.")
        actual[name] = metrics
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost", type=int, default=5, choices=[1, 5, 10])
    parser.add_argument("--live", action="store_true", help="Score the validation rows again.")
    parser.add_argument("--data", type=Path, help="Optional path to the original CSV or ZIP.")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    with (args.results / "runs.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if int(r["fp_cost"]) == args.cost]
    if args.live:
        selected = predict(rows, args.results, args.data, args.cost)
        print("Seed 11. Live predictions matched the saved results.")
    else:
        selected = {r["method"]: r for r in rows if int(r["seed"]) == 11}
        print("Seed 11. Calculation from saved results.")

    print("Savings = fraud value - missed value - false alarms x cost")
    for method, label in METHODS.items():
        r = selected[method]
        total = float(r["no_alert_loss"])
        missed = float(r["missed_amount"])
        fp, tp, fn = int(r["FP"]), int(r["TP"]), int(r["FN"])
        saved = total - missed - fp * args.cost
        if abs(saved - float(r["saved"])) >= 0.005:
            raise ValueError(f"Check the savings calculation for {method}.")
        print(f"{label:14} {total:,.2f} - {missed:8,.2f} - {fp:4} x {args.cost}"
              f" = {saved:9,.2f}    Frauds caught: {tp}/{tp + fn}")

    print("\nFive saved runs on the same validation period")
    print("Training data     Mean F1    Mean savings +/- sample SD")
    for method, label in METHODS.items():
        group = [r for r in rows if r["method"] == method]
        values = [float(r["saved"]) for r in group]
        f1 = mean(float(r["F1"]) for r in group)
        print(f"{label:14} {f1:11.4f}   {mean(values):11,.2f} +/- {stdev(values):7,.2f}")


if __name__ == "__main__":
    main()
