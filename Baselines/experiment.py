"""BCSE441L Review 1. Fit three baselines, score validation only and save the first seed for a live demo."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import average_precision_score, confusion_matrix
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR.parent / "data" / "creditcard.zip"
SEEDS = [11, 22, 33, 44, 55]
BASE_COST = 5
COSTS = [1, BASE_COST, 10]
RATIO = 0.10  # after resampling the training set there is 1 fraud per 10 genuine rows
BASELINES = ["Plain", "Under", "Over"]
PARAMS = dict(n_estimators=100, max_depth=4, learning_rate=0.10, tree_method="hist",
              subsample=0.8, colsample_bytree=0.8, n_jobs=2, eval_metric="logloss")
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXPECTED_SHA = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def split_by_time(frame):
    """Use Time to order events, keep entire seconds together, never train on later data."""
    d = frame.sort_values("Time", kind="stable")
    a, b = d.Time.iloc[[int(len(d) * .60), int(len(d) * .80)]]
    return d[d.Time < a], d[(d.Time >= a) & (d.Time < b)], d[d.Time >= b]


def fit_model(name, train, seed):
    X, y = train[FEATURES], train.Class
    if name == "Under":
        X, y = RandomUnderSampler(sampling_strategy=RATIO, random_state=seed).fit_resample(X, y)
    elif name == "Over":
        X, y = RandomOverSampler(sampling_strategy=RATIO, random_state=seed).fit_resample(X, y)
    elif name != "Plain":
        raise ValueError(name)
    return XGBClassifier(random_state=seed, **PARAMS).fit(X, y)


def choose_threshold(y, amount, score, cost):
    """Maximise validation savings. Include no alerts, keep ties intact, prefer fewer flags."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    # Work in hundredths of an amount unit to avoid rounding errors.
    gain = np.where(y == 1, np.rint(amount * 100), -round(cost * 100)).astype("int64")
    total_gain = gain[order].cumsum()
    ends = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
    best = ends[total_gain[ends].argmax()]
    return float(s[best]) if total_gain[best] > 0 else 2.0  # scores are in [0,1]


def measure(y, amount, score, threshold, cost):
    flag = score >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, flag, labels=[0, 1]).ravel())
    all_fraud = round(float(amount[y == 1].sum()), 2)
    missed = round(float(amount[(y == 1) & ~flag].sum()), 2)
    total_cost = round(missed + fp * cost, 2)
    saved = round(all_fraud - total_cost, 2)
    return dict(threshold=threshold, TP=tp, FP=fp, FN=fn, TN=tn, alerts=tp+fp,
                precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                F1=2*tp/max(1, 2*tp+fp+fn), AP=average_precision_score(y, score),
                accuracy=(tp+tn)/len(y), no_alert_loss=all_fraud,
                missed_amount=missed, false_alarm_cost=fp*cost, total_cost=total_cost,
                saved=saved, saved_pct=100*saved/all_fraud if all_fraud else np.nan)


def explore(dev, out):
    """Plot only the training rows used by this experiment."""
    counts = dev.Class.value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    bars = axes[0].bar(["Genuine", "Fraud"], counts, color=["#155873", "#c34621"])
    axes[0].set(yscale="log", ylim=(1, counts.max()*4), title="Transactions (log scale)")
    axes[0].bar_label(bars, padding=3)
    for label, color, title in [(0, "#155873", "Genuine"), (1, "#c34621", "Fraud")]:
        amounts = np.sort(dev.loc[dev.Class == label, "Amount"].to_numpy())
        axes[1].step(amounts, np.arange(1, len(amounts)+1)/len(amounts),
                     where="post", color=color, label=title)
    axes[1].set(xscale="symlog", title="Transaction amounts by class",
                xlabel="Amount (linear to 2, then log)", ylabel="Fraction at or below amount")
    axes[1].legend()
    fig.suptitle("Training data only")
    fig.savefig(out / "training_eda.png", dpi=170)
    plt.close(fig)
    dev.groupby("Class").Amount.describe().to_csv(out / "training_amounts.csv")


def save_results(results, out):
    df = pd.DataFrame(results)
    df.to_csv(out / "runs.csv", index=False)
    variables = [c for c in df if c not in ["method", "seed", "fp_cost", "threshold"]]
    summary = df.groupby(["fp_cost", "method"], sort=False)[variables].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary.to_csv(out / "summary.csv", float_format="%.6f")
    table = summary.loc[BASE_COST]
    print("\nFalse alarm cost =", BASE_COST, " | standard deviation across seeds")
    print(table[["saved_mean", "saved_std", "F1_mean", "FP_mean", "missed_amount_mean"]].round(3))
    fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
    for method, group in summary.reset_index().groupby("method", sort=False):
        ax.errorbar(group.fp_cost, group.saved_mean, yerr=group.saved_std, marker="o",
                    capsize=4, label=method)
    ax.set(xticks=COSTS, xlabel="Assumed cost per false alarm (amount units)",
           ylabel="Mean savings (amount units)",
           title="Validation savings relative to no alerts (mean ± 1 SD)")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.savefig(out / "savings.png", dpi=170)
    plt.close(fig)


def load_data(path):
    """Check the original CSV bytes whether the input is compressed or extracted."""
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive, archive.open("creditcard.csv") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
    else:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != EXPECTED_SHA:
        raise ValueError("The file differs from the ULB release used in this study.")
    return pd.read_csv(path)


def run(path, out):
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(path)
    if set(data.columns) != set(FEATURES + ["Class", "Time"]):
        raise ValueError("Use the original ULB creditcard.csv with 31 columns.")
    if data.isna().any().any() or not np.isfinite(data.values).all() or (data.Amount < 0).any():
        raise ValueError("Check missing, infinite or negative amount values before modelling.")
    train, valid, test = split_by_time(data)
    for part in (train, valid):
        if set(part.Class.unique()) != {0, 1}:
            raise ValueError("Each time period must contain both classes.")
    manifest = pd.Series(index=data.index, dtype="object", name="partition")
    for name, part in zip(("train", "validation", "test"), (train, valid, test)):
        manifest.loc[part.index] = name
    manifest.to_csv(out / "splits.csv.gz", index_label="csv_row_zero_based")
    config = dict(source="https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
                  sha256=EXPECTED_SHA, rows=len(data), columns=len(data.columns),
                  duplicate_rows_after_first=int(data.duplicated().sum()), missing=0,
                  rows_in_split=[len(t) for t in (train, valid, test)],
                  first_validation_second=int(valid.Time.min()), first_test_second=int(test.Time.min()),
                  features=FEATURES, seeds=SEEDS, parameters=PARAMS, ratio=RATIO,
                  base_cost=BASE_COST, false_alarm_costs=COSTS, stage="review1")
    (out / "settings.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    explore(train, out)
    (out / "models").mkdir(exist_ok=True)
    # The EDA table makes it easy to compare the number and total value of frauds.
    fraud = train.loc[train.Class == 1, "Amount"].sort_values(ascending=False)
    part = pd.cut(fraud, [-1, 10, 100, 500, np.inf],
                  labels=["0 to 10", "Over 10 to 100", "Over 100 to 500", "Over 500"])
    bands = fraud.groupby(part, observed=False).agg(["count", "sum"])
    bands["count_pct"] = bands["count"] * 100 / len(fraud)
    bands["value_pct"] = bands["sum"] * 100 / fraud.sum()
    bands.to_csv(out / "fraud_bands.csv", float_format="%.5f")
    print("Training data | fraud count and amount by band")
    print(bands.round(2))
    print("Largest 10 percent of training frauds account for",
          round(fraud.head(int(len(fraud)*.1)).sum()*100/fraud.sum(), 2), "percent of fraud value")
    print("Validation only. The same period selects and describes each threshold.")
    results = []
    for seed in SEEDS:
        for name in BASELINES:
            print("Fitting", name, "with seed", seed, flush=True)
            model = fit_model(name, train, seed)
            val_scores = model.predict_proba(valid[FEATURES])[:, 1]
            if seed == SEEDS[0]:
                model.save_model(out / "models" / f"{name}.json")
            # Cost is a scenario. Each method uses the same threshold selection rule.
            labels, amounts = valid.Class.to_numpy(), valid.Amount.to_numpy()
            for c in COSTS:
                threshold = choose_threshold(labels, amounts, val_scores, c)
                row = measure(labels, amounts, val_scores, threshold, c)
                results.append(dict(method=name, seed=seed, fp_cost=c, **row))
    save_results(results, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--out", type=Path, default=Path("rerun"))
    args = parser.parse_args()
    run(args.data, args.out)
