"""Paired exact-vs-fuzzy company-group CV for the fixed char_wb LinearSVC."""
from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from company_grouping import group_company_names, normalize_company_key

BASE = Path(__file__).resolve().parent.parent
CSV = BASE / "outputs" / "sroie_train_lines_v1.csv"
LABELS = ["company", "date", "address", "total", "otro"]


def load_data():
    frame = pd.read_csv(CSV)
    frame = frame.loc[~frame["ignored"].astype(bool)].copy().reset_index(drop=True)
    frame["text"] = frame["text"].fillna("").astype(str)
    frame["exact_group"] = frame["company_group"].map(normalize_company_key)

    unique_names = sorted(frame["exact_group"].unique())
    fuzzy_clusters = group_company_names(unique_names, threshold=.9, method="components")
    fuzzy_map = {name: group_id
                 for group_id, names in enumerate(fuzzy_clusters)
                 for name in names}
    frame["fuzzy_group"] = frame["exact_group"].map(fuzzy_map)
    return frame


def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))),
        ("clf", LinearSVC(C=1.0, max_iter=5000)),
    ])


def benchmark_one_fold(frame, seed=2026):
    X, y = frame["text"], frame["label"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    timings = {}
    scores = {}
    for name, group_column in (("exact", "exact_group"), ("fuzzy", "fuzzy_group")):
        groups = frame[group_column]
        train_idx, valid_idx = next(splitter.split(X, y, groups))
        model = make_model()
        start = time.perf_counter()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict(X.iloc[valid_idx])
        timings[name] = time.perf_counter() - start
        scores[name] = f1_score(y.iloc[valid_idx], pred, labels=LABELS,
                                average="macro", zero_division=0)
    return scores, timings


def evaluate(frame, seeds):
    X, y = frame["text"], frame["label"]
    records = []
    for seed in seeds:
        per_variant = {}
        for name, group_column in (("exact", "exact_group"), ("fuzzy", "fuzzy_group")):
            splitter = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                            random_state=int(seed))
            groups = frame[group_column]
            fold_f1 = []
            for train_idx, valid_idx in splitter.split(X, y, groups):
                model = make_model()
                model.fit(X.iloc[train_idx], y.iloc[train_idx])
                pred = model.predict(X.iloc[valid_idx])
                fold_f1.append(f1_score(y.iloc[valid_idx], pred, labels=LABELS,
                                        average="macro", zero_division=0))
            per_variant[name] = float(np.mean(fold_f1))
        records.append({"seed": int(seed), "exact_macro_f1": per_variant["exact"],
                        "fuzzy_macro_f1": per_variant["fuzzy"],
                        "delta_fuzzy_minus_exact": per_variant["fuzzy"] - per_variant["exact"]})
        print("SEED_RESULT", records[-1], flush=True)
    result = pd.DataFrame(records)
    result.to_csv(BASE / "outputs" / "fuzzy_group_cv_seed_results.csv", index=False)
    delta = result["delta_fuzzy_minus_exact"].to_numpy()
    mean = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(len(delta))) if len(delta) > 1 else float("nan")
    margin = float(t.ppf(.975, len(delta) - 1) * se) if len(delta) > 1 else float("nan")
    print("PAIRED_SUMMARY", {
        "seeds": len(delta), "exact_mean": float(result.exact_macro_f1.mean()),
        "fuzzy_mean": float(result.fuzzy_macro_f1.mean()), "delta_mean": mean,
        "delta_ci95_t": (mean - margin, mean + margin),
        "delta_sd": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--seeds", type=int, default=0)
    parser.add_argument("--seed-start", type=int, default=2026)
    args = parser.parse_args()
    frame = load_data()
    print("DATA", {"rows": len(frame), "exact_groups": frame.exact_group.nunique(),
                    "fuzzy_groups": frame.fuzzy_group.nunique()})
    if args.benchmark:
        scores, timings = benchmark_one_fold(frame)
        print("ONE_FOLD", {"scores": scores, "seconds": timings,
                           "seconds_per_seed_both_5folds": 5 * sum(timings.values())})
    if args.seeds:
        evaluate(frame, range(args.seed_start, args.seed_start + args.seeds))


if __name__ == "__main__":
    main()
