"""Train and replay a daily queue for orders likely to miss their promise date."""

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
CATEGORICAL = ["customer_state", "seller_state"]
HISTORY = ["seller_history_count", "seller_history_late_rate"]
FEATURES = [
    "item_count", "seller_count", "price", "freight", "same_state",
    "promised_days", "approval_hours", "weekday", *HISTORY, *CATEGORICAL,
]
FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
}


def features(data: Path) -> pd.DataFrame:
    with duckdb.connect() as conn:
        for table, filename in FILES.items():
            conn.register(table, conn.read_csv(str(data / filename)))
        df = conn.sql((ROOT / "features.sql").read_text()).df()
    assert df.order_id.is_unique
    known = df.seller_history_as_of.notna()
    assert df.loc[known, "seller_history_as_of"].le(df.loc[known, "approval_day"]).all()
    assert df.late.isin([0, 1]).all()
    return df


def split(data: pd.DataFrame):
    a, b, end = map(pd.Timestamp, ["2018-03-01", "2018-06-01", "2018-08-01"])
    train = data[(data.approval_day < a) & (data.label_day < a)].copy()
    val = data[data.approval_day.between(a, b, inclusive="left") & (data.label_day < b)].copy()
    test = data[data.approval_day.between(b, end, inclusive="left")].copy()
    assert train.label_day.max() < val.approval_day.min()
    assert val.label_day.max() < test.approval_day.min()
    return train, val, test


def daily_queue(data, scores, slots):
    ranked = data[["approval_day", "order_id", "late"]].assign(score=scores)
    ranked = ranked.sort_values(["approval_day", "score", "order_id"], ascending=[True, False, True])
    return ranked.groupby("approval_day", sort=False).head(slots)


def metrics(data, scores, slots):
    picked = daily_queue(data, scores, slots)
    caught = int(picked.late.sum())
    return {
        "ap": float(average_precision_score(data.late, scores)),
        "roc_auc": float(roc_auc_score(data.late, scores)),
        "picked": len(picked), "late_caught": caught,
        "queue_precision": caught / len(picked), "queue_recall": caught / int(data.late.sum()),
    }


def fit_scores(train, val, test, kind, cols):
    numeric = [c for c in cols if c not in CATEGORICAL]
    linear = kind == "logistic"
    transform = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        (StandardScaler() if linear else "passthrough", numeric),
    )
    classifiers = {
        "logistic": LogisticRegression(max_iter=500, C=1.0),
        "forest": RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=12,
                                         n_jobs=4, random_state=42),
        "boosting": HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                                   early_stopping=False, random_state=42),
    }
    classifier = classifiers[kind]
    model = make_pipeline(transform, classifier).fit(train[cols], train.late)
    return tuple(model.predict_proba(frame[cols])[:, 1] for frame in (val, test))


def run(data_dir, out, slots):
    if slots < 1:
        raise ValueError("--slots must be positive")
    train, val, test = split(features(data_dir))
    candidates = {
        "shortest_promise": (-val.promised_days.to_numpy(), -test.promised_days.to_numpy()),
        "seller_history": (val.seller_history_late_rate.to_numpy(), test.seller_history_late_rate.to_numpy()),
        "logistic": fit_scores(train, val, test, "logistic", FEATURES),
        "forest": fit_scores(train, val, test, "forest", FEATURES),
        "boosting": fit_scores(train, val, test, "boosting", FEATURES),
        "boosting_no_history": fit_scores(train, val, test, "boosting",
                                         [c for c in FEATURES if c not in HISTORY]),
    }
    validation = {name: metrics(val, scores[0], slots) for name, scores in candidates.items()}
    winner = max(validation, key=lambda n: (validation[n]["late_caught"], validation[n]["ap"]))
    comparison = {name: metrics(test, scores[1], slots) for name, scores in candidates.items()}
    sensitivity = {}
    for budget in sorted({5, slots, 20}):
        picks = daily_queue(test, candidates[winner][1], budget)
        sensitivity[budget] = {
            "late_caught": int(picks.late.sum()),
            "queue_precision": float(picks.late.mean()),
            "queue_recall": float(picks.late.sum() / test.late.sum()),
        }
    queue = daily_queue(test, candidates[winner][1], slots)
    assert queue.groupby("approval_day").size().max() <= slots
    errors = test[["late", "seller_history_count"]].assign(score=candidates[winner][1])
    groups = {}
    for name, group in [("cold_seller", errors[errors.seller_history_count.eq(0)]),
                        ("known_seller", errors[errors.seller_history_count.gt(0)])]:
        if group.late.nunique() == 2:
            groups[name] = {"n": len(group), "late_rate": float(group.late.mean()),
                            "ap": float(average_precision_score(group.late, group.score))}
    report = {
        "slots_per_day": slots, "selected_on_validation": winner,
        "splits": {n: {"rows": len(x), "late": int(x.late.sum()), "days": x.approval_day.nunique()}
                   for n, x in [("train", train), ("validation", val), ("test", test)]},
        "validation": validation, "test": comparison, "test_segments": groups,
        "test_budget_sensitivity": sensitivity,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--slots", type=int, default=10)
    args = parser.parse_args()
    run(args.data, args.out, args.slots)
