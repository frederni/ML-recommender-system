"""Evaluate H&M popularity recommenders on consecutive future purchase weeks."""

import argparse
from pathlib import Path

import pandas as pd

from utils.metrics import apk


WEEK = pd.Timedelta(days=7)
SAMPLE = Path(__file__).resolve().parent / "dataset_sample"


def _popular(counts):
    # Counts are indexed in article-ID order, which breaks ties consistently.
    return counts.sort_values(ascending=False, kind="stable").index.tolist()


def evaluate_week(transactions, articles, cutoff, lookback_days=28, k=12):
    """Use purchases strictly before cutoff to rank articles for [cutoff, cutoff + 7d)."""
    if lookback_days < 1 or k < 1:
        raise ValueError("lookback_days and k must be positive")
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + WEEK
    dates = pd.to_datetime(transactions["t_dat"])
    prior = dates < cutoff
    recent = transactions.loc[prior & (dates >= cutoff - pd.Timedelta(days=lookback_days))]
    truth = transactions.loc[(dates >= cutoff) & (dates < end), ["customer_id", "article_id"]]
    truth = truth.drop_duplicates()
    history_counts = transactions.loc[prior, "article_id"].value_counts(sort=False).sort_index()
    recent_counts = recent.groupby("article_id").size()
    coverage = truth["article_id"].isin(history_counts.index).mean()
    all_history = _popular(history_counts)[:k]
    recent_global = list(dict.fromkeys(_popular(recent_counts)[:k] + all_history))[:k]

    groups = articles.set_index("article_id")["index_group_no"]
    category_counts = recent_counts.rename("purchases").reset_index()
    category_counts["group"] = category_counts["article_id"].map(groups)
    category_lists = {}
    for group, rows in category_counts.groupby("group"):
        top = _popular(rows.set_index("article_id")["purchases"])[:k]
        category_lists[group] = list(dict.fromkeys(top + recent_global))[:k]

    relevant = truth.groupby("customer_id", sort=False)["article_id"].agg(list)
    preferences = recent.loc[recent["customer_id"].isin(relevant.index), ["customer_id", "article_id"]]
    preferences = preferences.assign(group=preferences["article_id"].map(groups))
    group_counts = preferences.groupby(["customer_id", "group"]).size()
    # Stable sorting preserves category order for customers with tied counts.
    favorites = (group_counts.sort_values(ascending=False, kind="stable")
                 .reset_index().drop_duplicates("customer_id").set_index("customer_id")["group"])

    scores = [0.0, 0.0, 0.0]
    for customer, items in relevant.items():
        rankings = (all_history, recent_global, category_lists.get(favorites.get(customer), recent_global))
        for i, ranking in enumerate(rankings):
            scores[i] += apk(k, ranking, items)
    n = len(relevant)
    return {
        "cutoff": cutoff.date().isoformat(),
        "end_exclusive": end.date().isoformat(),
        "customers": n,
        "catalog_coverage": coverage,
        **{name: score / n if n else float("nan") for name, score in zip(
            ("all_history_map", "recent_global_map", "recent_category_map"), scores
        )},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", type=Path, default=SAMPLE / "transactions_min.csv")
    parser.add_argument("--articles", type=Path, default=SAMPLE / "articles_min.csv")
    parser.add_argument("--weeks", type=int, default=3, help="Number of consecutive 7-day holdouts")
    parser.add_argument("--lookback-days", type=int, default=28)
    parser.add_argument("--k", type=int, default=12)
    args = parser.parse_args()
    if min(args.weeks, args.lookback_days, args.k) < 1:
        parser.error("--weeks, --lookback-days, and --k must be positive")

    transactions = pd.read_csv(args.transactions, usecols=["t_dat", "customer_id", "article_id"],
                               dtype={"article_id": str, "customer_id": str}, parse_dates=["t_dat"])
    articles = pd.read_csv(args.articles, usecols=["article_id", "index_group_no"], dtype={"article_id": str})
    if transactions.empty or transactions["t_dat"].isna().any():
        parser.error("transactions must contain dated purchases")
    dates = transactions["t_dat"] = pd.to_datetime(transactions["t_dat"])
    end = dates.max().normalize() + pd.Timedelta(days=1)
    first_cutoff = end - args.weeks * WEEK
    if not (dates < first_cutoff).any():
        parser.error("no training purchases before the first holdout; reduce --weeks")

    results = pd.DataFrame([
        evaluate_week(transactions, articles, first_cutoff + offset * WEEK, args.lookback_days, args.k)
        for offset in range(args.weeks)
    ]).rename(columns={"all_history_map": f"all_history_MAP@{args.k}",
                       "recent_global_map": f"recent_global_MAP@{args.k}",
                       "recent_category_map": f"recent_category_MAP@{args.k}"})
    print(results.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    means = results.filter(like="_MAP@").mean()
    print("\nMean across nonempty weeks:")
    print(means.to_string(float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    main()
