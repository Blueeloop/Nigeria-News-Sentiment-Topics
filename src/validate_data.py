from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "headlines.csv"

REQUIRED = [
    "topic",
    "topic_query",
    "window_start",
    "window_end",
    "title",
    "link",
    "published",
    "source",
    "published_date",
    "published_week",
]
ALLOWED_TOPICS = {"naira", "fuel_subsidy", "elections"}


def main() -> int:
    df = pd.read_csv(DATA)
    errors = []

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        errors.append(f"missing columns: {missing}")
    if df.empty:
        errors.append("dataset is empty")
    if missing:
        for e in errors:
            print(f"ERROR: {e}")
        return 1

    if df["title"].isna().any() or (df["title"].astype(str).str.strip() == "").any():
        errors.append("blank titles found")
    if df["link"].isna().any() or (df["link"].astype(str).str.strip() == "").any():
        errors.append("blank links found")

    bad_topics = sorted(set(df["topic"].dropna()) - ALLOWED_TOPICS)
    if bad_topics:
        errors.append(f"unexpected topic values: {bad_topics}")

    dupes = int(df.duplicated(subset=["topic", "title"]).sum())
    if dupes:
        errors.append(f"duplicate topic+title rows: {dupes}")

    pub = pd.to_datetime(df["published_date"], errors="coerce")
    if pub.isna().any():
        errors.append(f"unparseable published_date rows: {int(pub.isna().sum())}")

    if (df["title"].astype(str).str.len() < 10).any():
        errors.append("titles shorter than 10 characters found")

    if errors:
        for e in errors:
            print(f"ERROR: {e}")
        return 1

    print(f"OK rows={len(df)} topics={df['topic'].nunique()} sources={df['source'].nunique()}")
    print(f"date_range={df['published_date'].min()}..{df['published_date'].max()}")
    print(df["topic"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
