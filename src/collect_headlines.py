from __future__ import annotations

import time
import urllib.parse
from pathlib import Path

import feedparser
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "headlines.csv"

QUERIES = {
    "naira": "naira nigeria",
    "fuel_subsidy": "fuel subsidy nigeria",
    "elections": "nigeria election",
}

# monthly windows (2025) to get time spread
WINDOWS = [
    ("2024-12-01", "2025-01-01"),
    ("2025-01-01", "2025-02-01"),
    ("2025-02-01", "2025-03-01"),
    ("2025-03-01", "2025-04-01"),
    ("2025-04-01", "2025-05-01"),
    ("2025-05-01", "2025-06-01"),
    ("2025-06-01", "2025-07-01"),
    ("2025-07-01", "2025-08-01"),
    ("2025-08-01", "2025-09-01"),
    ("2025-09-01", "2025-10-01"),
    ("2025-10-01", "2025-11-01"),
    ("2025-11-01", "2025-12-01"),
]


def fetch(query: str, after: str, before: str) -> list[dict]:
    q = urllib.parse.quote(f"{query} after:{after} before:{before}")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-NG&gl=NG&ceid=NG:en"
    feed = feedparser.parse(url)
    rows = []
    for e in feed.entries:
        rows.append({
            "topic_query": query,
            "window_start": after,
            "window_end": before,
            "title": (e.get("title") or "").strip(),
            "link": e.get("link", ""),
            "published": e.get("published", ""),
            "source": (e.get("source", {}) or {}).get("title", "") if isinstance(e.get("source"), dict) else "",
        })
    return rows


def main() -> None:
    all_rows = []
    for topic, query in QUERIES.items():
        for after, before in WINDOWS:
            try:
                rows = fetch(query, after, before)
            except Exception as exc:
                print(f"WARN: {topic} {after}..{before} failed: {exc}")
                rows = []
            for r in rows:
                r["topic"] = topic
            all_rows.extend(rows)
            print(f"{topic} {after}..{before} -> {len(rows)}")
            time.sleep(1.0)

    df = pd.DataFrame(all_rows)
    # basic cleaning
    df["title"] = df["title"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["title"].str.len() > 10].copy()
    df = df.drop_duplicates(subset=["topic", "title"]).reset_index(drop=True)
    # parse date
    pub = pd.to_datetime(df["published"], errors="coerce", utc=True)
    df["published_date"] = pub.dt.date.astype("string")
    df["published_week"] = pub.dt.to_period("W-MON").astype(str)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8")
    print(f"saved {OUT} rows={len(df)}")
    print(df["topic"].value_counts().to_string())


if __name__ == "__main__":
    main()
