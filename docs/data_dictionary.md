# Data Dictionary

## `data/headlines.csv` (collected)

| Column | Description |
|---|---|
| topic | Topic label (`naira`, `fuel_subsidy`, `elections`) |
| topic_query | Search query used |
| window_start/end | Monthly collection window |
| title | Headline title from RSS |
| link | Story link |
| published | RSS published timestamp |
| source | Publisher name |
| published_date | Parsed date |
| published_week | ISO week label |

## `outputs/headlines_scored.csv` (enriched)

Adds: `clean_title`, `vader_compound`, `vader_label`, `transformer_score`, `transformer_label`, `transformer_model`, `transformer_scored`, `topic_model_id`, `topic_model_score`.

## Aggregates
- `outputs/weekly_sentiment.csv` — weekly mean/pos/neg shares by topic.
- `outputs/topic_sentiment_summary.csv` — per-topic sentiment summary.
- `outputs/topic_terms.json` — NMF topic terms.
