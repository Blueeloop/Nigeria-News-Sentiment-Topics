# Nigeria News Sentiment & Topics (Naira, Fuel Subsidy, Elections)

Track how headline sentiment around the naira, fuel subsidy, and elections evolved over time, and compare a lexicon model (VADER) with a transformer model.

## Business Question

How did sentiment around the naira, fuel subsidy, and elections evolve over time in Nigerian news headlines?

## Data Collection (responsible)

- Source: **Google News RSS** (`news.google.com/rss`, en-NG) queried by topic and monthly windows (Dec 2024–Nov 2025).
- Collected fields: title, source, published date, link, query window. Deduped by topic+title.
- No private accounts scraped; collection respects public RSS access and is limited to headline metadata (no full-article scraping).
- Repro script: `src/collect_headlines.py`.

## Key Results

- **2,242 deduped headlines** (2024-12-01 to 2025-12-01), 214 sources
- Volume: naira 910, elections 866, fuel subsidy 466

| Topic | Headlines | VADER mean | VADER + / - | Transformer mean* | Transformer + / - * |
|---|---:|---:|---:|---:|---:|
| Naira | 910 | +0.055 | 34.1% / 23.4% | -0.293 | 35.0% / 65.0% |
| Fuel subsidy | 466 | -0.053 | 28.5% / 35.2% | -0.271 | 36.0% / 64.0% |
| Elections | 866 | +0.029 | 30.4% / 24.8% | -0.068 | 46.5% / 53.5% |

\*Transformer = `distilbert-base-uncased-finetuned-sst-2-english` scored on a stratified sample of 600 headlines (CPU constraint); VADER scored all headlines. Label agreement (VADER vs transformer): **42.7%** — showing how model choice changes headline sentiment readings.

## Visuals

### Weekly sentiment trends
![Weekly sentiment trends](figures/weekly_sentiment_trends.png)

### Sentiment distribution (VADER vs transformer)
![Sentiment distribution](figures/sentiment_distribution.png)

### Headline volume by topic
![Topic volume](figures/topic_volume.png)

### Topic terms (NMF)
![Topic terms](figures/topic_terms.png)

## Method

1. **Collect**: Google News RSS per topic (`naira nigeria`, `fuel subsidy nigeria`, `nigeria election`) across monthly windows; save raw metadata to `data/headlines.csv`.
2. **Clean**: normalize whitespace, remove URL fragments and trailing outlet suffixes, dedupe.
3. **Sentiment**:
   - VADER compound score (rule-based lexicon) for all headlines.
   - DistilBERT SST-2 transformer for a stratified sample (comparison).
4. **Topics**: TF-IDF (1–2 grams) + NMF (4 topics) to surface recurring headline themes.
5. **Trend**: weekly mean sentiment and positive/negative shares by topic.

Details: `docs/methodology.md`.

## Project Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   └── headlines.csv
├── src/
│   ├── collect_headlines.py
│   └── analyze_sentiment_topics.py
├── outputs/
│   ├── headlines_scored.csv
│   ├── weekly_sentiment.csv
│   ├── topic_sentiment_summary.csv
│   ├── topic_terms.json
│   ├── metrics_summary.json
│   └── evaluation_summary.md
├── figures/
│   ├── weekly_sentiment_trends.png
│   ├── sentiment_distribution.png
│   ├── topic_volume.png
│   └── topic_terms.png
├── reports/
│   └── findings.md
└── docs/
    ├── data_dictionary.md
    └── methodology.md
```

## How to Run

```bash
py -3 -m pip install -r requirements.txt
py -3 src/collect_headlines.py        # collect headlines (RSS)
py -3 src/validate_data.py            # validate collected dataset
py -3 src/analyze_sentiment_topics.py # sentiment + topics + figures
```

Or use `make collect`, `make validate`, `make analyze`.

## Limitations & Next Steps

- Headlines (not full articles) and headline framing bias sentiment; this is not a measure of public opinion.
- VADER misses Nigerian English/Pidgin and domain context; transformer is English-centric and was sampled (600) due to CPU.
- Google News RSS results vary over time; reruns may differ.
- Next steps: full-article text, Nigerian/Pidgin-aware model, entity-level sentiment, and bot/spam filtering for social data.
