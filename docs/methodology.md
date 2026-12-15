# Methodology

## Collection
- Google News RSS search endpoint (`hl=en-NG&gl=NG&ceid=NG:en`) queried per topic with monthly `after/before` windows.
- Topics/queries: naira (`naira nigeria`), fuel subsidy (`fuel subsidy nigeria`), elections (`nigeria election`).
- Stored headline metadata only; deduped on (`topic`, `title`).

## Text cleaning
- Strip URLs/extra whitespace; remove trailing outlet suffix where present.
- No aggressive stemming/lemmatization (headlines are short).

## Sentiment
- **VADER** (`vaderSentiment`): rule-based compound score; labels: positive >= 0.05, negative <= -0.05, else neutral.
- **Transformer**: `distilbert-base-uncased-finetuned-sst-2-english` (SST-2) via HuggingFace pipeline; scored on a stratified sample (max 600, CPU) for comparison. Scores mapped to signed values and same label thresholds.

## Topic modelling
- TF-IDF vectorizer (1–2 grams, English stopwords, min_df=3, max_df=0.85).
- NMF (4 components) to extract interpretable headline term clusters.

## Trend aggregation
- Weekly buckets (W-MON) by published date; mean compound/score and positive/negative shares per topic.

## Responsible-use notes
- Public RSS metadata only; no account scraping.
- Results are descriptive of headlines, not public opinion; model limitations apply (sarcasm, Nigerian English/Pidgin, framing).
