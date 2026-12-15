# Model Card — Headline Sentiment Comparison

## Models
- **VADER** (`vaderSentiment`): lexicon/rule-based sentiment scorer (compound score mapped to positive/neutral/negative).
- **DistilBERT SST-2** (`distilbert-base-uncased-finetuned-sst-2-english`): transformer sentiment classifier used as a contextual comparison model.

## Intended use
- Descriptive analysis of Nigerian news headline sentiment trends for three topics (naira, fuel subsidy, elections).
- Method comparison (lexicon vs transformer), not production sentiment classification.

## Data
- 2,242 deduped headlines collected from Google News RSS (en-NG), Dec 2024–Dec 2025.
- Metadata only (title/source/date/link); no full-article bodies.

## Evaluation / outputs
- VADER applied to all headlines.
- Transformer applied to a stratified sample (n=600) due CPU/runtime constraints.
- Outputs: per-headline scores (`outputs/headlines_scored.csv`), weekly aggregates, topic summary, and NMF topic terms.

## Limitations / risks
- Headlines are framed and do not represent public opinion.
- VADER may miss Nigerian English/Pidgin and domain-specific polarity.
- DistilBERT is trained on SST-2 (movie reviews) and is English-centric; domain shift is expected.
- Low label agreement (42.7%) signals model-choice sensitivity; treat scores as directional, not ground truth.
