# Findings

## Overview
- 2,242 deduped Nigerian-news headlines (Dec 2024–Dec 2025) across naira (910), elections (866), and fuel subsidy (466).

## Sentiment patterns
- **VADER (all headlines):** naira slightly positive on average (+0.055), elections near-neutral/slightly positive (+0.029), fuel subsidy negative (-0.053).
- **Transformer (stratified sample, n=600):** more negative overall (mean -0.210), especially for naira (-0.293) and fuel subsidy (-0.271); elections less negative (-0.068).
- **Model disagreement:** label agreement 42.7%. VADER classifies many headlines as neutral; the transformer (trained on SST-2 movie reviews) tends to classify economic/policy headlines as negative. This highlights model-domain sensitivity.

## Topics (NMF term clusters)
- Topic clusters capture naira/FX-rate coverage, fuel-subsidy/petrol-price policy, and election/political campaign themes (see `outputs/topic_terms.json`).

## Caveats
- Headline sentiment != public sentiment. Framing and outlet mix affect results.
- Nigerian English/Pidgin and local sarcasm are underrepresented in both models.
