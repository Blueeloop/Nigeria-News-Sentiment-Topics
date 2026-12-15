.PHONY: collect analyze all

collect:
	py -3 src/collect_headlines.py

analyze:
	py -3 src/analyze_sentiment_topics.py

all: collect analyze
