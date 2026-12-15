.PHONY: collect analyze validate all

collect:
	py -3 src/collect_headlines.py

analyze:
	py -3 src/analyze_sentiment_topics.py

validate:
	py -3 src/validate_data.py

all: collect analyze validate
