from __future__ import annotations

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'headlines.csv'
OUT = ROOT / 'outputs'
FIG = ROOT / 'figures'

POS_THRESH = 0.05
NEG_THRESH = -0.05


def clean_text(s: str) -> str:
    s = str(s)
    s = re.sub(r'http\S+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    s = re.sub(r'\s+[-|]\s+[A-Za-z0-9 .\'&]+$', '', s).strip()
    return s


def vader_label(compound: float) -> str:
    if compound >= POS_THRESH:
        return 'positive'
    if compound <= NEG_THRESH:
        return 'negative'
    return 'neutral'


def run_vader(df: pd.DataFrame) -> pd.DataFrame:
    an = SentimentIntensityAnalyzer()
    scores = df['clean_title'].apply(an.polarity_scores)
    df = df.copy()
    df['vader_compound'] = scores.apply(lambda d: d['compound'])
    df['vader_label'] = df['vader_compound'].apply(vader_label)
    return df


def run_transformer(df: pd.DataFrame, max_rows: int = 600) -> pd.DataFrame:
    """Try a small transformer sentiment model on a capped sample; fallback gracefully."""
    df = df.copy()
    try:
        from transformers import pipeline
        model_name = 'distilbert-base-uncased-finetuned-sst-2-english'
        clf = pipeline('sentiment-analysis', model=model_name, truncation=True)
        # stratified sample by topic for comparison
        if len(df) > max_rows:
            sample_idx = df.groupby('topic', group_keys=False).apply(lambda g: g.sample(min(len(g), max_rows // max(1, df['topic'].nunique())), random_state=42)).index
        else:
            sample_idx = df.index
        texts = df.loc[sample_idx, 'clean_title'].tolist()
        preds = []
        batch = 32
        for i in range(0, len(texts), batch):
            preds.extend(clf(texts[i:i + batch]))
        signed_scores = {}
        labels = {}
        for idx, r in zip(sample_idx, preds):
            lab = r['label'].lower()
            score = float(r['score'])
            signed = score if lab == 'positive' else -score
            signed_scores[idx] = signed
            if signed >= POS_THRESH:
                labels[idx] = 'positive'
            elif signed <= NEG_THRESH:
                labels[idx] = 'negative'
            else:
                labels[idx] = 'neutral'
        df['transformer_score'] = df.index.map(signed_scores)
        df['transformer_label'] = df.index.map(labels).fillna('not_scored')
        df['transformer_model'] = model_name
        df['transformer_scored'] = df.index.isin(sample_idx)
        return df
    except Exception as e:
        print('Transformer unavailable, using VADER-only:', e)
        df['transformer_score'] = np.nan
        df['transformer_label'] = 'unavailable'
        df['transformer_model'] = 'unavailable'
        df['transformer_scored'] = False
        return df


def run_topics(df: pd.DataFrame, n_topics: int = 4) -> tuple[pd.DataFrame, dict]:
    docs = df['clean_title'].fillna('').astype(str)
    vectorizer = TfidfVectorizer(stop_words='english', min_df=3, max_df=0.85, ngram_range=(1, 2))
    X = vectorizer.fit_transform(docs)
    nmf = NMF(n_components=n_topics, random_state=42, init='nndsvda', max_iter=400)
    W = nmf.fit_transform(X)
    H = nmf.components_
    terms = vectorizer.get_feature_names_out()
    topic_terms = {}
    for k in range(n_topics):
        top = [terms[i] for i in H[k].argsort()[:-11:-1]]
        topic_terms[f'topic_{k + 1}'] = top
    df = df.copy()
    df['topic_model_id'] = W.argmax(axis=1) + 1
    df['topic_model_score'] = W.max(axis=1)
    return df, topic_terms


def weekly_trends(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d['published_date'] = pd.to_datetime(d['published_date'], errors='coerce')
    d = d.dropna(subset=['published_date'])
    d['week'] = d['published_date'].dt.to_period('W-MON').dt.start_time
    g = d.groupby(['topic', 'week'], as_index=False).agg(
        headlines=('clean_title', 'size'),
        vader_mean=('vader_compound', 'mean'),
        vader_positive=('vader_label', lambda s: (s == 'positive').mean()),
        vader_negative=('vader_label', lambda s: (s == 'negative').mean()),
    )
    if 'transformer_score' in d.columns and d['transformer_score'].notna().any():
        t = d.dropna(subset=['transformer_score']).groupby(['topic', 'week'], as_index=False).agg(
            transformer_mean=('transformer_score', 'mean'),
            transformer_positive=('transformer_label', lambda s: (s == 'positive').mean()),
            transformer_negative=('transformer_label', lambda s: (s == 'negative').mean()),
        )
        g = g.merge(t, on=['topic', 'week'], how='left')
    return g.sort_values(['topic', 'week'])


def make_figures(df: pd.DataFrame, weekly: pd.DataFrame, topic_terms: dict) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    topics = ['naira', 'fuel_subsidy', 'elections']
    titles = {'naira': 'Naira', 'fuel_subsidy': 'Fuel subsidy', 'elections': 'Elections'}

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, topic in zip(axes, topics):
        w = weekly[weekly['topic'] == topic]
        ax.plot(w['week'], w['vader_mean'], color='#1f6f78', marker='o', linewidth=1.5, label='VADER mean compound')
        if 'transformer_mean' in w.columns and w['transformer_mean'].notna().any():
            ax.plot(w['week'], w['transformer_mean'], color='#b7791f', marker='s', linewidth=1.2, alpha=0.8, label='Transformer mean score')
        ax.axhline(0, color='#7b8794', linestyle='--', linewidth=0.8)
        ax.set_title(titles[topic])
        ax.set_ylabel('Sentiment')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[-1].set_xlabel('Week')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False)
    fig.suptitle('Weekly sentiment trends by topic (headline-level)', y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / 'weekly_sentiment_trends.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, col, title in [(axes[0], 'vader_label', 'VADER label distribution'), (axes[1], 'transformer_label', 'Transformer label distribution')]:
        if col not in df.columns or df[col].eq('unavailable').all():
            ax.text(0.5, 0.5, 'Unavailable', ha='center')
            ax.set_axis_off()
            continue
        ct = pd.crosstab(df['topic'], df[col], normalize='index').reindex(topics)
        ct = ct[[c for c in ['negative', 'neutral', 'positive'] if c in ct.columns]]
        ct.plot(kind='bar', stacked=True, ax=ax, color=['#c2410c', '#94a3b8', '#2f855a'])
        ax.set_title(title)
        ax.set_ylabel('Share')
        ax.set_xlabel('')
        ax.tick_params(axis='x', rotation=0)
        ax.legend(frameon=False, fontsize=8)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / 'sentiment_distribution.png', dpi=160)
    plt.close(fig)

    vol = df.groupby(['topic']).size().reindex(topics)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar([titles[t] for t in vol.index], vol.values, color=['#1f6f78', '#b7791f', '#4a5568'])
    ax.set_title('Headline volume by topic (deduped)')
    ax.set_ylabel('Headlines')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / 'topic_volume.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis('off')
    rows = [[k.replace('_', ' ').title(), ', '.join(terms[:8])] for k, terms in topic_terms.items()]
    table = ax.table(cellText=rows, colLabels=['Topic', 'Top terms'], loc='center', cellLoc='left', colWidths=[0.15, 0.85])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    ax.set_title('NMF topic model (headline terms)', pad=20)
    fig.tight_layout()
    fig.savefig(FIG / 'topic_terms.png', dpi=160, bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    required = {'topic','title','published_date'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'missing required columns: {sorted(missing)}')
    df['clean_title'] = df['title'].apply(clean_text)
    df = df[df['clean_title'].str.len() > 10].copy()
    df = df.drop_duplicates(subset=['topic', 'clean_title']).reset_index(drop=True)

    df = run_vader(df)
    df = run_transformer(df)
    df, topic_terms = run_topics(df, n_topics=4)
    weekly = weekly_trends(df)

    df.to_csv(OUT / 'headlines_scored.csv', index=False)
    weekly.to_csv(OUT / 'weekly_sentiment.csv', index=False)
    (OUT / 'topic_terms.json').write_text(json.dumps(topic_terms, indent=2), encoding='utf-8')

    rows = []
    for topic, g in df.groupby('topic'):
        row = {
            'topic': topic,
            'headlines': int(len(g)),
            'vader_mean': round(float(g['vader_compound'].mean()), 4),
            'vader_pos_share': round(float((g['vader_label'] == 'positive').mean()), 4),
            'vader_neg_share': round(float((g['vader_label'] == 'negative').mean()), 4),
            'vader_neu_share': round(float((g['vader_label'] == 'neutral').mean()), 4),
        }
        gs = g[g['transformer_score'].notna()] if 'transformer_score' in g.columns else g.iloc[0:0]
        if len(gs):
            row['transformer_mean'] = round(float(gs['transformer_score'].mean()), 4)
            row['transformer_pos_share'] = round(float((gs['transformer_label'] == 'positive').mean()), 4)
            row['transformer_neg_share'] = round(float((gs['transformer_label'] == 'negative').mean()), 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 'topic_sentiment_summary.csv', index=False)

    summary = {
        'n_headlines': int(len(df)),
        'date_range': {'min': str(df['published_date'].min()), 'max': str(df['published_date'].max())},
        'sources': int(df['source'].nunique()),
        'by_topic': df['topic'].value_counts().to_dict(),
        'vader_overall_mean': round(float(df['vader_compound'].mean()), 4),
        'vader_by_topic_mean': {k: round(float(v), 4) for k, v in df.groupby('topic')['vader_compound'].mean().to_dict().items()},
        'transformer_model': str(df['transformer_model'].iloc[0]) if 'transformer_model' in df.columns else None,
        'topic_terms': topic_terms,
        'topic_summary': rows,
        'notes': [
            'Headlines collected from Google News RSS (en-NG) for naira, fuel subsidy, and Nigeria election queries across monthly windows.',
            'VADER is lexicon/rule-based; transformer model (when available) provides a contextual comparison.',
            'Sarcasm, Nigerian English/Pidgin, and headline framing can mislead sentiment models.',
            'This is descriptive headline analysis, not a causal measure of public opinion.',
        ],
    }
    if 'transformer_score' in df.columns and df['transformer_score'].notna().any():
        scored = df[df['transformer_score'].notna()]
        summary['transformer_overall_mean'] = round(float(scored['transformer_score'].mean()), 4)
        summary['transformer_by_topic_mean'] = {k: round(float(v), 4) for k, v in scored.groupby('topic')['transformer_score'].mean().to_dict().items()}
        summary['transformer_scored_n'] = int(len(scored))
        both = df[df['transformer_scored'] == True] if 'transformer_scored' in df.columns else df[df['transformer_label'].isin(['positive', 'negative', 'neutral'])]
        summary['label_agreement_vader_vs_transformer'] = round(float((both['vader_label'] == both['transformer_label']).mean()), 4)
    (OUT / 'metrics_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    make_figures(df, weekly, topic_terms)

    lines = [
        '# Sentiment & topics summary',
        '',
        f"- Headlines: {summary['n_headlines']} ({summary['date_range']['min']} to {summary['date_range']['max']})",
        f"- Sources: {summary['sources']}",
        f"- VADER overall mean: {summary['vader_overall_mean']}",
    ]
    if 'transformer_overall_mean' in summary:
        lines.append(f"- Transformer ({summary['transformer_model']}) overall mean: {summary['transformer_overall_mean']}")
        lines.append(f"- Label agreement (VADER vs transformer): {summary['label_agreement_vader_vs_transformer']}")
    lines += ['', '## By topic']
    for r in rows:
        line = f"- {r['topic']}: n={r['headlines']}, vader_mean={r['vader_mean']}, pos={r['vader_pos_share']}, neg={r['vader_neg_share']}"
        if 'transformer_mean' in r:
            line += f", transformer_mean={r['transformer_mean']}"
        lines.append(line)
    lines += ['', '## Topics (NMF)']
    for k, terms in topic_terms.items():
        lines.append(f"- {k}: {', '.join(terms[:8])}")
    (OUT / 'evaluation_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(json.dumps({k: v for k, v in summary.items() if k not in ('topic_summary', 'topic_terms')}, indent=2))


if __name__ == '__main__':
    main()
