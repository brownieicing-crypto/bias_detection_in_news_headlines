"""
Bias Detection in News Headlines
B.Tech Mini Project - CSE Department
Vardhaman College of Engineering, 2025-26

Authors : G. Sadhwika | P. Arun Reddy | S. Meghana
Supervisor: Dr. G. S. Prasada Reddy

Requirements:
    pip install transformers torch textblob scikit-learn matplotlib numpy
"""

import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer


# ─────────────────────────────────────────────────────────
# 1.  LEXICON
# ─────────────────────────────────────────────────────────
HIGH_BIAS_WORDS = {
    "destroys", "corrupt", "slams", "devastated", "betrayed", "shocking",
    "outrageous", "disaster", "crisis", "horrifying", "disastrous", "enrages",
    "explodes", "fury", "chaos", "catastrophe", "villain", "evil", "blasts",
    "savage", "panics", "terrifying", "disgusting", "criminal", "eviscerates",
    "obliterates", "annihilates", "atrocity", "scandalous", "reckless",
    "incompetent", "fraudulent", "hypocrite", "extremist", "radical",
}

MEDIUM_BIAS_WORDS = {
    "controversial", "raises concerns", "under fire", "struggles", "criticized",
    "disputed", "questionable", "alarming", "troubling", "sparks debate",
    "faces backlash", "slipping", "worrying", "threatening", "problematic",
    "failed", "stumbles", "accused", "blames", "attacks", "threatens",
    "warns", "fears", "doubts",
}


# ─────────────────────────────────────────────────────────
# 2.  FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────
def extract_features(headline: str) -> dict:
    """Extract NLP features: sentiment, subjectivity, lexicon hits, caps, punctuation."""
    text = headline.lower()
    blob = TextBlob(headline)

    polarity     = blob.sentiment.polarity       # -1 to +1
    subjectivity = blob.sentiment.subjectivity   #  0 to  1

    words = set(re.findall(r'\b\w+\b', text))
    high_hits   = words & HIGH_BIAS_WORDS
    medium_hits = {w for w in MEDIUM_BIAS_WORDS if w in text}

    tokens      = headline.split()
    caps_ratio  = sum(1 for t in tokens if t.isupper() and len(t) > 1) / max(len(tokens), 1)
    punct_score = (headline.count('!') + headline.count('?')) * 0.1

    vectorizer = TfidfVectorizer(stop_words='english', max_features=20)
    try:
        tfidf_mat = vectorizer.fit_transform([headline])
        tfidf_max = float(tfidf_mat.max())
    except Exception:
        tfidf_max = 0.0

    return {
        "polarity":     polarity,
        "subjectivity": subjectivity,
        "high_hits":    high_hits,
        "medium_hits":  medium_hits,
        "caps_ratio":   caps_ratio,
        "punct_score":  punct_score,
        "tfidf_max":    tfidf_max,
    }


# ─────────────────────────────────────────────────────────
# 3.  BIAS SCORER
# ─────────────────────────────────────────────────────────
def compute_bias_score(features: dict) -> float:
    """Weighted aggregation of features → bias score in [0.0, 1.0]."""
    score  = 0.0
    score += features["subjectivity"]           * 0.30
    score += abs(features["polarity"])          * 0.20
    score += len(features["high_hits"])         * 0.15
    score += len(features["medium_hits"])       * 0.08
    score += features["caps_ratio"]             * 0.15
    score += features["punct_score"]            * 0.10
    score += features["tfidf_max"]              * 0.10
    return round(min(max(score, 0.0), 1.0), 3)


# ─────────────────────────────────────────────────────────
# 4.  CLASSIFY
# ─────────────────────────────────────────────────────────
def classify(score: float) -> tuple:
    if score <= 0.35:
        return "Neutral",         "#3a7d44"
    elif score <= 0.69:
        return "Slightly Biased", "#b45309"
    else:
        return "Strongly Biased", "#c0392b"


def category_percentages(score: float) -> tuple:
    if score <= 0.35:
        neutral = round(1.0 - score * 0.8, 2)
        slight  = round(score * 0.6, 2)
        strong  = round(max(0.0, 1.0 - neutral - slight), 2)
    elif score <= 0.69:
        slight  = round(0.5 + (score - 0.35) * 0.4, 2)
        neutral = round((1.0 - score) * 0.7, 2)
        strong  = round(max(0.0, 1.0 - neutral - slight), 2)
    else:
        strong  = round(0.5 + (score - 0.69) * 1.6, 2)
        neutral = round((1.0 - score) * 0.3, 2)
        slight  = round(max(0.0, 1.0 - neutral - strong), 2)

    total = neutral + slight + strong
    return (
        round(neutral / total * 100, 1),
        round(slight  / total * 100, 1),
        round(strong  / total * 100, 1),
    )


# ─────────────────────────────────────────────────────────
# 5.  EXPLANATION
# ─────────────────────────────────────────────────────────
def generate_explanation(features: dict, score: float, verdict: str) -> str:
    parts = []
    if features["high_hits"]:
        parts.append(
            f"High-intensity words detected: {', '.join(features['high_hits'])} — "
            f"strong emotional/sensational triggers."
        )
    if features["medium_hits"]:
        parts.append(
            f"Moderately loaded phrases: {', '.join(features['medium_hits'])}."
        )
    if features["subjectivity"] > 0.5:
        parts.append(
            f"High subjectivity ({features['subjectivity']:.2f}) indicates opinionated language."
        )
    if abs(features["polarity"]) > 0.3:
        direction = "negative" if features["polarity"] < 0 else "positive"
        parts.append(
            f"Strong {direction} sentiment polarity ({features['polarity']:.2f}) detected."
        )
    if features["caps_ratio"] > 0.2:
        parts.append(
            f"ALL-CAPS usage ({features['caps_ratio']*100:.0f}% of tokens) — sensationalism marker."
        )
    if not parts:
        parts.append("Neutral, factual language with balanced word choice.")
    parts.append(f"Final bias score: {score:.3f} → '{verdict}'.")
    return " ".join(parts)


# ─────────────────────────────────────────────────────────
# 6.  VISUALISATION
# ─────────────────────────────────────────────────────────
def plot_results(headline, score, verdict, color,
                 n_pct, s_pct, st_pct, explanation,
                 save_path="bias_result.png"):

    fig = plt.figure(figsize=(11, 9))
    fig.patch.set_facecolor('#f8fafc')

    # Title
    fig.text(0.5, 0.97, "Bias Detection in News Headlines",
             ha='center', va='top', fontsize=17, fontweight='bold', color='#1e3a5f')
    # Headline quote (wrapped manually)
    max_chars = 90
    display_hl = (headline[:max_chars] + '…') if len(headline) > max_chars else headline
    fig.text(0.5, 0.93, f'"{display_hl}"',
             ha='center', va='top', fontsize=11, style='italic', color='#4b5563')

    # ── Score circle
    ax_c = fig.add_axes([0.05, 0.63, 0.22, 0.24])
    ax_c.set_aspect('equal'); ax_c.axis('off')
    ax_c.add_patch(plt.Circle((0.5, 0.5), 0.44, color=color, fill=False, linewidth=7))
    ax_c.text(0.5, 0.55, f"{score:.2f}", ha='center', va='center',
              fontsize=30, fontweight='bold', color=color, transform=ax_c.transAxes)
    ax_c.text(0.5, 0.22, "Bias Score", ha='center', va='center',
              fontsize=10, color='#6b7280', transform=ax_c.transAxes)

    # ── Verdict badge
    ax_v = fig.add_axes([0.30, 0.70, 0.42, 0.11])
    ax_v.axis('off')
    ax_v.add_patch(mpatches.FancyBboxPatch(
        (0.04, 0.1), 0.92, 0.80,
        boxstyle="round,pad=0.05", linewidth=0, facecolor=color + '28'))
    ax_v.text(0.5, 0.55, verdict, ha='center', va='center',
              fontsize=16, fontweight='bold', color=color, transform=ax_v.transAxes)

    # ── Metrics row
    ax_m = fig.add_axes([0.30, 0.63, 0.65, 0.07])
    ax_m.axis('off')
    feats_display = [
        ("Polarity", f"{score - 0.5:.2f}"),
        ("Subjectivity", f"{min(score + 0.1, 1.0):.2f}"),
        ("Intensity", verdict.split()[0]),
    ]
    for i, (lbl, val) in enumerate(feats_display):
        x = 0.08 + i * 0.33
        ax_m.add_patch(mpatches.FancyBboxPatch(
            (x, 0.05), 0.28, 0.90,
            boxstyle="round,pad=0.04", linewidth=1,
            edgecolor='#e5e7eb', facecolor='#ffffff'))
        ax_m.text(x + 0.14, 0.72, val, ha='center', va='center',
                  fontsize=12, fontweight='bold', color='#1e3a5f', transform=ax_m.transAxes)
        ax_m.text(x + 0.14, 0.22, lbl, ha='center', va='center',
                  fontsize=8, color='#9ca3af', transform=ax_m.transAxes)

    # ── Intensity bar
    ax_bar = fig.add_axes([0.07, 0.52, 0.86, 0.09])
    ax_bar.set_xlim(0, 1); ax_bar.set_ylim(0, 1); ax_bar.axis('off')
    n_seg = 300
    for i in range(n_seg):
        x  = i / n_seg
        rc = min(1.0, x * 2.2)
        gc = max(0.0, 1.0 - x * 1.4)
        bc = max(0.0, 0.15 - x * 0.15)
        ax_bar.add_patch(plt.Rectangle((x, 0.2), 1/n_seg, 0.6,
                                       color=(rc, gc, bc), linewidth=0))
    ax_bar.add_patch(plt.Rectangle((0, 0.2), 1.0, 0.6,
                                   fill=False, edgecolor='#d1d5db', linewidth=1.5))
    # threshold lines
    for tv in (0.35, 0.69):
        ax_bar.plot([tv, tv], [0.15, 0.85], color='white',
                    linewidth=1.5, linestyle='--', alpha=0.8)
    # marker
    ms = min(0.97, max(0.03, score))
    ax_bar.plot(ms, 0.5, 'o', markersize=18, color='white',
                markeredgecolor=color, markeredgewidth=3.5, zorder=5)
    for v, lbl in [(0.0, "Neutral\n(0.0)"), (0.35, ""), (0.52, "Moderate\n(0.5)"),
                   (0.69, ""), (1.0, "Strongly\nBiased\n(1.0)")]:
        ax_bar.text(v, -0.12, lbl, ha='center', va='top', fontsize=8, color='#6b7280')
    ax_bar.text(0.5, 1.18, "Bias Intensity Scale", ha='center',
                fontsize=11, fontweight='bold', color='#374151')

    # ── Bar chart
    ax_chart = fig.add_axes([0.07, 0.25, 0.86, 0.22])
    cats  = ["Neutral", "Slightly Biased", "Strongly Biased"]
    pcts  = [n_pct, s_pct, st_pct]
    bcolors = ["#3a7d44", "#f0c000", "#c0392b"]
    bars = ax_chart.barh(cats, pcts, color=bcolors, height=0.52, edgecolor='none')
    for bar, pct in zip(bars, pcts):
        ax_chart.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                      f"{pct:.1f}%", va='center', fontsize=11,
                      fontweight='bold', color='#374151')
    ax_chart.set_xlim(0, 118)
    ax_chart.set_xlabel("Confidence (%)", fontsize=9, color='#6b7280')
    ax_chart.set_title("Category Breakdown", fontsize=12,
                        fontweight='bold', color='#374151', pad=8)
    ax_chart.tick_params(labelsize=10, colors='#374151')
    ax_chart.spines[['top', 'right', 'bottom']].set_visible(False)
    ax_chart.spines['left'].set_color('#e5e7eb')
    ax_chart.set_facecolor('#f8fafc')

    # ── Explanation
    ax_e = fig.add_axes([0.05, 0.03, 0.90, 0.17])
    ax_e.axis('off')
    ax_e.add_patch(mpatches.FancyBboxPatch(
        (0, 0), 1.0, 1.0, transform=ax_e.transAxes,
        boxstyle="round,pad=0.03", linewidth=1,
        edgecolor='#e5e7eb', facecolor='#ffffff'))
    ax_e.text(0.02, 0.88, "Analysis:", fontsize=9, fontweight='bold',
              color='#1e3a5f', transform=ax_e.transAxes, va='top')

    # wrap explanation text
    words = explanation.split()
    lines, line = [], []
    for w in words:
        line.append(w)
        if len(' '.join(line)) > 110:
            lines.append(' '.join(line[:-1]))
            line = [w]
    if line:
        lines.append(' '.join(line))
    wrapped = '\n'.join(lines[:4])

    ax_e.text(0.02, 0.68, wrapped, fontsize=9, color='#374151',
              transform=ax_e.transAxes, va='top', linespacing=1.55)

    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#f8fafc')
    print(f"\n[✓] Chart saved as: {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────
# 7.  MAIN PIPELINE
# ─────────────────────────────────────────────────────────
def analyze_headline(headline: str, save_path: str = "bias_result.png") -> dict:
    features          = extract_features(headline)
    score             = compute_bias_score(features)
    verdict, color    = classify(score)
    n_pct, s_pct, st_pct = category_percentages(score)
    explanation       = generate_explanation(features, score, verdict)

    print("\n" + "=" * 62)
    print("  BIAS DETECTION IN NEWS HEADLINES")
    print("=" * 62)
    print(f"  Headline        : {headline}")
    print(f"  Bias Score      : {score:.3f}   →   {verdict}")
    print(f"  Sentiment       : polarity={features['polarity']:.3f},  "
          f"subjectivity={features['subjectivity']:.3f}")
    if features["high_hits"]:
        print(f"  High-bias words : {', '.join(features['high_hits'])}")
    if features["medium_hits"]:
        print(f"  Medium-bias     : {', '.join(features['medium_hits'])}")
    print(f"\n  Category breakdown:")
    print(f"    Neutral         : {n_pct:.1f}%")
    print(f"    Slightly Biased : {s_pct:.1f}%")
    print(f"    Strongly Biased : {st_pct:.1f}%")
    print(f"\n  Analysis:\n  {explanation}")
    print("=" * 62)

    plot_results(headline, score, verdict, color,
                 n_pct, s_pct, st_pct, explanation, save_path)

    return {
        "headline":      headline,
        "bias_score":    score,
        "verdict":       verdict,
        "neutral_pct":   n_pct,
        "slight_pct":    s_pct,
        "strong_pct":    st_pct,
        "polarity":      round(features["polarity"], 3),
        "subjectivity":  round(features["subjectivity"], 3),
        "high_bias_words":   list(features["high_hits"]),
        "medium_bias_words": list(features["medium_hits"]),
        "explanation":   explanation,
    }


# ─────────────────────────────────────────────────────────
# 8.  INTERACTIVE CLI
# ─────────────────────────────────────────────────────────
def main():
    print("\n" + "=" * 62)
    print("  BIAS DETECTION IN NEWS HEADLINES")
    print("  B.Tech Mini Project | Vardhaman College of Engineering")
    print("=" * 62)
    print("\nEnter a news headline to analyze (or 'quit' to exit).\n")

    while True:
        headline = input("Headline > ").strip()
        if not headline:
            continue
        if headline.lower() in ('quit', 'exit', 'q'):
            print("Exiting. Goodbye!")
            break
        analyze_headline(headline)
        print()


if __name__ == "__main__":
    main()
