# Bias Detection in News Headlines
**B.Tech Mini Project — CSE Department**  
Vardhaman College of Engineering, 2025–26

**Authors:** G. Sadhwika | P. Arun Reddy | S. Meghana  
**Supervisor:** Dr. G. S. Prasada Reddy

---

## Project Overview
Detects and scores political, emotional, and sensational bias in news headlines
using an NLP pipeline (TextBlob sentiment, TF-IDF, loaded-word lexicon).
Outputs a continuous bias score (0.0 – 1.0) with a colour-coded bar chart.

---

## Files

| File | Description |
|------|-------------|
| `bias_detection.py` | Core NLP pipeline (features, scoring, chart) |
| `app.py`            | Flask web app — run in browser |
| `demo.py`           | Quick demo on 3 sample headlines |
| `requirements.txt`  | Python dependencies |

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download TextBlob corpora (first time only)
python -m textblob.download_corpora
```

---

## Usage

### Option A — Command-line interactive
```bash
python bias_detection.py
```
Type any headline and press Enter. Results print to terminal + chart opens.

### Option B — Web app (recommended)
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.
Enter a headline, click **Analyze Headline**.

### Option C — Demo (3 preset headlines)
```bash
python demo.py
```
Saves `demo_result_1.png`, `demo_result_2.png`, `demo_result_3.png`.

---

## Bias Score Bands

| Score     | Category        | Colour |
|-----------|-----------------|--------|
| 0.00–0.35 | Neutral         | Green  |
| 0.36–0.69 | Slightly Biased | Amber  |
| 0.70–1.00 | Strongly Biased | Red    |

---

## NLP Pipeline

```
Headline Input
     │
     ▼
Text Preprocessing (tokenisation, lowercasing)
     │
     ▼
Feature Extraction
  ├─ Sentiment polarity & subjectivity  (TextBlob)
  ├─ Loaded-word lexicon hits           (custom)
  ├─ ALL-CAPS ratio                     (sensationalism)
  ├─ Punctuation score (! ?)            (emotional markers)
  └─ TF-IDF max weight                  (scikit-learn)
     │
     ▼
Weighted Aggregation → Bias Score [0.0, 1.0]
     │
     ▼
Classification + Visualisation (matplotlib)
```
