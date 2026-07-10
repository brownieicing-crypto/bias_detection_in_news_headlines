"""
app.py  –  Flask web interface for Bias Detection in News Headlines
Run:  python app.py
Then open:  http://127.0.0.1:5000
"""

import io
import base64
import matplotlib
matplotlib.use('Agg')   # non-interactive backend

from flask import Flask, render_template_string, request, jsonify
from bias_detection import (
    extract_features, compute_bias_score, classify,
    category_percentages, generate_explanation, plot_results
)
import matplotlib.pyplot as plt

app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Bias Detection in News Headlines</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500&display=swap" rel="stylesheet"/>
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0;}
body{font-family:'DM Sans',sans-serif;background:#f0f4f8;min-height:100vh;display:flex;align-items:flex-start;justify-content:center;padding:40px 16px 60px;color:#1a1a1a;}
.page{width:100%;max-width:660px;}
.header{text-align:center;margin-bottom:32px;}
.badge{display:inline-block;background:#1e3a5f;color:#fff;font-size:11px;font-weight:500;letter-spacing:.08em;text-transform:uppercase;padding:4px 12px;border-radius:20px;margin-bottom:12px;}
h1{font-family:'DM Serif Display',serif;font-size:32px;font-weight:400;color:#1e3a5f;line-height:1.2;margin-bottom:8px;}
.sub{font-size:13px;color:#6b7280;line-height:1.6;}
.card{background:#fff;border-radius:16px;border:1px solid #e5e7eb;padding:24px;margin-bottom:20px;box-shadow:0 1px 4px rgba(0,0,0,.06);}
label{font-size:11px;font-weight:500;text-transform:uppercase;letter-spacing:.07em;color:#6b7280;display:block;margin-bottom:8px;}
textarea{width:100%;border:1.5px solid #e5e7eb;border-radius:10px;padding:12px 14px;font-family:'DM Sans',sans-serif;font-size:15px;line-height:1.6;color:#1a1a1a;background:#f9fafb;resize:none;min-height:80px;outline:none;transition:border-color .2s;}
textarea:focus{border-color:#1e3a5f;background:#fff;}
.btn-row{display:flex;gap:8px;margin-top:14px;}
.btn-go{background:#1e3a5f;color:#fff;border:none;border-radius:8px;padding:11px 28px;font-size:14px;font-weight:500;cursor:pointer;transition:opacity .15s;}
.btn-go:hover{opacity:.85;}
.btn-cl{background:transparent;color:#6b7280;border:1.5px solid #e5e7eb;border-radius:8px;padding:11px 18px;font-size:14px;cursor:pointer;transition:background .15s;}
.btn-cl:hover{background:#f9fafb;}
.ex-row{margin-top:10px;display:flex;align-items:center;gap:6px;flex-wrap:wrap;}
.ex-lbl{font-size:12px;color:#9ca3af;}
.chip{font-size:12px;padding:4px 10px;border-radius:20px;border:1px solid #e5e7eb;background:#f9fafb;color:#6b7280;cursor:pointer;transition:all .15s;}
.chip:hover{background:#1e3a5f;color:#fff;border-color:#1e3a5f;}
.loader{display:none;align-items:center;gap:10px;padding:14px 0;font-size:14px;color:#6b7280;}
.loader.show{display:flex;}
.spin{width:18px;height:18px;border:2px solid #e5e7eb;border-top-color:#1e3a5f;border-radius:50%;animation:rot .7s linear infinite;flex-shrink:0;}
@keyframes rot{to{transform:rotate(360deg);}}
.result{display:none;}
.result.show{display:block;}
.score-row{display:flex;align-items:center;gap:20px;margin-bottom:18px;}
.circle{width:82px;height:82px;border-radius:50%;border:4px solid;display:flex;flex-direction:column;align-items:center;justify-content:center;flex-shrink:0;}
.circle .num{font-family:'DM Serif Display',serif;font-size:26px;line-height:1;}
.circle .lbl{font-size:9px;text-transform:uppercase;letter-spacing:.07em;margin-top:2px;}
.vbadge{display:inline-block;font-size:14px;font-weight:500;padding:6px 16px;border-radius:20px;margin-bottom:6px;}
.hl-q{font-size:13px;color:#6b7280;font-style:italic;line-height:1.5;}
.stitle{font-size:11px;font-weight:500;text-transform:uppercase;letter-spacing:.08em;color:#6b7280;margin-bottom:8px;}
.chart-img{width:100%;border-radius:12px;border:1px solid #e5e7eb;margin-top:8px;}
.expl{background:#f9fafb;border-radius:10px;border:1px solid #e5e7eb;padding:14px 16px;font-size:13px;color:#374151;line-height:1.7;margin-top:16px;}
.footer{text-align:center;margin-top:24px;font-size:12px;color:#9ca3af;}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div class="badge">NLP · Machine Learning · B.Tech Mini Project</div>
    <h1>Bias Detection in<br>News Headlines</h1>
    <p class="sub">Detect political, emotional, and sensational bias in any news headline<br>using NLP analysis and a continuous scoring system.</p>
  </div>

  <div class="card">
    <label>Enter Headline</label>
    <textarea id="inp" placeholder="Type or paste a news headline here…" rows="3"></textarea>
    <div class="btn-row">
      <button class="btn-go" onclick="analyze()">Analyze Headline</button>
      <button class="btn-cl" onclick="clearAll()">Clear</button>
    </div>
    <div class="ex-row">
      <span class="ex-lbl">Try:</span>
      <span class="chip" onclick="load(0)">Neutral</span>
      <span class="chip" onclick="load(1)">Slightly biased</span>
      <span class="chip" onclick="load(2)">Strongly biased</span>
    </div>
  </div>

  <div class="loader" id="loader"><div class="spin"></div>Analyzing with NLP pipeline…</div>

  <div class="card result" id="result">
    <div class="score-row">
      <div class="circle" id="circle">
        <span class="num" id="num">—</span>
        <span class="lbl" id="cirlbl">score</span>
      </div>
      <div>
        <div class="vbadge" id="badge">—</div>
        <div class="hl-q" id="hlq"></div>
      </div>
    </div>
    <div class="stitle">Bias Score Chart</div>
    <img id="chart-img" class="chart-img" src="" alt="Bias result chart"/>
    <div class="expl" id="expl"></div>
  </div>

  <div class="footer">Vardhaman College of Engineering · CSE Dept · 2025–26</div>
</div>

<script>
const EX=[
  "Scientists release new report on the effects of climate change on coastal cities",
  "Government's controversial healthcare bill raises concerns among opposition leaders",
  "CORRUPT politician DESTROYS economy — citizens left devastated and betrayed!"
];
function load(i){document.getElementById('inp').value=EX[i];}
function clearAll(){
  document.getElementById('inp').value='';
  document.getElementById('result').classList.remove('show');
  document.getElementById('loader').classList.remove('show');
}
async function analyze(){
  const h=document.getElementById('inp').value.trim();
  if(!h){document.getElementById('inp').focus();return;}
  document.getElementById('loader').classList.add('show');
  document.getElementById('result').classList.remove('show');
  const res=await fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({headline:h})});
  const d=await res.json();
  document.getElementById('loader').classList.remove('show');
  const circle=document.getElementById('circle');
  circle.style.borderColor=d.color;
  const n=document.getElementById('num'); n.textContent=d.bias_score.toFixed(2); n.style.color=d.color;
  document.getElementById('cirlbl').style.color=d.color;
  const b=document.getElementById('badge'); b.textContent=d.verdict; b.style.background=d.color+'22'; b.style.color=d.color;
  document.getElementById('hlq').textContent='"'+h+'"';
  document.getElementById('chart-img').src='data:image/png;base64,'+d.chart_b64;
  document.getElementById('expl').textContent=d.explanation;
  document.getElementById('result').classList.add('show');
}
document.getElementById('inp').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();analyze();}
});
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/analyze', methods=['POST'])
def analyze():
    data     = request.get_json()
    headline = data.get('headline', '').strip()
    if not headline:
        return jsonify({"error": "No headline provided"}), 400

    features       = extract_features(headline)
    score          = compute_bias_score(features)
    verdict, color = classify(score)
    n_pct, s_pct, st_pct = category_percentages(score)
    explanation    = generate_explanation(features, score, verdict)

    # render chart to base64 PNG
    buf = io.BytesIO()
    plot_results(headline, score, verdict, color,
                 n_pct, s_pct, st_pct, explanation, save_path=buf)
    buf.seek(0)
    chart_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close('all')

    return jsonify({
        "bias_score":  score,
        "verdict":     verdict,
        "color":       color,
        "neutral_pct": n_pct,
        "slight_pct":  s_pct,
        "strong_pct":  st_pct,
        "explanation": explanation,
        "chart_b64":   chart_b64,
    })


if __name__ == '__main__':
    print("\n[✓] Server running at http://127.0.0.1:5000\n")
    app.run(debug=True)
