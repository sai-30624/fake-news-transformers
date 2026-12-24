"""Fake news detection API.

    uvicorn api.main:app --reload      ->  http://127.0.0.1:8000  (web page)  and  /docs
"""
from __future__ import annotations

import os
import sys
import time

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fakenews.data import clean_text  # noqa: E402
from fakenews.explain import explain, highlight_html  # noqa: E402
from fakenews.predict import load_predictor  # noqa: E402

MODEL_NAME, PREDICT = load_predictor(os.getenv("MODEL_KIND", "auto"))
app = FastAPI(title="Fake News Detector", version="1.0.0",
              description="Classifies a news article as REAL or FAKE with a fine-tuned transformer and shows which words drove the decision.")


class Article(BaseModel):
    text: str = Field(..., min_length=20, examples=["BREAKING!!! Insiders reveal the ministry is hiding a miracle cure..."])


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/predict")
def predict(a: Article):
    t0 = time.perf_counter()
    text = clean_text(a.text)
    r = explain(text, PREDICT)
    r["model"] = MODEL_NAME
    r["highlighted_html"] = highlight_html(text, r)
    r["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return r


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Fake News Detector</title>
<style>body{font-family:system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 16px;color:#222}
textarea{width:100%;height:180px;font-size:15px;padding:10px;border-radius:8px;border:1px solid #bbb}
button{margin-top:10px;padding:10px 22px;font-size:15px;border:0;border-radius:8px;background:#1a56db;color:#fff;cursor:pointer}
#out{margin-top:24px}.badge{font-size:26px;font-weight:700}.box{line-height:1.7;padding:12px;border:1px solid #ddd;border-radius:8px}</style></head>
<body><h1>Fake News Detector</h1><p>Paste a news article. Red words pushed the model towards <b>fake</b>, green towards <b>real</b>.</p>
<textarea id="t"></textarea><br><button onclick="go()">Check article</button><div id="out"></div>
<script>
async function go(){const o=document.getElementById('out');o.textContent='Checking...';
try{const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:document.getElementById('t').value})});
const d=await r.json();if(!r.ok){o.textContent='Please paste at least a few sentences.';return}
const c=d.label==='FAKE'?'#d93025':'#1e8e3e';
o.innerHTML=`<div class="badge" style="color:${c}">${d.label}</div><p>Probability fake: ${(d.prob_fake*100).toFixed(1)}% · model: ${d.model} · ${d.latency_ms} ms</p><div class="box">${d.highlighted_html}</div>`;
}catch(e){o.textContent='Could not reach the API.'}}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE
