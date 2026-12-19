"""Flask web application and model dashboard for Crop Yield Prediction."""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

from src.predict import load_model, predict_yield

PROJECT_ROOT = Path(__file__).resolve().parent
METADATA_PATH = PROJECT_ROOT / "models" / "metadata.json"

app = Flask(__name__)
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()
    return _MODEL


def load_metadata() -> dict:
    with open(METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Crop Yield Prediction | ML Dashboard</title>
  <style>
    :root { --teal: #0d7377; --dark: #142850; --bg: #f4f7f9; --card: #ffffff; --border: #dce4ea; }
    body { font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: #1e293b; margin: 0; }
    header { background: linear-gradient(135deg, var(--dark), var(--teal)); color: #fff; padding: 24px 32px; }
    header h1 { margin: 0 0 6px; font-size: 1.65rem; }
    header p { margin: 0; opacity: 0.9; font-size: 0.95rem; }
    .container { max-width: 1120px; margin: 24px auto; padding: 0 16px; display: grid; grid-template-columns: 1.1fr 1fr; gap: 20px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 20px 24px; box-shadow: 0 2px 6px rgba(0,0,0,0.04); }
    h2 { margin-top: 0; color: var(--dark); font-size: 1.15rem; border-bottom: 2px solid #e6eef2; padding-bottom: 8px; }
    .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    label { display: block; font-size: 0.85rem; font-weight: 600; margin-bottom: 4px; color: #334155; }
    input, select { width: 100%; padding: 9px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.95rem; box-sizing: border-box; }
    button { margin-top: 16px; width: 100%; background: var(--teal); color: #fff; border: none; padding: 12px; font-size: 1rem; font-weight: 600; border-radius: 6px; cursor: pointer; }
    button:hover { background: #09595c; }
    .result-box { margin-top: 18px; padding: 16px; background: #e6f4f4; border-left: 4px solid var(--teal); border-radius: 6px; }
    .result-val { font-size: 1.7rem; font-weight: 700; color: var(--dark); }
    .kpi-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-bottom: 16px; }
    .kpi { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
    .kpi .label { font-size: 0.78rem; color: #64748b; text-transform: uppercase; }
    .kpi .val { font-size: 1.25rem; font-weight: 700; color: var(--teal); margin-top: 2px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid #e2e8f0; }
    th { color: var(--dark); font-weight: 600; }
    @media (max-width: 820px) { .container { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>Crop Yield Prediction Dashboard</h1>
    <p>Advanced Data Science &amp; Machine Learning Project | Tuned Random Forest Regressor (Test R&sup2; = {{ meta.final_metrics.test.r2 }})</p>
  </header>
  <main class="container">
    <section class="card">
      <h2>Predict Crop Yield</h2>
      <form method="post">
        <div class="form-grid">
          <div>
            <label for="area">Country (Area)</label>
            <select id="area" name="area" required>
              {% for a in meta.areas %}
              <option value="{{ a }}" {% if form_vals.area == a %}selected{% endif %}>{{ a }}</option>
              {% endfor %}
            </select>
          </div>
          <div>
            <label for="item">Crop (Item)</label>
            <select id="item" name="item" required>
              {% for it in meta['items'] %}
              <option value="{{ it }}" {% if form_vals.item == it %}selected{% endif %}>{{ it }}</option>
              {% endfor %}
            </select>
          </div>
          <div>
            <label for="year">Year</label>
            <input id="year" name="year" type="number" min="1990" max="2035" value="{{ form_vals.year }}" required>
          </div>
          <div>
            <label for="rainfall">Avg Rainfall (mm/year)</label>
            <input id="rainfall" name="rainfall" type="number" step="0.1" min="0" value="{{ form_vals.rainfall }}" required>
          </div>
          <div>
            <label for="pesticides">Pesticides (tonnes)</label>
            <input id="pesticides" name="pesticides" type="number" step="0.01" min="0" value="{{ form_vals.pesticides }}" required>
          </div>
          <div>
            <label for="temp">Avg Temperature (&deg;C)</label>
            <input id="temp" name="temp" type="number" step="0.01" min="-10" max="50" value="{{ form_vals.temp }}" required>
          </div>
        </div>
        <button type="submit">Predict Yield</button>
      </form>
      {% if prediction is not none %}
      <div class="result-box">
        <div>Predicted Crop Yield for <strong>{{ form_vals.item }}</strong> in <strong>{{ form_vals.area }}</strong> ({{ form_vals.year }}):</div>
        <div class="result-val">{{ "{:,.2f}".format(prediction) }} hg/ha</div>
        <div>Equivalent: <strong>{{ "{:.2f}".format(prediction / 10000.0) }} tonnes/ha</strong></div>
      </div>
      {% endif %}
    </section>

    <section class="card">
      <h2>Untouched Test Set Performance</h2>
      <div class="kpi-grid">
        <div class="kpi"><div class="label">Test R&sup2;</div><div class="val">{{ meta.final_metrics.test.r2 }}</div></div>
        <div class="kpi"><div class="label">Test RMSE</div><div class="val">{{ "{:,.1f}".format(meta.final_metrics.test.rmse) }} hg/ha</div></div>
        <div class="kpi"><div class="label">Test MAE</div><div class="val">{{ "{:,.1f}".format(meta.final_metrics.test.mae) }} hg/ha</div></div>
        <div class="kpi"><div class="label">Clean Dataset Rows</div><div class="val">{{ "{:,}".format(meta.dataset_rows) }}</div></div>
      </div>
      <h2>Candidate Model Comparison (Validation)</h2>
      <table>
        <thead>
          <tr><th>Model</th><th>Train R&sup2;</th><th>Val R&sup2;</th><th>Val RMSE</th></tr>
        </thead>
        <tbody>
          {% for row in meta.candidate_comparison %}
          <tr>
            <td>{{ row.model }}</td>
            <td>{{ row.train_r2 }}</td>
            <td>{{ row.val_r2 }}</td>
            <td>{{ "{:,.1f}".format(row.val_rmse) }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </section>
  </main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    meta = load_metadata()
    form_vals = {
        "area": "India",
        "item": "Wheat",
        "year": 2013,
        "rainfall": 1083.0,
        "pesticides": 45000.0,
        "temp": 24.5,
    }
    prediction = None
    if request.method == "POST":
        form_vals = {
            "area": request.form["area"],
            "item": request.form["item"],
            "year": int(request.form["year"]),
            "rainfall": float(request.form["rainfall"]),
            "pesticides": float(request.form["pesticides"]),
            "temp": float(request.form["temp"]),
        }
        prediction = predict_yield(
            area=form_vals["area"],
            item=form_vals["item"],
            year=form_vals["year"],
            average_rain_fall_mm_per_year=form_vals["rainfall"],
            pesticides_tonnes=form_vals["pesticides"],
            avg_temp=form_vals["temp"],
            model=get_model(),
        )
    return render_template_string(HTML_TEMPLATE, meta=meta, form_vals=form_vals, prediction=prediction)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    pred = predict_yield(
        area=payload["area"],
        item=payload["item"],
        year=int(payload["year"]),
        average_rain_fall_mm_per_year=float(payload["average_rain_fall_mm_per_year"]),
        pesticides_tonnes=float(payload["pesticides_tonnes"]),
        avg_temp=float(payload["avg_temp"]),
        model=get_model(),
    )
    return jsonify({"predicted_hg_per_ha": pred, "predicted_tonnes_per_ha": round(pred / 10000.0, 4)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
