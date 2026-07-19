"""Rising Waters: a simple flood-risk prediction web application."""
from pathlib import Path

from flask import Flask, render_template, request
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "flood_risk_model.joblib"

app = Flask(__name__)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run `python train_model.py` before starting the app."
        )
    return joblib.load(MODEL_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    values = {"rainfall": "", "cloud_cover": "", "river_level": "", "humidity": ""}

    if request.method == "POST":
        values = {key: request.form.get(key, "") for key in values}
        try:
            features = np.array([[
                float(values["rainfall"]),
                float(values["cloud_cover"]),
                float(values["river_level"]),
                float(values["humidity"]),
            ]])
            if not (0 <= features[0, 0] <= 600 and 0 <= features[0, 1] <= 100
                    and 0 <= features[0, 2] <= 15 and 0 <= features[0, 3] <= 100):
                raise ValueError("Enter values within the ranges shown in the form.")

            model = load_model()
            probability = float(model.predict_proba(features)[0, 1]) * 100
            risk = "High" if probability >= 70 else "Moderate" if probability >= 35 else "Low"
            result = {"risk": risk, "probability": round(probability, 1)}
        except (ValueError, FileNotFoundError) as exc:
            error = str(exc)

    return render_template("index.html", result=result, error=error, values=values)


if __name__ == "__main__":
    app.run(debug=True)
