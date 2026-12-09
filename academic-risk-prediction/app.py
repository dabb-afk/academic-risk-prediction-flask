"""Flask web application for the CS105 Student Academic Risk Prediction System."""
import logging
from flask import Flask, render_template, request

from src import risk

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-before-production"
logging.basicConfig(level=logging.INFO)


def load_everything():
    model = risk.load_model()
    data = risk.load_data()
    X_train = risk.split_data(data)[0]
    return model, data, X_train


def parse_form(form):
    values = {}
    for name in risk.FEATURES:
        raw = form.get(name, "").strip()
        if raw == "":
            values[name] = None
        elif name in risk.LIMITS:
            try:
                values[name] = float(raw)
            except ValueError:
                values[name] = raw
        elif name == "year_level":
            try:
                values[name] = int(raw)
            except ValueError:
                values[name] = raw
        else:
            values[name] = raw
    return values


@app.get("/")
def index():
    return render_template("index.html", labels=risk.LABELS,
                           choices=risk.CHOICES, limits=risk.LIMITS,
                           features=risk.FEATURES, values={})


@app.post("/predict")
def predict():
    values = parse_form(request.form)
    errors = risk.validate(values)
    if errors:
        return render_template("index.html", labels=risk.LABELS,
                               choices=risk.CHOICES, limits=risk.LIMITS,
                               features=risk.FEATURES, values=values,
                               errors=errors), 400
    try:
        model, data, X_train = load_everything()
        label, probability = risk.predict(model, values)
        factors = [
            {
                "label": risk.LABELS[name],
                "value": str(values[name]),
                "direction": "Raises risk" if effect > 0 else "Lowers risk",
                "strength": round(abs(effect), 3),
                "positive": effect > 0,
            }
            for name, effect in risk.explain(model, values, X_train)[:5]
        ]
        warnings = risk.unusual_values(values, X_train)
        return render_template(
            "result.html", label=label, probability=probability,
            factors=factors, warnings=warnings, values=values,
            labels=risk.LABELS,
        )
    except risk.ModelLoadError as error:
        logging.exception("Model loading failed")
        return render_template("error.html",
                               message=f"The prediction service is unavailable: {error}"), 503
    except Exception:
        logging.exception("Prediction failed")
        return render_template("error.html",
                               message="Something went wrong while generating the prediction. Please try again."), 500


@app.get("/about")
def about():
    try:
        model, data, _ = load_everything()
        scores = risk.test_metrics(model, data)
        confusion = scores.pop("confusion").tolist()
        metrics = [{"name": name, "value": f"{value:.4f}"} for name, value in scores.items()]
        return render_template("about.html", metrics=metrics, confusion=confusion)
    except Exception:
        logging.exception("Could not load model information")
        return render_template("error.html",
                               message="Model information is temporarily unavailable."), 503


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
