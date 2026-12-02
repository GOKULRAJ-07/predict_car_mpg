import os
import pickle

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Use the app's own folder, so it works no matter where it is started from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "indian_mileage_model.pkl")

# Load the trained model once when the server starts (made by train_model.py)
with open(MODEL_FILE, "rb") as f:
    model = pickle.load(f)

# Number inputs: (label, min, max) - ranges match the Indian cars the model learned from
NUMBER_FIELDS = {
    "engine_cc": ("Engine capacity", 600, 3000),
    "cylinders": ("Cylinders", 3, 4),
    "power_bhp": ("Power", 40, 250),
    "kerb_weight_kg": ("Kerb weight", 600, 2500),
}
CHOICE_FIELDS = {
    "fuel": ["Petrol", "Diesel", "CNG"],
    "transmission": ["Manual", "Automatic"],
}
FEATURES = list(NUMBER_FIELDS) + list(CHOICE_FIELDS)

KMPL_TO_MPG = 2.352  # 1 km/l = 2.352 miles per US gallon


def read_form(form):
    values = {}
    for name, (label, low, high) in NUMBER_FIELDS.items():
        try:
            num = float(form[name])
        except (KeyError, ValueError):
            raise ValueError(f"{label}: please enter a number.")
        if not low <= num <= high:
            raise ValueError(f"{label} must be between {low} and {high}.")
        values[name] = num
    for name, options in CHOICE_FIELDS.items():
        if form.get(name) not in options:
            raise ValueError(f"Please choose a valid {name}.")
        values[name] = form[name]
    return values


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    values = {}

    if request.method == "POST":
        try:
            values = read_form(request.form)
            X = pd.DataFrame([values], columns=FEATURES)
            kmpl = float(model.predict(X)[0])
            is_cng = values["fuel"] == "CNG"
            result = {
                "kmpl": round(kmpl, 1),
                "unit": "km/kg" if is_cng else "km/l",
                "mpg": None if is_cng else round(kmpl * KMPL_TO_MPG, 1),
            }
        except ValueError as e:
            error = str(e)

    return render_template("index.html", result=result, error=error, values=values)


if __name__ == "__main__":
    # Local run only. Online (Render), gunicorn starts the app instead.
    port = int(os.environ.get("PORT", 5000))
    try:
        from waitress import serve   # production server, no red warning
        print(f"Running on http://127.0.0.1:{port}")
        serve(app, host="0.0.0.0", port=port)
    except ImportError:
        app.run(host="0.0.0.0", port=port, debug=False)
