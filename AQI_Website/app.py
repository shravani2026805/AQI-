from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

def get_aqi_category(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 200:
        return "Poor"
    elif aqi <= 300:
        return "Very Poor"
    else:
        return "Severe"

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""
    category = ""

    if request.method == "POST":
        pm25 = float(request.form["pm25"])
        pm10 = float(request.form["pm10"])
        no2 = float(request.form["no2"])
        so2 = float(request.form["so2"])
        co = float(request.form["co"])
        o3 = float(request.form["o3"])

        data = np.array([[pm25, pm10, no2, so2, co, o3]])
        data = scaler.transform(data)

        prediction = round(model.predict(data)[0], 2)
        category = get_aqi_category(prediction)

    return render_template(
        "index.html",
        prediction=prediction,
        category=category
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
