from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model_diabetes.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    data = [
        float(request.form["Pregnancies"]),
        float(request.form["Glucose"]),
        float(request.form["BloodPressure"]),
        float(request.form["SkinThickness"]),
        float(request.form["Insulin"]),
        float(request.form["BMI"]),
        float(request.form["DPF"]),
        float(request.form["Age"])
    ]

    prediction = model.predict([data])

    if prediction[0] == 1:
        hasil = "⚠ POSITIF DIABETES"
        warna = "danger"
    else:
        hasil = "✅ NEGATIF DIABETES"
        warna = "success"

    return render_template(
        "index.html",
        prediction=hasil,
        warna=warna
    )

if __name__ == "__main__":
    app.run(debug=True)