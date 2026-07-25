from flask import Flask, render_template, request
import joblib
import pandas as pd
import os
from datetime import datetime

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# File to store submitted complaints
DATA_FILE = "submitted_complaints.csv"


def get_dashboard():
    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)
        total = len(df)
        high = len(df[df["Priority"] == "High"])
        medium = len(df[df["Priority"] == "Medium"])
        low = len(df[df["Priority"] == "Low"])
    else:
        total = high = medium = low = 0

    return total, high, medium, low


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    complaint_text = ""

    if request.method == "POST":

        complaint_text = request.form["complaint"]

        complaint_vector = vectorizer.transform([complaint_text])

        prediction = model.predict(complaint_vector)[0]

        new_data = pd.DataFrame({
            "Complaint": [complaint_text],
            "Priority": [prediction],
            "Date": [datetime.now().strftime("%d-%m-%Y %H:%M:%S")]
        })

        if os.path.exists(DATA_FILE):
            new_data.to_csv(DATA_FILE, mode="a", header=False, index=False)
        else:
            new_data.to_csv(DATA_FILE, index=False)

    total, high, medium, low = get_dashboard()

    return render_template(
        "index.html",
        prediction=prediction,
        complaint=complaint_text,
        total=total,
        high=high,
        medium=medium,
        low=low
    )


if __name__ == "__main__":
    app.run(debug=True)