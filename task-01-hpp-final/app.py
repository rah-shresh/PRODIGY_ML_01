import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Load trained model
model = joblib.load("house_price_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    sqft = float(request.form["sqft"])
    bedrooms = int(request.form["bedrooms"])
    bathrooms = int(request.form["bathrooms"])

    prediction = model.predict([[sqft, bedrooms, bathrooms]])

    return render_template(
        "index.html",
        prediction_text=f"Estimated House Price: ${prediction[0]:,.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)