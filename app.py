from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# -------------------------------
# Load pickle model
# -------------------------------
with open("model/car_price_model.pkl", "rb") as file:
    model = pickle.load(file)

columns = [
    "on road old",
    "on road now",
    "years",
    "km",
    "rating",
    "condition",
    "economy",
    "top speed",
    "hp",
    "torque"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get values from HTML form
        input_data = {
            "on road old": float(request.form["on_road_old"]),
            "on road now": float(request.form["on_road_now"]),
            "years": float(request.form["years"]),
            "km": float(request.form["km"]),
            "rating": float(request.form["rating"]),
            "condition": float(request.form["condition"]),
            "economy": float(request.form["economy"]),
            "top speed": float(request.form["top_speed"]),
            "hp": float(request.form["hp"]),
            "torque": float(request.form["torque"])
        }

        # Convert to dataframe in same training column order
        input_df = pd.DataFrame([input_data])
        input_df = input_df[columns]

        # Predict current price
        prediction = model.predict(input_df)[0]

        result = f"Predicted Current Price: ₹ {prediction:,.2f}"

        return render_template("index.html", prediction=result)

    except Exception as e:
        error = f"Error: {str(e)}"
        return render_template("index.html", prediction=error)


if __name__ == "__main__":
    app.run(debug=True)