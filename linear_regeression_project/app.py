from flask import Flask, render_template, request
import pickle
import pandas as pd

# Create Flask app
app = Flask(__name__)

# Load the trained model
with open("linear_model.pkl", "rb") as file:
    model = pickle.load(file)

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get user inputs from form
        tv = float(request.form["TV"])
        radio = float(request.form["Radio"])
        newspaper = float(request.form["Newspaper"])

        # Create DataFrame (same structure as training)
        input_data = pd.DataFrame([[tv, radio, newspaper]],
                                  columns=["TV", "Radio", "Newspaper"])

        # Predict
        prediction = model.predict(input_data)[0]

        return render_template("index.html",
                               prediction_text=f"Predicted Sales: {round(prediction,2)} Units")

    except:
        return render_template("index.html",
                               prediction_text="⚠️ Please enter valid numbers!")

# Run the app
if __name__ == "__main__":
    app.run(debug=True)
