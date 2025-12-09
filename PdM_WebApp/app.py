from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__, template_folder='templates')

model = joblib.load("models/rf_pdm_model.joblib")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    volt = float(request.form['volt'])
    rotate = float(request.form['rotate'])
    pressure = float(request.form['pressure'])
    vibration = float(request.form['vibration'])

    input_data = np.array([[volt, rotate, pressure, vibration]])
    prediction = model.predict(input_data)[0]

    result = "⚠ Machine Failure Expected!" if prediction == 1 else "✔ Machine is Healthy."

    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)

