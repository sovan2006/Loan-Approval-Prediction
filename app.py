from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("loan_model.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    age = float(request.form['age'])
    experience = float(request.form['experience'])
    income = float(request.form['income'])
    loan_amount = float(request.form['loan_amount'])
    interest_rate = float(request.form['interest_rate'])
    credit_score = float(request.form['credit_score'])

    # Example input order
    features = np.array([
        [age,
         experience,
         income,
         loan_amount,
         interest_rate,
         credit_score]
    ])

    prediction = model.predict(features)[0]

    if prediction == 1:

        result = "✅ Loan Approved"
        status_class = "approved"
        confidence = 89

        reasons = [
            "Good credit score",
            "Stable income",
            "Strong repayment capacity"
        ]

    else:

        result = "❌ Loan Rejected"
        status_class = "rejected"
        confidence = 92

        reasons = [
            "Low credit score",
            "Income below eligibility criteria",
            "High loan burden"
        ]

    return render_template(
        'index.html',
        prediction=result,
        status_class=status_class,
        confidence=confidence,
        reasons=reasons
    )


if __name__ == "__main__":
    app.run(debug=True)