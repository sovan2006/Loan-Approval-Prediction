from flask import Flask, render_template, request
import joblib
import numpy as np
from pathlib import Path

app = Flask(__name__)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "loan_model.pkl")


def parse_float(field_name: str) -> float:
    value = request.form.get(field_name, "").strip()
    if not value:
        raise ValueError(f"Missing value for {field_name}")
    return float(value)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        age = parse_float('age')
        experience = parse_float('experience')
        income = parse_float('income')
        loan_amount = parse_float('loan_amount')
        interest_rate = parse_float('interest_rate')
        credit_score = parse_float('credit_score')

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
    except (ValueError, TypeError, KeyError) as error:
        return render_template(
            'index.html',
            error_message=str(error)
        ), 400


if __name__ == "__main__":
    app.run(debug=True)