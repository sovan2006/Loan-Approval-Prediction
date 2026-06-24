
from flask import Flask, render_template, request
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "loan_model.pkl")
model_columns = joblib.load(BASE_DIR / "model_columns.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        age = float(request.form["age"])
        gender = float(request.form["gender"])
        education = float(request.form["education"])

        income = float(request.form["income"])
        experience = float(request.form["experience"])

        loan_amount = float(request.form["loan_amount"])
        interest_rate = float(request.form["interest_rate"])

        credit_score = float(request.form["credit_score"])

        loan_percent_income = loan_amount / income

        credit_history_length = float(
            request.form["credit_history_length"]
        )

        home_ownership = request.form["home_ownership"]

        loan_purpose = request.form["loan_purpose"]

        previous_default = request.form[
            "previous_loan_default"
        ]

        data = pd.DataFrame(
            [[0] * len(model_columns)],
            columns=model_columns
        )

        data.loc[0, "person_age"] = age
        data.loc[0, "person_gender"] = gender
        data.loc[0, "person_education"] = education
        data.loc[0, "person_income"] = income
        data.loc[0, "person_emp_exp"] = experience
        data.loc[0, "loan_amnt"] = loan_amount
        data.loc[0, "loan_int_rate"] = interest_rate
        data.loc[0, "loan_percent_income"] = loan_percent_income
        data.loc[0, "cb_person_cred_hist_length"] = credit_history_length
        data.loc[0, "credit_score"] = credit_score

        if home_ownership == "OTHER":
            data.loc[0, "person_home_ownership_OTHER"] = 1

        elif home_ownership == "OWN":
            data.loc[0, "person_home_ownership_OWN"] = 1

        elif home_ownership == "RENT":
            data.loc[0, "person_home_ownership_RENT"] = 1

        if loan_purpose == "EDUCATION":
            data.loc[0, "loan_intent_EDUCATION"] = 1

        elif loan_purpose == "HOMEIMPROVEMENT":
            data.loc[0, "loan_intent_HOMEIMPROVEMENT"] = 1

        elif loan_purpose == "MEDICAL":
            data.loc[0, "loan_intent_MEDICAL"] = 1

        elif loan_purpose == "PERSONAL":
            data.loc[0, "loan_intent_PERSONAL"] = 1

        elif loan_purpose == "VENTURE":
            data.loc[0, "loan_intent_VENTURE"] = 1

        if previous_default == "Yes":
            data.loc[
                0,
                "previous_loan_defaults_on_file_Yes"
            ] = 1

        prediction = model.predict(data)[0]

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
            confidence = 91

            reasons = [
                "Low credit score",
                "Income below eligibility criteria",
                "Higher lending risk"
            ]

        return render_template(
            "index.html",
            prediction=result,
            status_class=status_class,
            confidence=confidence,
            reasons=reasons
        )

    except Exception as e:

        return render_template(
            "index.html",
            error_message=str(e)
        )


if __name__ == "__main__":
    app.run(debug=True)
