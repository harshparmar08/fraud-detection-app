import joblib
import pandas as pd
from flask import Flask,render_template,request
from features import add_engineered_features

app = Flask(__name__)

artifact = joblib.load("fraud_artifact.joblib")
pipeline = artifact["pipeline"]
explainer = artifact["explainer"]
feature_names = artifact["feature_names"]
threshold = artifact["threshold"]
default_num = artifact["default_row"]
default_cat = artifact["default_cats"]

preprocessor = pipeline.named_steps["preprocessor"]

def build_input_dataframe(form_data):
    row = {**default_cat, **default_num}
    row.update(form_data)
    input_df = pd.DataFrame([row])
    return add_engineered_features(input_df)

@app.route("/", methods=["GET", "POST"])
def index():
    form_data = {
        "amount_usd": 120.0,
        "account_balance_usd": 3500.0,
        "cvv_retry_count": 0,
        "merchant_risk_score": 0.20,
        "txn_count_last_24h": 2,
        "hours_since_last_txn": 24.0,
        "velocity_score": 0.25,
        "used_vpn": 0,
        "ip_country_mismatch": 0,
        "is_foreign_transaction": 0,
    }
    result = None
    if request.method == "POST":
        form_data = {
            k : type(v)(val) if(val := request.form.get(k)) else v
            for k,v in form_data.items()
        }
        input_df = build_input_dataframe(form_data)
        prob = float(pipeline.predict_proba(input_df)[0,1])

        if prob >= threshold:
            risk_level = "HIGH RISK: FRAUD FLAGGED"
            risk_class = "fraud"
        elif prob >= threshold * 0.5:
            risk_level = "MEDIUM RISK: MANUAL REVIEW REQUIRED"
            risk_class = "medium"
        else:
            risk_level = "LOW RISK: LEGITIMATE TRANSACTION"
            risk_class = "safe"

        transformed = preprocessor.transform(input_df)
        shap_vals = explainer.shap_values(transformed)[0]
        contributions = sorted(zip(feature_names,shap_vals),key= lambda x:abs(x[1]),reverse=True)[:3]
        
        top_reasons = [
                {
                    "feature": feat,
                    "impact": f"{val:+.3f}",
                    "direction": "Increases fraud risk" if val > 0 else "Decreases fraud risk"
                }
                for feat, val in contributions
        ]
        result = {
            "risk_level": risk_level,
            "risk_class": risk_class,
            "probability": round(prob * 100, 2),
            "threshold": round(threshold * 100, 2),
            "top_reasons": top_reasons
        }
    return render_template("index.html", form_data=form_data, result=result)

if __name__ == "__main__":
    app.run(debug=True)