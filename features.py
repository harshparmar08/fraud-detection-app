RISK_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

def add_engineered_features(df):
    df["amount_to_balance_ratio"] = df["amount_usd"] / (df["account_balance_usd"] + 1.0)
    df["txn_velocity_ratio"] = df["txn_count_last_24h"] / (df["hours_since_last_txn"] + 0.1)
    df["total_risk_flags"] = df[RISK_COLS].sum(axis=1)
    return df