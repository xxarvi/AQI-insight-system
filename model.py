"""Person 3: forecast tomorrow's AQI.  Run: python model.py

Train up to 2017, choose the model on 2018, retrain up to 2018,
test on 2019, and report 2020 (lockdown year) separately.
"""
import sqlite3

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DB, MODEL_FILE = "aqi.db", "model.joblib"
NUMERIC = ["pm25", "pm10", "no2", "aqi", "aqi_yesterday", "aqi_2days_ago", "aqi_avg7"]
CATEGORICAL = ["city", "month"]
FEATURES = NUMERIC + CATEGORICAL


def category(aqi):
    value = round(float(aqi))
    for limit, name in [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
                        (300, "Poor"), (400, "Very Poor")]:
        if value <= limit:
            return name
    return "Severe"


def load():
    con = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM features", con)
    con.close()
    return df


def make_model(estimator):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def scores(actual, predicted):
    return {
        "MAE": round(mean_absolute_error(actual, predicted), 2),
        "R2": round(r2_score(actual, predicted), 3),
        "Category accuracy": round(accuracy_score(
            [category(v) for v in actual], [category(v) for v in predicted]), 3),
    }


def main():
    # Needs today's AQI (for the baseline) and tomorrow's AQI (the answer)
    df = load().dropna(subset=["aqi", "aqi_tomorrow"])
    year = df["target_date"].str[:4].astype(int)
    train_early, valid = df[year <= 2017], df[year == 2018]
    train, test, lockdown = df[year <= 2018], df[year == 2019], df[year == 2020]
    if train_early.empty or valid.empty or test.empty:
        raise SystemExit("Need data up to 2017, plus 2018 and 2019.")

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=5, random_state=42, n_jobs=-1),
    }
    valid_mae = {}
    for name, est in candidates.items():
        m = make_model(est).fit(train_early[FEATURES], train_early["aqi_tomorrow"])
        valid_mae[name] = mean_absolute_error(valid["aqi_tomorrow"], m.predict(valid[FEATURES]))
    best = min(valid_mae, key=valid_mae.get)

    fitted = {n: make_model(e).fit(train[FEATURES], train["aqi_tomorrow"])
              for n, e in candidates.items()}

    rows, predictions = [], []
    for period, part in [("2019 test", test), ("2020 lockdown year", lockdown)]:
        if part.empty:
            continue
        outputs = {"Baseline (tomorrow = today)": part["aqi"].to_numpy()}
        outputs.update({n: m.predict(part[FEATURES]) for n, m in fitted.items()})
        for name, pred in outputs.items():
            rows.append({"period": period, "model": name, **scores(part["aqi_tomorrow"], pred)})
        predictions.append(pd.DataFrame({
            "city": part["city"], "date": part["target_date"],
            "actual": part["aqi_tomorrow"], "predicted": np.round(outputs[best], 1)}))

    results = pd.DataFrame(rows)
    predictions = pd.concat(predictions)
    con = sqlite3.connect(DB)
    predictions.to_sql("predictions", con, if_exists="replace", index=False)
    con.close()
    results.to_csv("model_scores.csv", index=False)

    imp = permutation_importance(fitted[best], test[FEATURES], test["aqi_tomorrow"],
                                 scoring="neg_mean_absolute_error",
                                 n_repeats=3, random_state=42)
    importance = pd.Series(imp.importances_mean, index=FEATURES).sort_values(ascending=False)
    joblib.dump({"model": fitted[best], "name": best, "importance": importance}, MODEL_FILE)

    shown = predictions[predictions["date"].str.startswith("2019")]
    plt.figure(figsize=(6, 6))
    plt.scatter(shown["actual"], shown["predicted"], s=5, alpha=0.3)
    top = max(shown["actual"].max(), shown["predicted"].max())
    plt.plot([0, top], [0, top], "r--")
    plt.xlabel("Actual AQI")
    plt.ylabel("Predicted AQI")
    plt.title(f"2019: actual vs predicted ({best})")
    plt.tight_layout()
    plt.savefig("chart_actual_vs_predicted.png", dpi=150)
    plt.close()

    print(results.to_string(index=False))
    print(f"\nModel used by the website: {best} (chosen on 2018 data)")


def predict(city, date, bundle=None):
    """Forecast AQI for the day AFTER `date`. Returns None if that day has no AQI."""
    bundle = bundle or joblib.load(MODEL_FILE)
    con = sqlite3.connect(DB)
    row = pd.read_sql("SELECT * FROM features WHERE city = ? AND date = ?",
                      con, params=(city, str(date)))
    con.close()
    if row.empty or pd.isna(row.loc[0, "aqi"]):
        return None
    for col in NUMERIC:
        row[col] = pd.to_numeric(row[col])
    value = max(0.0, float(bundle["model"].predict(row[FEATURES])[0]))
    return {"aqi": round(value), "category": category(value)}


if __name__ == "__main__":
    main()
