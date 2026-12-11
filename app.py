"""Person 4: the website.  Run: streamlit run app.py"""
import calendar
import os

import joblib
import pandas as pd
import streamlit as st

from analysis import SEVERE_DAYS, TOP_CITIES, lockdown_change, query
from model import MODEL_FILE, category, predict

st.set_page_config(page_title="AQI Insight System", layout="wide")
st.title("AQI Insight System")

if not (os.path.exists("aqi.db") and os.path.exists(MODEL_FILE)):
    st.error("First run: python build_db.py, then python model.py")
    st.stop()

bundle = joblib.load(MODEL_FILE)
data = query("""SELECT c.city, r.date, r.pm25, r.pm10, r.no2, r.aqi
                FROM readings r JOIN cities c USING (city_id)""")
data["date"] = pd.to_datetime(data["date"])
advice = dict(query("SELECT name, advice FROM aqi_categories").values)

city = st.sidebar.selectbox("City", sorted(data.loc[data.aqi.notna(), "city"].unique()))
city_data = data[data.city == city].sort_values("date")
valid = city_data.dropna(subset=["aqi"])

forecast_tab, stats_tab, lockdown_tab, model_tab = st.tabs(
    ["Forecast", "City and month", "Lockdown study", "Model scores"])

with forecast_tab:
    day = st.date_input("Today's date (forecast is for the next day)",
                        value=valid.date.max().date(),
                        min_value=valid.date.min().date(),
                        max_value=valid.date.max().date(), key=f"day_{city}")
    result = predict(city, day, bundle)
    if result is None:
        st.warning("No AQI recorded for this date. Pick another.")
    else:
        today = valid[valid.date == pd.Timestamp(day)].iloc[0]
        next_day = pd.Timestamp(day) + pd.Timedelta(days=1)
        a, b, c = st.columns(3)
        a.metric("AQI today", f"{today.aqi:.0f}", category(today.aqi), delta_color="off")
        b.metric("Forecast for next day", result["aqi"], result["category"], delta_color="off")
        actual = valid[valid.date == next_day]
        c.metric("What actually happened",
                 f"{actual.aqi.iloc[0]:.0f}" if len(actual) else "Not recorded")
        st.info(advice[result["category"]])
        if next_day.year <= 2018:
            st.caption("This date was used to train the model, so it looks better than a real forecast.")

        # Indian 24-hour air quality limits, in micrograms per cubic metre
        limits = {"PM2.5": (today.pm25, 60), "PM10": (today.pm10, 100), "NO2": (today.no2, 80)}
        ratios = {k: v / lim for k, (v, lim) in limits.items() if pd.notna(v)}
        if ratios:
            main = max(ratios, key=ratios.get)
            st.write(f"**Highest pollutant today:** {main}, "
                     f"{ratios[main]:.1f} times its daily limit (of PM2.5, PM10 and NO2).")

    st.subheader("What the model relies on most")
    st.bar_chart(bundle["importance"].head(6))

with stats_tab:
    month = st.selectbox("Month", range(1, 13), format_func=lambda m: calendar.month_name[m])
    chosen = valid[valid.date.dt.month == month]
    if chosen.empty:
        st.warning("No data for this month.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Average AQI", f"{chosen.aqi.mean():.0f}")
        b.metric("Best day", f"{chosen.aqi.min():.0f}")
        c.metric("Worst day", f"{chosen.aqi.max():.0f}")
        d.metric("Severe days", int((chosen.aqi.round() > 400).sum()))
        st.write("Average AQI for this month, by year")
        yearly = chosen.groupby(chosen.date.dt.year.astype(str)).aqi.mean()
        st.bar_chart(yearly)
    st.subheader(f"AQI trend in {city}")
    st.line_chart(city_data.set_index("date").aqi)
    st.subheader("Most polluted cities")
    st.bar_chart(query(TOP_CITIES).set_index("city").avg_aqi)
    st.subheader("Severe days per city")
    st.dataframe(query(SEVERE_DAYS), hide_index=True)

with lockdown_tab:
    df, change = lockdown_change()
    st.write("25 March to 30 June, comparing 2020 with 2018 and 2019.")
    if df.empty:
        st.warning("Not enough data for this comparison.")
    else:
        st.bar_chart(df.pivot(index="city", columns="year", values="aqi"), stack=False)
        st.write("Percent change in 2020 vs the 2018-19 average (negative means cleaner)")
        st.dataframe(change)
        st.caption("Weather and long-term trends also matter, so not all change is due to the lockdown.")

with model_tab:
    st.write(f"Model used for forecasts: **{bundle['name']}**")
    st.dataframe(pd.read_csv("model_scores.csv"), hide_index=True)
    st.caption("MAE: average error in AQI points (lower is better). R2: closer to 1 is better.")
    if os.path.exists("chart_actual_vs_predicted.png"):
        st.image("chart_actual_vs_predicted.png", width=500)
