"""Person 2: SQL analysis and lockdown study.  Run: python analysis.py"""
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DB = "aqi.db"

TOP_CITIES = """
SELECT c.city, ROUND(AVG(r.aqi), 1) AS avg_aqi, COUNT(r.aqi) AS days
FROM readings r JOIN cities c USING (city_id)
GROUP BY c.city HAVING COUNT(r.aqi) >= 100
ORDER BY avg_aqi DESC LIMIT 10
"""

MONTHLY = """
SELECT c.city, strftime('%Y-%m', r.date) AS month, ROUND(AVG(r.aqi), 1) AS avg_aqi
FROM readings r JOIN cities c USING (city_id)
WHERE r.aqi IS NOT NULL
GROUP BY c.city, month ORDER BY c.city, month
"""

SEVERE_DAYS = """
SELECT c.city, COUNT(*) AS severe_days
FROM readings r JOIN cities c USING (city_id)
JOIN aqi_categories k ON ROUND(r.aqi) BETWEEN k.low AND k.high
WHERE k.name = 'Severe'
GROUP BY c.city ORDER BY severe_days DESC
"""

# Same calendar window (25 Mar - 30 Jun, 98 days) in 2018, 2019 and 2020.
# Only cities with at least 60 days of AQI in all three years are compared.
LOCKDOWN = """
WITH w AS (
    SELECT city_id, strftime('%Y', date) AS year, pm25, pm10, no2, aqi
    FROM readings
    WHERE strftime('%m-%d', date) BETWEEN '03-25' AND '06-30'
      AND strftime('%Y', date) IN ('2018', '2019', '2020')
), ok AS (
    SELECT city_id FROM (
        SELECT city_id, year FROM w GROUP BY city_id, year HAVING COUNT(aqi) >= 60
    ) GROUP BY city_id HAVING COUNT(*) = 3
)
SELECT c.city, w.year, AVG(w.aqi) AS aqi, AVG(w.pm25) AS pm25,
       AVG(w.pm10) AS pm10, AVG(w.no2) AS no2
FROM w JOIN ok USING (city_id) JOIN cities c USING (city_id)
GROUP BY c.city, w.year ORDER BY c.city, w.year
"""


def query(sql):
    con = sqlite3.connect(DB)
    result = pd.read_sql(sql, con)
    con.close()
    return result


def lockdown_change():
    """Percent change in each measure: 2020 vs the average of 2018 and 2019."""
    df = query(LOCKDOWN)
    if df.empty:
        return df, df
    before = df[df.year != "2020"].groupby("city")[["aqi", "pm25", "pm10", "no2"]].mean()
    during = df[df.year == "2020"].set_index("city")[["aqi", "pm25", "pm10", "no2"]]
    return df, ((during - before) / before * 100).round(1)


def main():
    top = query(TOP_CITIES)
    print("\nTop 10 most polluted cities\n", top.to_string(index=False))
    print("\nSevere days per city\n", query(SEVERE_DAYS).head(10).to_string(index=False))
    query(MONTHLY).to_csv("monthly_average.csv", index=False)

    top.plot.barh(x="city", y="avg_aqi", legend=False, figsize=(9, 5))
    plt.gca().invert_yaxis()
    plt.title("Most polluted cities (average AQI)")
    plt.tight_layout()
    plt.savefig("chart_top_cities.png", dpi=150)
    plt.close()

    df, change = lockdown_change()
    if df.empty:
        print("\nNot enough 2018-2020 data for the lockdown study.")
        return
    df.pivot(index="city", columns="year", values="aqi").plot.bar(figsize=(11, 5))
    plt.ylabel("Average AQI")
    plt.title("25 March to 30 June: 2018 vs 2019 vs 2020")
    plt.tight_layout()
    plt.savefig("chart_lockdown.png", dpi=150)
    plt.close()

    print("\nLockdown: % change in 2020 vs 2018-19 average\n", change.to_string())
    print("\nMedian change across cities (%)\n", change.median().round(1).to_string())
    print("\nNote: weather also affects pollution, so not all change is due to the lockdown.")


if __name__ == "__main__":
    main()
