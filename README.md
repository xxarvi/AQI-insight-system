# AQI Insight System

Forecasts tomorrow's air quality, studies the 2020 lockdown, and gives health advice.

## Run it
1. Put `city_day.csv` (Kaggle, "Air Quality Data in India") in this folder.
2. Run these in order:

```
pip install -r requirements.txt
python build_db.py
python analysis.py
python model.py
streamlit run app.py
```

## Who explains what
| Person | File | Be ready to answer |
|---|---|---|
| 1 | build_db.py | Why three tables? How does the `features` view get yesterday's AQI? |
| 2 | analysis.py | Why compare the same dates? Why only cities with data in all three years? |
| 3 | model.py | Why forecast tomorrow? Why split by year? Did we beat the baseline? |
| 4 | app.py | What does each tab show? |

## Key points for the viva
- AQI is calculated from pollutants, so we forecast the **next day** instead of recomputing today.
- The baseline "tomorrow = today" shows whether the model adds anything.
- The category comes from the predicted AQI value, not from a separate classifier.
- Lockdown differences are observations; weather also plays a part.
