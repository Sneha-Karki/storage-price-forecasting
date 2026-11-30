'''
Final Project Source Code
Student: Sneha Karki
Class: Grad- Data Science
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA


# Loading data
url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PCU3341123341121"

df = pd.read_csv(url, parse_dates=["observation_date"],
                 index_col="observation_date")

ppi = df.iloc[:, 0].dropna()


# Price history in log scale
fig, ax = plt.subplots(figsize=(11, 4.5))

ax.plot(ppi.index, ppi, color="black", linewidth=2)
ax.set_yscale("log")
ax.set_yticks([40, 100, 400, 1000])
ax.yaxis.set_major_formatter(plt.ScalarFormatter())
ax.set_title("Computer storage device price index, 1992-2026",
             fontweight="bold")
ax.set_ylabel("Index (log scale)")
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("ppi_history.png", dpi=200)


# Monthly percentage change
pct = ppi.pct_change() * 100

# Red for increase and blue for decrease
colors = []

for v in pct.fillna(0):
    if v > 0:
        colors.append("#d9534f")
    else:
        colors.append("#3b7dd8")

fig, ax = plt.subplots(figsize=(11, 4))

ax.bar(pct.index, pct, width=25, color=colors)
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_title("Monthly % change in storage price index",
             fontweight="bold")
ax.set_ylabel("% change")
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("monthly_change.png", dpi=200)


# Feature engineering

# Calculate monthly log changes
change = np.log(ppi).diff()

# Use changes from the last 6 months as features
data = pd.DataFrame()
features = []

for i in range(6):
    col = f"lag{i}"
    data[col] = change.shift(i)
    features.append(col)

# Target is the next month's log change
data["y"] = change.shift(-1)
data = data.dropna()


# Training and testing periods
train_start = "2012-01-01"

# December 2023 is used to predict January 2024
test_rows = data.index[data.index >= "2023-12-01"]


# Evaluation metrics
def metrics(actual, pred):
    actual = np.array(actual)
    pred = np.array(pred)

    error = pred - actual

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    mape = np.mean(np.abs(error) / actual) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE %": mape
    }


# Walk forward testing
preds = {
    "Naive": [],
    "Linear Regression": [],
    "Random Forest": [],
    "ARIMA": []
}

months = []
actual = []

for t in test_rows:

    # Only use data available before the prediction
    train = data[(data.index < t) &
                 (data.index >= train_start)]

    x_train = train[features]
    y_train = train["y"]

    x_now = data.loc[[t], features]
    price_now = ppi[t]

    # Linear regression
    lr = LinearRegression()
    lr.fit(x_train, y_train)

    # Random forest
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=3,
        random_state=42
    )

    rf.fit(x_train, y_train)

    # ARIMA model
    arima_data = np.log(ppi[train_start:t]).values

    arima = ARIMA(arima_data, order=(1, 1, 0))
    arima = arima.fit()

    # Naive prediction uses the current month's price
    preds["Naive"].append(price_now)

    # Convert predicted log changes back to price index values
    lr_change = lr.predict(x_now)[0]
    lr_price = price_now * np.exp(lr_change)

    rf_change = rf.predict(x_now)[0]
    rf_price = price_now * np.exp(rf_change)

    arima_price = np.exp(arima.forecast(1)[0])

    preds["Linear Regression"].append(lr_price)
    preds["Random Forest"].append(rf_price)
    preds["ARIMA"].append(arima_price)

    # Actual price for the following month
    next_month = t + pd.DateOffset(months=1)

    months.append(next_month)
    actual.append(ppi[next_month])


# Results table
results = {}

for name in preds:
    results[name] = metrics(actual, preds[name])

results = pd.DataFrame(results).T
results = results.round(2)

print("\nTest results (Jan 2024 - end):")
print(results)


# Ablation study for Random Forest

# Train once before the test period
train = data[(data.index < test_rows[0]) &
             (data.index >= train_start)]

test = data.loc[test_rows]
test_actual = ppi.shift(-1).loc[test_rows]


def rf_test_rmse(cols):

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=3,
        random_state=42
    )

    rf.fit(train[cols], train["y"])

    predicted_change = rf.predict(test[cols])
    predicted_price = ppi.loc[test_rows] * np.exp(predicted_change)

    result = metrics(test_actual, predicted_price)

    return result["RMSE"]


# RMSE using all features
full = rf_test_rmse(features)

rows = [{
    "removed": "(none - all features)",
    "RMSE": full,
    "change vs full": 0.0
}]

# Remove one feature at a time
for f in features:

    remaining_features = []

    for col in features:
        if col != f:
            remaining_features.append(col)

    r = rf_test_rmse(remaining_features)

    rows.append({
        "removed": f,
        "RMSE": r,
        "change vs full": r - full
    })

ablation = pd.DataFrame(rows)
ablation = ablation.round(3)

print("\nAblation (Random Forest, test RMSE; positive change = feature was useful):")
print(ablation.to_string(index=False))


# Plot actual prices and model predictions
fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(months, actual, color="black",
        linewidth=3, label="Actual")

ax.plot(months, preds["Naive"], "--",
        color="gray", label="Naive")

for name in ["Linear Regression", "Random Forest", "ARIMA"]:
    ax.plot(months, preds[name], marker="o", ms=3, label=name)

ax.set_title("Forecasts vs actual (test period)",
             fontweight="bold")
ax.set_ylabel("Price index")
ax.legend(frameon=False, ncol=5, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("forecasts_vs_actual.png", dpi=200)


# Plot ablation results
names = {
    "lag0": "change this month",
    "lag1": "change 1 month ago",
    "lag2": "change 2 months ago",
    "lag3": "change 3 months ago",
    "lag4": "change 4 months ago",
    "lag5": "change 5 months ago"
}

abl = ablation[ablation["removed"].isin(names)].copy()

abl["label"] = abl["removed"].map(names)
abl = abl.sort_values("change vs full")

# Red means removing the feature increased the error
colors = []

for v in abl["change vs full"]:
    if v > 0:
        colors.append("#d9534f")
    else:
        colors.append("#3b7dd8")

fig, ax = plt.subplots(figsize=(9, 4.5))

ax.barh(abl["label"], abl["change vs full"], color=colors)
ax.axvline(0, color="gray", linewidth=1)

# Display RMSE changes on the bars
for i, v in enumerate(abl["change vs full"]):

    if v > 0:
        alignment = "left"
    else:
        alignment = "right"

    ax.text(v, i, f" {v:+.3f} ",
            va="center", ha=alignment, fontsize=9)

ax.set_xlim(
    abl["change vs full"].min() * 1.35,
    abl["change vs full"].max() * 1.35
)

ax.set_title("Random Forest ablation: remove one feature at a time",
             fontweight="bold")
ax.set_xlabel("Change in test RMSE (red = removing it hurts)")
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("ablation.png", dpi=200)


# Comparison of PPI and Fed quality-adjusted index

# Fed G.17 Computer Storage Price Index
# Annual values from federalreserve.gov (2008 = 100)
fed = pd.Series({
    2000: 2005.94,
    2001: 1158.36,
    2002: 743.50,
    2003: 450.88,
    2004: 273.96,
    2005: 215.95,
    2006: 168.15,
    2007: 135.70,
    2008: 100.00,
    2009: 71.17,
    2010: 51.49,
    2011: 40.07,
    2012: 36.95,
    2013: 28.09,
    2014: 21.36,
    2015: 15.66,
    2016: 11.01,
    2017: 9.74,
    2018: 7.48,
    2019: 4.74,
    2020: 4.41,
    2021: 3.88,
    2022: 3.53,
    2023: 2.53,
    2024: 3.42
})

# Convert monthly PPI to yearly averages
ppi_annual = ppi.groupby(ppi.index.year).mean()
ppi_annual = ppi_annual.loc[fed.index]

# Rebase PPI to 2008 so both indices can be compared
ppi_rebased = ppi_annual / ppi_annual[2008] * 100

fig, ax = plt.subplots(figsize=(9, 4))

ax.plot(ppi_rebased.index, ppi_rebased,
        color="black", lw=2, label="PPI (selling prices)")

ax.plot(fed.index, fed,
        color="#3b7dd8", lw=2, label="Fed index (quality-adjusted)")

ax.set_yscale("log")
ax.set_yticks([3, 10, 30, 100, 300, 1000, 2000])
ax.yaxis.set_major_formatter(plt.ScalarFormatter())
ax.set_title("Two views of storage prices (2008 = 100, log scale)",
             fontweight="bold")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("ppi_vs_fed.png", dpi=200)


# Check the data range
print("\nData range:",
      ppi.index.min().strftime("%b %Y"), "to",
      ppi.index.max().strftime("%b %Y"), "|",
      len(ppi), "months")