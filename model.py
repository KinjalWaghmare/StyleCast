import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

data = pd.DataFrame({
    "sales": [120, 135, 150, 160, 155, 170, 180],
    "month": [1, 2, 3, 4, 5, 6, 7],
    "lag_1": [110, 120, 135, 150, 160, 155, 170],
    "rolling_3": [115, 122, 135, 148, 155, 162, 168]
})

X = data[["month", "lag_1", "rolling_3"]]
y = data["sales"]

tscv = TimeSeriesSplit(n_splits=3)
train_idx, test_idx = list(tscv.split(X))[-1]

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

model = GradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Predictions:", predictions)
print("MAE:", mean_absolute_error(y_test, predictions))
