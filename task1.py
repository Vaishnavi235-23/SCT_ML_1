# house_price_simple_lr.py

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load data
df = pd.read_csv("train.csv")

# 2. Select features and target
# Use living area as square footage proxy, bedrooms, bathrooms (full + half, above + basement)
df["TotalBathrooms"] = (
    df["FullBath"].fillna(0) +
    0.5 * df["HalfBath"].fillna(0) +
    df.get("BsmtFullBath", 0).fillna(0) +
    0.5 * df.get("BsmtHalfBath", 0).fillna(0)
)

# Some columns might have NaN — drop rows with missing values in these columns
features = ["GrLivArea", "BedroomAbvGr", "TotalBathrooms"]
df_clean = df.dropna(subset=features + ["SalePrice"])

X = df_clean[features]
y = df_clean["SalePrice"]

# 3. Split into train and test (you can choose different split ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4. Fit linear regression
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict & evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("Features used:", features)
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("RMSE on test set:", rmse)
print("R^2 on test set:", r2)
