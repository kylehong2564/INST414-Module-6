import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import matplotlib.pyplot as plt

# 1. Load data
df = pd.read_csv("listings.csv")

# 2. Select relevant columns
cols = [
    "price",
    "bedrooms",
    "bathrooms",
    "accommodates",
    "number_of_reviews",
    "review_scores_rating",
    "amenities",
    "latitude",
    "longitude",
    "room_type",
    "neighbourhood_cleansed"
]
df = df[cols].copy()

# 3. Clean price column: remove "$" and "," and convert to float
df["price"] = (
    df["price"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
)
df["price"] = pd.to_numeric(df["price"], errors="coerce")

# 4. Drop rows with missing critical values
df = df.dropna(subset=[
    "price",
    "bedrooms",
    "bathrooms",
    "accommodates",
    "latitude",
    "longitude",
    "room_type",
    "neighbourhood_cleansed"
])

# 5. Create amenities_count feature
def count_amenities(x):
    if pd.isna(x):
        return 0
    # amenities string often looks like: "{TV,Wifi,Kitchen,...}"
    return len(str(x).strip("{}").split(","))

df["amenities_count"] = df["amenities"].apply(count_amenities)

# 6. Optional: drop extreme outliers in price
lower = df["price"].quantile(0.01)
upper = df["price"].quantile(0.99)
df = df[(df["price"] >= lower) & (df["price"] <= upper)]

# 7. Define features and label
feature_cols_num = [
    "bedrooms",
    "bathrooms",
    "accommodates",
    "number_of_reviews",
    "review_scores_rating",
    "amenities_count",
    "latitude",
    "longitude"
]

feature_cols_cat = [
    "room_type",
    "neighbourhood_cleansed"
]

X = df[feature_cols_num + feature_cols_cat]
y = df["price"]

# 8. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 9. Preprocessing + model pipeline
numeric_transformer = "passthrough"

categorical_transformer = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, feature_cols_num),
        ("cat", categorical_transformer, feature_cols_cat)
    ]
)

rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

model = Pipeline(
    steps=[
        ("preprocess", preprocess),
        ("rf", rf)
    ]
)

# 10. Train model
model.fit(X_train, y_train)

# 11. Evaluate model
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R^2:  {r2:.3f}")


# 12. Residuals plot
residuals = y_test - y_pred

plt.figure(figsize=(8, 5))
plt.hist(residuals, bins=40)
plt.xlabel("Residual (True price - Predicted price)")
plt.ylabel("Count")
plt.title("Distribution of Residuals")
plt.tight_layout()
plt.show()

# 13. True vs Predicted scatter plot
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.xlabel("True Price")
plt.ylabel("Predicted Price")
plt.title("True vs Predicted Prices (Test Set)")
# Diagonal reference line
min_price = min(y_test.min(), y_pred.min())
max_price = max(y_test.max(), y_pred.max())
plt.plot([min_price, max_price], [min_price, max_price])
plt.tight_layout()
plt.show()

# 14. Get feature importances
# Need to get names after one-hot encoding
rf_model = model.named_steps["rf"]
preprocessor = model.named_steps["preprocess"]

# Get transformed feature names
cat_ohe = preprocessor.named_transformers_["cat"]
cat_feature_names = cat_ohe.get_feature_names_out(feature_cols_cat)

all_feature_names = np.concatenate([feature_cols_num, cat_feature_names])

importances = rf_model.feature_importances_
importance_df = pd.DataFrame({
    "feature": all_feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\nTop 15 features by importance:")
print(importance_df.head(15))

# 15. Identify 5 worst predictions (largest absolute error)
results = pd.DataFrame({
    "true_price": y_test,
    "pred_price": y_pred
})
results["abs_error"] = (results["true_price"] - results["pred_price"]).abs()

worst5 = results.sort_values("abs_error", ascending=False).head(5)
print("\nFive samples with largest errors:")
print(worst5)
