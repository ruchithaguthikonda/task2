from pathlib import Path
import json
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "task2_car_price"
OUT.mkdir(parents=True, exist_ok=True)
DATA_URL = "https://raw.githubusercontent.com/harish95/Cardekho/main/Car%20details%20v3.csv"
LOCAL_CANDIDATES = [
    ROOT / "data" / "Car details v3.csv",
    ROOT / "data" / "cars.csv",
]

def number_from_text(value):
    if pd.isna(value):
        return np.nan
    match = re.search(r"-?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else np.nan

def load_data():
    for path in LOCAL_CANDIDATES:
        if path.exists():
            print("Loading local car dataset:", path)
            return pd.read_csv(path)
    print("Downloading public car dataset...")
    try:
        return pd.read_csv(DATA_URL)
    except Exception as exc:
        raise RuntimeError(
            "Could not download the car dataset. Download 'Car details v3.csv' "
            "from https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho "
            "and save it as data/Car details v3.csv. Original error: " + str(exc)
        )

def normalize_columns(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    aliases = {
        "sellingprice": "selling_price", "price": "selling_price",
        "km_driven": "km_driven", "kilometers_driven": "km_driven",
        "max_power": "max_power", "power": "max_power",
        "mileage": "mileage", "name": "name", "car_name": "name",
        "brand": "brand", "year": "year", "fuel": "fuel",
        "seller_type": "seller_type", "transmission": "transmission",
        "owner": "owner", "engine": "engine", "seats": "seats",
    }
    df = df.rename(columns={c: aliases[c] for c in df.columns if c in aliases})
    return df

def main():
    df = normalize_columns(load_data())
    if "selling_price" not in df.columns:
        raise ValueError("Dataset must contain a selling_price (or price) column.")
    if "name" not in df.columns and "brand" not in df.columns:
        raise ValueError("Dataset must contain a car name or brand column.")

    initial_rows = len(df)
    df = df.drop_duplicates().copy()
    df["selling_price"] = df["selling_price"].map(number_from_text)
    df = df[df["selling_price"].notna() & (df["selling_price"] > 0)].copy()

    if "brand" not in df.columns:
        df["brand"] = df["name"].astype(str).str.strip().str.split().str[0]
    if "year" not in df.columns:
        df["year"] = np.nan

    numeric_candidates = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
    categorical_candidates = ["brand", "fuel", "seller_type", "transmission", "owner"]
    for col in numeric_candidates:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = df[col].map(number_from_text)
    for col in categorical_candidates:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    features = numeric_candidates + categorical_candidates
    X = df[features]
    y = df["selling_price"]
    numeric_features = numeric_candidates
    categorical_features = categorical_candidates

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("regressor", RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)
    metrics = {
        "dataset_source": DATA_URL,
        "rows_before_cleaning": int(initial_rows),
        "rows_after_cleaning": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "target": "selling_price",
        "MAE": float(mae), "RMSE": rmse, "R2": float(r2),
        "price_unit": "as supplied by source dataset",
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(model, OUT / "car_price_random_forest.joblib")

    results = pd.DataFrame({"actual": y_test, "predicted": pred})
    results.to_csv(OUT / "test_predictions.csv", index=False)

    plt.figure(figsize=(7, 6))
    sns.scatterplot(data=results, x="actual", y="predicted", alpha=.65)
    low = min(results.min())
    high = max(results.max())
    plt.plot([low, high], [low, high], "r--", label="Perfect prediction")
    plt.title("Used Car Price – Actual vs Predicted")
    plt.xlabel("Actual selling price")
    plt.ylabel("Predicted selling price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "actual_vs_predicted.png", dpi=160)
    plt.close()

    residuals = results["actual"] - results["predicted"]
    plt.figure(figsize=(7, 5))
    sns.histplot(residuals, kde=True)
    plt.title("Prediction Error Distribution")
    plt.xlabel("Actual price – predicted price")
    plt.tight_layout()
    plt.savefig(OUT / "residual_distribution.png", dpi=160)
    plt.close()

    # Permutation importance works with the full preprocessing pipeline.
    from sklearn.inspection import permutation_importance
    importance = permutation_importance(
        model, X_test, y_test, n_repeats=5, random_state=42,
        scoring="neg_mean_absolute_error", n_jobs=-1
    )
    imp = pd.Series(importance.importances_mean, index=features).sort_values()
    plt.figure(figsize=(8, 5))
    imp.plot(kind="barh")
    plt.title("Car Price Model – Permutation Feature Importance")
    plt.xlabel("Decrease in model score when feature is shuffled")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=160)
    plt.close()

    print("CAR PRICE PREDICTION")
    print(f"Rows: {initial_rows} -> {len(df)} after cleaning")
    print(f"MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | R2: {r2:.3f}")
    print("Saved model, metrics, predictions and charts to:", OUT)

if __name__ == "__main__":
    main()
