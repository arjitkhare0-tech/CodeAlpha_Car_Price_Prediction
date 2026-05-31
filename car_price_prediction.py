import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def create_sample_dataset():
    np.random.seed(42)
    n = 500
    brands = ["Maruti", "Hyundai", "Honda", "Toyota", "Tata", "Mahindra"]
    fuel_types = ["Petrol", "Diesel", "CNG"]
    transmission = ["Manual", "Automatic"]

    df = pd.DataFrame({
        "brand": np.random.choice(brands, n),
        "year": np.random.randint(2010, 2024, n),
        "km_driven": np.random.randint(5000, 150000, n),
        "fuel_type": np.random.choice(fuel_types, n),
        "transmission": np.random.choice(transmission, n),
        "mileage": np.random.uniform(12, 28, n).round(2),
        "engine_cc": np.random.choice([800, 1000, 1200, 1500, 1800, 2000], n),
        "max_power": np.random.uniform(45, 180, n).round(2)
    })

    brand_value = {
        "Maruti": 60000, "Hyundai": 90000, "Honda": 120000,
        "Toyota": 180000, "Tata": 80000, "Mahindra": 110000
    }

    df["price"] = (
        50000
        + df["brand"].map(brand_value)
        + (df["year"] - 2010) * 35000
        - df["km_driven"] * 0.9
        + df["mileage"] * 7000
        + df["engine_cc"] * 180
        + df["max_power"] * 3000
        + np.where(df["transmission"] == "Automatic", 80000, 0)
        + np.random.normal(0, 50000, n)
    ).astype(int)

    df["price"] = df["price"].clip(lower=80000)
    return df

def main():
    Path("outputs").mkdir(exist_ok=True)

    csv_path = Path("car_data.csv")
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        print("Loaded car_data.csv")
    else:
        df = create_sample_dataset()
        df.to_csv("car_data.csv", index=False)
        print("Sample car_data.csv created because no dataset was found.")

    print("Dataset shape:", df.shape)
    print(df.head())

    X = df.drop("price", axis=1)
    y = df["price"]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", StandardScaler(), numerical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(n_estimators=150, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\nModel Evaluation")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred, alpha=0.7)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted Car Prices")
    plt.savefig("outputs/actual_vs_predicted.png", bbox_inches="tight")
    plt.close()

    results = pd.DataFrame({"Actual Price": y_test.values, "Predicted Price": y_pred.round(2)})
    results.to_csv("outputs/predictions.csv", index=False)

    joblib.dump(model, "outputs/car_price_model.pkl")
    print("\nModel saved to outputs/car_price_model.pkl")
    print("Predictions and chart saved in outputs folder.")

if __name__ == "__main__":
    main()
