# CodeAlpha_Car_Price_Prediction

## Project Overview
This project predicts used car prices using machine learning regression.

## Objective
Build a regression model that predicts car price using features like brand, year, kilometers driven, fuel type, transmission, mileage, engine size, and power.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

## ML Workflow
1. Load car dataset from `car_data.csv`.
2. If no dataset is available, the script automatically creates a sample dataset.
3. Perform preprocessing using OneHotEncoder and StandardScaler.
4. Train a RandomForestRegressor model.
5. Evaluate using MAE, RMSE, and R2 Score.
6. Save prediction results, chart, and trained model.

## How to Run
```bash
pip install -r requirements.txt
python car_price_prediction.py
```

## Output
- MAE, RMSE, R2 Score
- Actual vs Predicted chart
- Predictions CSV file
- Saved model file

## Internship Task
CodeAlpha Data Science Task 3: Car Price Prediction with Machine Learning
