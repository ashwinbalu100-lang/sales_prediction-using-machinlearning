
# SALES PREDICTION USING ADVERTISING DATASET
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("Advertising.csv")

print("="*50)
print("First 5 Rows")
print("="*50)
print(df.head())
print("\nDataset Info")
print("="*50)
print(df.info())
print("\nDataset Statistics")
print("="*50)
print(df.describe())
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

print("\nMissing Values")
print("="*50)
print(df.isnull().sum())

print("\nDuplicate Rows :", df.duplicated().sum())

df.drop_duplicates(inplace=True)

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="Blues")
plt.title("Correlation Matrix")
plt.show()
sns.pairplot(df)
plt.show()

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

print("\nIntercept :", model.intercept_)

print("\nFeature Coefficients")

for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature} : {coef:.4f}")

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("="*50)

print("Mean Absolute Error :", round(mae,2))
print("Mean Squared Error :", round(mse,2))
print("Root Mean Squared Error :", round(rmse,2))
print("R2 Score :", round(r2,2))

results = pd.DataFrame({
    "Actual Sales": y_test,
    "Predicted Sales": y_pred
})

print("\nActual vs Predicted")
print("="*50)
print(results.head(20))
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.grid(True)
plt.show()

residuals = y_test - y_pred

plt.figure(figsize=(8,6))
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='red')
plt.xlabel("Predicted Sales")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.grid(True)
plt.show()

importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

importance = importance.sort_values(
    by="Coefficient",
    ascending=False
)

print("\nFeature Importance")
print("="*50)
print(importance)

print("\nPredict Future Sales")
print("="*50)

tv = float(input("Enter TV Advertising Budget : "))
radio = float(input("Enter Radio Advertising Budget : "))
newspaper = float(input("Enter Newspaper Advertising Budget : "))

new_data = [[tv, radio, newspaper]]

predicted_sales = model.predict(new_data)

print("\nPredicted Sales :", round(predicted_sales[0],2))

joblib.dump(model, "sales_prediction_model.pkl")

print("\nModel saved successfully as sales_prediction_model.pkl")

loaded_model = joblib.load("sales_prediction_model.pkl")

sample_prediction = loaded_model.predict([[150,25,15]])

print("\nSample Prediction for [150,25,15] :",
      round(sample_prediction[0],2))

print("\n")
print("="*60)
print("BUSINESS INSIGHTS")
print("="*60)

highest = importance.iloc[0]["Feature"]

print(f"Most Influential Advertising Medium : {highest}")

print("\nRecommendations")

print("• Increase investment in high-performing advertising channels.")
print("• Optimize marketing budget based on feature importance.")
print("• Reduce spending on low-impact advertising channels.")
print("• Use the trained model to estimate sales before launching campaigns.")
print("• Continuously retrain the model as new advertising data becomes available.")

print("\nProject Completed Successfully!")
