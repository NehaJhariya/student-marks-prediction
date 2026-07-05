import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/student_scores.csv")

# Split data
X = df[["Hours"]]   # input (features)
y = df["Scores"]    # output (target)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Plot regression line
plt.scatter(X, y, label="Actual Data")
plt.plot(X, model.predict(X), color="red", label="Best Fit Line")
plt.xlabel("Hours Studied")
plt.ylabel("Scores")
plt.title("Linear Regression Model")
plt.legend()
plt.show()

# Print model details
print("Slope (w):", model.coef_[0])
print("Intercept (b):", model.intercept_)
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Errors
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\nModel Error Metrics:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
