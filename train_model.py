import os
import pickle
import pandas as pd
import matplotlib

matplotlib.use("Agg")   # Flask/static image save panna useful
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# Current file location path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder paths
MODEL_DIR = os.path.join(BASE_DIR, "model")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Create folders automatically
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# File paths
DATA_PATH = os.path.join(BASE_DIR, "train.csv")
MODEL_PATH = os.path.join(MODEL_DIR, "car_price_model.pkl")
PLOT_PATH = os.path.join(STATIC_DIR, "actual_vs_predicted.png")


# 1. Load dataset
df = pd.read_csv(DATA_PATH)

# 2. Input and target
x = df.drop(["v.id", "current price"], axis=1)
y = df["current price"]

# 3. Train test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# 4. Model train
model = LinearRegression()
model.fit(x_train, y_train)

# 5. Prediction
y_pred = model.predict(x_test)

# 6. Accuracy
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)
print("R2 Score Percentage:", r2 * 100)

# 7. Plot create and save
actual = np.array(y_test)
predicted = np.array(y_pred)

plt.figure(figsize=(8, 6))
plt.scatter(actual, predicted, s=40)

plt.xlabel("Actual Current Price")
plt.ylabel("Predicted Current Price")
plt.title("Actual vs Predicted Price")

min_value = min(actual.min(), predicted.min())
max_value = max(actual.max(), predicted.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.grid(True)

# Save plot image
plt.savefig(PLOT_PATH, dpi=200, bbox_inches="tight")
plt.close()

print("Plot image created successfully:", PLOT_PATH)

# 8. Pickle save
with open(MODEL_PATH, "wb") as file:
    pickle.dump(model, file)

print("Pickle file created successfully:", MODEL_PATH)