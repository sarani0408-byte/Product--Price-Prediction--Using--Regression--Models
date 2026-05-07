# PRODUCT PRICE PREDICTION USING REGRESSION MODELS

# Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Sample dataset
data = {
    'Product_Quality': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Demand': [10, 15, 20, 25, 30, 35, 40, 45, 50, 55],
    'Price': [100, 120, 140, 160, 180, 200, 220, 240, 260, 280]
}

# Create DataFrame
df = pd.DataFrame(data)

# Input features (X) and target variable (y)
X = df[['Product_Quality', 'Demand']]
y = df['Price']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Regression Model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict prices
y_pred = model.predict(X_test)

# Model Evaluation
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict price for new product
new_product = [[7, 38]]   # Product_Quality = 7, Demand = 38
predicted_price = model.predict(new_product)

print("\nPredicted Product Price:", predicted_price[0])