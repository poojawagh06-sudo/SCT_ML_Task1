import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# Create sample dataset

data = {
    'square_feet': [800, 1000, 1200, 1500, 1800, 2000],
    'bedrooms': [1, 2, 2, 3, 3, 4],
    'bathrooms': [1, 1, 2, 2, 3, 3],
    'price': [3000000, 4000000, 5000000, 6500000, 8000000, 9500000]
}

df = pd.DataFrame(data)


# Split data

X = df[['square_feet', 'bedrooms', 'bathrooms']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model

model = LinearRegression()
model.fit(X_train, y_train)

# Prediction

y_pred = model.predict(X_test)

# Evaluation

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))


# Predict new house price

new_house = [[1600, 3, 2]]
predicted_price = model.predict(new_house)

print("Predicted House Price:", predicted_price[0])
