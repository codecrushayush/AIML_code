from sklearn.neighbors import KNeighborsClassifier

# Training data
X = [
    [1, 20],
    [2, 25],
    [3, 30],
    [8, 70],
    [9, 75],
    [10, 80]
]

# Classes
y = ["Low", "Low", "Low",
     "High", "High", "High"]

# Create KNN model with 3 neighbors
model = KNeighborsClassifier(n_neighbors=3)

# Train the model
model.fit(X, y)

# Predict new data
prediction = model.predict([[4, 35]])

print("Predicted Class:", prediction[0])