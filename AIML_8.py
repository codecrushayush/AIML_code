from sklearn.linear_model import Ridge
import matplotlib.pyplot as plt

# Training data
X = [[1], [2], [3], [4], [5], [6]]
y = [42, 48, 55, 63, 72, 80]

# Create Ridge Regression model
model = Ridge(alpha=1.0)

# Train the model
model.fit(X, y)

# Predict marks for 7 study hours
prediction = model.predict([[7]])

print("Predicted Marks:", prediction[0])

# Plot original data
plt.scatter(X, y)

# Plot regularized regression line
plt.plot(X, model.predict(X))

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Ridge Regression with Regularization")

plt.show()