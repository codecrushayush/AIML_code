from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Training data
X = [[1], [2], [3], [4], [5], [6]]
y = [40, 48, 55, 63, 70, 78]

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X, y)

# Predict marks for 7 study hours
prediction = model.predict([[7]])

print("Predicted Marks:", prediction[0])

# Plot original data
plt.scatter(X, y)

# Draw regression line
plt.plot(X, model.predict(X))

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Linear Regression")

plt.show()