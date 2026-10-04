from sklearn.svm import SVR
import matplotlib.pyplot as plt

# Training data
X = [[1], [2], [3], [4], [5], [6]]
y = [42, 48, 55, 63, 72, 80]

# Create SVR model
model = SVR(kernel='linear')

# Train the model
model.fit(X, y)

# Predict marks for 7 study hours
prediction = model.predict([[7]])

print("Predicted Marks:", prediction[0])

# Plot original data
plt.scatter(X, y)

# Plot regression line
plt.plot(X, model.predict(X))

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Support Vector Regression")

plt.show()