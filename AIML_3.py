import numpy as np
import matplotlib.pyplot as plt

# Create simple data
data = np.array([
    [2, 3],
    [3, 4],
    [4, 5],
    [5, 6],
    [6, 7]
])

# Calculate mean
mean = np.mean(data, axis=0)

# Center the data
centered_data = data - mean

# Calculate covariance matrix
cov_matrix = np.cov(centered_data.T)

# Find eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

# Select first principal component
principal_component = eigenvectors[:, np.argmax(eigenvalues)]

# Transform data into 1 dimension
reduced_data = centered_data.dot(principal_component)

print("Original Data:")
print(data)

print("\nReduced Data:")
print(reduced_data)

# Plot reduced data
plt.scatter(reduced_data, np.zeros(len(reduced_data)))

plt.xlabel("Principal Component 1")
plt.title("PCA Dimensionality Reduction")
plt.show()