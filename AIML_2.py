import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Create simple data
data = np.array([
    [1, 2],
    [2, 3],
    [3, 3],
    [8, 8],
    [9, 9],
    [10, 8]
])

# Create K-Means model with 2 clusters
model = KMeans(n_clusters=2, random_state=0)

# Train the model
model.fit(data)

# Get cluster labels
labels = model.labels_

print("Cluster Labels:")
print(labels)

# Plot the clusters
plt.scatter(data[:, 0], data[:, 1], c=labels)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("K-Means Clustering")

plt.show()