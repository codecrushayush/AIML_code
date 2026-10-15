import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from scipy.sparse import hstack

# News text
texts = [
    "ice spokesman resigns citing fabrications by agency chief",
    "took a photo in the rain with the flash on",
    "i found this buried in the sand behind my house",
    "year old doing gymnastics",

    "lies always come from the same nest",
    "most obscure horror scary story",
    "film set of unreleased feature film dumbo",
    "drop down the rabbit hole"
]

# Images
images = [
    "real1.webp",
    "real2.webp",
    "real3.webp",
    "real4.webp",
    "fake1.webp",
    "fake2.webp",
    "fake3.webp",
    "fake4.webp"
]

# 1 = Real, 0 = Fake
labels = [1, 1, 1, 1, 0, 0, 0, 0]

# Convert text into numbers
vectorizer = TfidfVectorizer()
text_features = vectorizer.fit_transform(texts)

# Extract average color from images
image_features = []

for image_name in images:
    img = cv2.imread(image_name)

    if img is None:
        print("Image not found:", image_name)
        exit()

    mean_color = cv2.mean(img)[:3]

    image_features.append(mean_color)

image_features = np.array(image_features)

# Combine text + image
X = hstack([
    text_features,
    image_features
])

# Train model
model = LogisticRegression()
model.fit(X, labels)

# Predict
prediction = model.predict(X)

print("Actual:   ", labels)
print("Predicted:", prediction)

# Confusion Matrix
cm = confusion_matrix(labels, prediction)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fake", "Real"]
)

display.plot()

plt.title("Multimodal Fake News Detection")
plt.show()