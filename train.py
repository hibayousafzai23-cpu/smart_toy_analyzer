import os
import numpy as np
import joblib
from PIL import Image
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from image_model import CATEGORIES, preprocess

X, y = [], []
for category in CATEGORIES:
    folder = os.path.join("dataset", category)
    for name in os.listdir(folder):
        try:
            img = Image.open(os.path.join(folder, name))
            X.append(preprocess(img))
            y.append(category)
        except Exception:
            print("Skipped:", name)

X = np.array(X)
y = np.array(y)
print("Total images:", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=42)
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))
joblib.dump(model, "toy_model.joblib")
print("Model saved.")