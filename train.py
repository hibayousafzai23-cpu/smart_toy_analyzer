import os
import joblib
from PIL import Image, ImageOps, ImageEnhance
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from image_model import CATEGORIES, preprocess

paths, labels = [], []
for category in CATEGORIES:
    folder = os.path.join("dataset", category)
    for name in os.listdir(folder):
        paths.append(os.path.join(folder, name))
        labels.append(category)

print("Total images:", len(paths))

train_paths, test_paths, train_labels, test_labels = train_test_split(
    paths, labels, test_size=0.2, random_state=42, stratify=labels
)


def load(path):
    try:
        return Image.open(path).convert("RGB")
    except Exception:
        print("Skipped:", path)
        return None


# Training set: each photo plus 3 extra versions
X_train, y_train = [], []
for path, label in zip(train_paths, train_labels):
    img = load(path)
    if img is None:
        continue
    versions = [
        img,
        ImageOps.mirror(img),
        ImageEnhance.Brightness(img).enhance(1.3),
        ImageEnhance.Brightness(img).enhance(0.7),
    ]
    for v in versions:
        X_train.append(preprocess(v))
        y_train.append(label)

# Test set: only the real photos
X_test, y_test = [], []
for path, label in zip(test_paths, test_labels):
    img = load(path)
    if img is None:
        continue
    X_test.append(preprocess(img))
    y_test.append(label)

print("Training samples (with extra versions):", len(X_train))

model = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    alpha=0.001,
    max_iter=2000,
    random_state=42,
)
model.fit(X_train, y_train)

print("Accuracy:", model.score(X_test, y_test))
joblib.dump(model, "toy_model.joblib")
print("Model saved.")