import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATASET_PATH = "leapGestRecog/"  # Update if needed

print("Loading dataset...")

data = []
labels = []

# Gesture folder names as per dataset
GESTURE_NAMES = sorted([
    "01_palm", "02_l", "03_fist", "04_fist_moved",
    "05_thumb", "06_index", "07_ok", "08_palm_moved",
    "09_c", "10_down"
])
gesture_to_label = {g: i for i, g in enumerate(GESTURE_NAMES)}

# Iterate through each user folder: 00 to 09
for user_folder in sorted(os.listdir(DATASET_PATH)):
    user_path = os.path.join(DATASET_PATH, user_folder)

    if not os.path.isdir(user_path):
        continue

    print("Reading user:", user_folder)

    # Each gesture folder inside user folder
    for gesture_folder in GESTURE_NAMES:
        gesture_path = os.path.join(user_path, gesture_folder)

        if not os.path.isdir(gesture_path):
            continue

        for file in os.listdir(gesture_path):
            file_path = os.path.join(gesture_path, file)

            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (128, 128))

            # Extract HOG features
            features = hog(
                img,
                orientations=9,
                pixels_per_cell=(16, 16),
                cells_per_block=(2, 2),
                block_norm='L2-Hys'
            )

            data.append(features)
            labels.append(gesture_to_label[gesture_folder])

print("Total samples:", len(data))

data = np.array(data)
labels = np.array(labels)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42, stratify=labels
)

print("Training SVM model...")
model = SVC(kernel='rbf', C=10, gamma='scale')
model.fit(X_train, y_train)

print("Testing...")
preds = model.predict(X_test)

accuracy = accuracy_score(y_test, preds)
print("\nModel Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, preds, target_names=GESTURE_NAMES))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, preds))
