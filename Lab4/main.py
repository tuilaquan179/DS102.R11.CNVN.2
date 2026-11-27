import os
import cv2 as cv
import numpy as np
from tqdm import tqdm
from svm_soft_margin import SVM
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score

#ASSIGNMENT 3
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DATA_DIR = os.path.join(CURRENT_DIR, "data", "chest_xray", "chest_xray")
LABEL = {
    "NORMAL": -1,
    "PNEUMONIA": 1
}


def format_data(split: str = "train"):
    X = []
    y = []

    for subfolder in os.listdir(os.path.join(BASE_DATA_DIR, split)):
        subfolder_path = os.path.join(os.path.join(BASE_DATA_DIR, split), subfolder)
        if not os.path.isdir(subfolder_path) or subfolder not in LABEL:
            continue

        for image_filename in tqdm(os.listdir(subfolder_path), desc=f"{split} - Reading images of label {subfolder}"):
            if not image_filename.lower().endswith((".jpeg", ".jpg", ".png")):
                continue
            img_path = os.path.join(subfolder_path, image_filename)
            image = cv.imdecode(np.fromfile(img_path, dtype=np.uint8), cv.IMREAD_GRAYSCALE)
            if image is None:
                continue
            image = cv.resize(image, (512, 512), interpolation=cv.INTER_NEAREST)
            image = image.reshape(-1, ).astype(np.float32) / 255.0
            X.append(image)
            y.append(LABEL[subfolder])

    X = np.stack(X)
    y = np.stack(y)
    return X, y


X_train, y_train = format_data(split="train")
X_dev, y_dev = format_data(split="val")
X_test, y_test = format_data(split="test")

model = SVM(C = 1, epochs=20, lr=1e-6)
model.fit(X_train, y_train)
metrics = model.evaluate(X_test, y_test)
print("Test metrics:", metrics)

#ASSIGNMENT 4
sklearn_svm = LinearSVC(C=1, loss="hinge", max_iter=5000, random_state=42)
sklearn_svm.fit(X_train, y_train)

y_pred_sklearn = sklearn_svm.predict(X_test)
sklearn_metrics = {
    "Precision": precision_score(y_test, y_pred_sklearn),
    "Recall": recall_score(y_test, y_pred_sklearn),
    "F1": f1_score(y_test, y_pred_sklearn)
}
print("Sklearn LinearSVC metrics:", sklearn_metrics)

print("\nSo sanh ket qua")
print(f"{'Metric':<10} | {'NumPy SVM':<10} | {'Sklearn SVM':<11} | {'Chenh lech':<10}")
print("\n")
for k in ["Precision", "Recall", "F1"]:
    diff = sklearn_metrics[k] - metrics[k]
    print(f"{k:<10} | {metrics[k]:<10.4f} | {sklearn_metrics[k]:<11.4f} | {diff:+.4f}")