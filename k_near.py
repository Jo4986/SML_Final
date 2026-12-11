
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

BASE_DIR = Path(__file__).resolve().parent

output_dir = BASE_DIR / "outputs"

image_size = 32

n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))

classes = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

# loading our previously extracted image features
# from the random forest implementation

with np.load(output_dir / "train_pixel_features_32.npz") as data:

    X_train = data["X"].astype(np.float32)
    y_train = data["y"]

with np.load(output_dir / "valid_pixel_features_32.npz") as data:

    X_val = data["X"].astype(np.float32)
    y_val = data["y"]

# rescaling pixel values to be between 0 and 1

X_train = X_train / 255.0
X_val = X_val / 255.0

print("Training feature shape:", X_train.shape)
print("Validation feature shape:", X_val.shape)

print("Training label shape:", y_train.shape)
print("Validation label shape:", y_val.shape)


# investigating the optimal number of neighbors
# adapted from lecture 8: nearest neighbors

k_vals = [1, 3, 5, 7, 10]

acc_train = np.full(len(k_vals), np.nan)
acc_val = np.full(len(k_vals), np.nan)

f1_train = np.full(len(k_vals), np.nan)
f1_val = np.full(len(k_vals), np.nan)

best_f1 = -1
best_model = None
best_k = None

for index, k in enumerate(k_vals):

    print(f"\nTraining KNN with {k} neighbors")

    model = KNN(
        n_neighbors=k,
        metric="euclidean",
        algorithm="brute",
        n_jobs=n_jobs
    ).fit(X_train, y_train)

    # generating predictions for our datasets

    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)

    # calculating accuracy and macro F1

    acc_train[index] = accuracy_score(
        y_train, y_pred_train
    )

    acc_val[index] = accuracy_score(
        y_val, y_pred_val
    )

    f1_train[index] = f1_score(
        y_train,
        y_pred_train,
        average="macro"
    )

    f1_val[index] = f1_score(
        y_val,
        y_pred_val,
        average="macro"
    )

    print(f"Training Accuracy: {acc_train[index]:.4f}")
    print(f"Validation Accuracy: {acc_val[index]:.4f}")

    print(f"Training Macro F1: {f1_train[index]:.4f}")
    print(f"Validation Macro F1: {f1_val[index]:.4f}")

    # selecting our best model based on validation F1

    if f1_val[index] > best_f1:

        best_f1 = f1_val[index]
        best_model = model
        best_k = k


# saving results from our parameter search

results = pd.DataFrame({

    "n_neighbors": k_vals,
    "train_accuracy": acc_train,
    "val_accuracy": acc_val,
    "train_macro_f1": f1_train,
    "val_macro_f1": f1_val

})

results.to_csv(
    output_dir / "knn_results.csv",
    index=False
)

print("\nKNN Results:")
print(results)

print("\nOptimal number of neighbors:", best_k)
print("Best validation macro F1:", best_f1)


# plotting our KNN parameter search
# adapted from lecture 8

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    k_vals,
    acc_train,
    label="Training Accuracy",
    marker="o"
)

ax.plot(
    k_vals,
    acc_val,
    label="Validation Accuracy",
    marker="o"
)

ax.plot(
    k_vals,
    f1_val,
    label="Validation Macro F1",
    marker="o"
)

ax.legend()

ax.set_title("KNN Parameter Search")
ax.set_xlabel("Number of Neighbors")
ax.set_ylabel("Performance")
ax.set_xticks(k_vals)

plt.tight_layout()

plt.savefig(
    output_dir / "knn_parameter_search.png",
    dpi=300
)

plt.close()


# evaluating our best performing KNN model

best_val_pred = best_model.predict(X_val)

print("\nClassification Report:")

print(classification_report(
    y_val,
    best_val_pred,
    labels=range(len(classes)),
    target_names=classes,
    zero_division=0
))


# creating a confusion matrix to visualize
# which emotions our model struggles to classify

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_val,
    best_val_pred,
    labels=range(len(classes)),
    display_labels=classes,
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("KNN Validation Confusion Matrix")

plt.tight_layout()

plt.savefig(
    output_dir / "knn_confusion_matrix.png",
    dpi=300
)

plt.close()


# saving our best performing KNN model

joblib.dump(
    best_model,
    output_dir / "knn_best_model.joblib"
)

print("Best KNN model saved.")
print("Results saved to:", output_dir)
