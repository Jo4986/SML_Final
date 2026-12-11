
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from torchvision.datasets import ImageFolder
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent

dataset_dir = Path(__file__).resolve().parent / "EmoCam.v1i.folder"

output_dir = BASE_DIR / "outputs"
output_dir.mkdir(exist_ok=True)

# parameters for our classical machine learning model

image_size = 32
random_state = 301
n_estimators = 100

n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))

# loading our training, validation and testing sets

train_data = ImageFolder(root=dataset_dir / "train")
valid_data = ImageFolder(root=dataset_dir / "valid")
test_data = ImageFolder(root=dataset_dir / "test")

# confirming consistent class mappings across datasets

assert train_data.class_to_idx == valid_data.class_to_idx
assert train_data.class_to_idx == test_data.class_to_idx

print("Training examples:", len(train_data))
print("Validation examples:", len(valid_data))
print("Testing examples:", len(test_data))

print("Class mapping:", train_data.class_to_idx)


# creating features for machine learning
# adapted from lecture 14: image processing
# converting images to grayscale, resizing, and flattening

def extract_features(dataset):

    X = []
    y = []

    for image_path, label in tqdm(dataset.samples):

        # load image as grayscale

        image = cv2.imread(
            image_path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(f"Could not load {image_path}")

        # resize image to 32 by 32 pixels

        image_smaller = cv2.resize(
            image,
            (image_size, image_size),
            interpolation=cv2.INTER_AREA
        )

        # convert image data to one-dimensional vector

        features = image_smaller.flatten()

        X.append(features)
        y.append(label)

    return np.array(X), np.array(y)


# saving our extracted features so that we do not
# need to repeat this process for every model

def load_or_extract(dataset, split):

    feature_path = output_dir / (
        f"{split}_pixel_features_{image_size}.npz"
    )

    if feature_path.exists():

        print(f"Loading saved {split} features")

        with np.load(feature_path) as data:

            X = data["X"]
            y = data["y"]

        if (
            X.shape == (len(dataset), image_size ** 2)
            and np.array_equal(y, dataset.targets)
        ):
            return X, y

        print("Cached features do not match dataset.")

    print(f"Extracting {split} features")

    X, y = extract_features(dataset)

    np.savez_compressed(
        feature_path,
        X=X,
        y=y
    )

    return X, y


# extracting features for training and validation

X_train, y_train = load_or_extract(
    train_data, "train"
)

X_val, y_val = load_or_extract(
    valid_data, "valid"
)

print("Training feature shape:", X_train.shape)
print("Validation feature shape:", X_val.shape)

print("Training label shape:", y_train.shape)
print("Validation label shape:", y_val.shape)


# visualizing how our images are represented
# after preprocessing and feature extraction

image_path, label = train_data.samples[0]

image = cv2.imread(
    image_path,
    cv2.IMREAD_GRAYSCALE
)

image_smaller = X_train[0].reshape(
    image_size, image_size
)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original Grayscale Image")
axes[0].axis("off")

axes[1].imshow(image_smaller, cmap="gray")
axes[1].set_title("Resized 32 x 32 Image")
axes[1].axis("off")

plt.tight_layout()

plt.savefig(
    output_dir / "pixel_feature_example.png",
    dpi=300
)

plt.close()


# creating our random forest model for classification
# adapted from lecture 7: random forests

emotion_forest = RF(
    n_estimators=n_estimators,
    max_features="sqrt",
    random_state=random_state,
    n_jobs=n_jobs
)

# training our random forest model

print("Training Random Forest...")

emotion_forest.fit(X_train, y_train)

print("Training complete")


# generating predictions for our training
# and validation datasets

train_pred = emotion_forest.predict(X_train)
val_pred = emotion_forest.predict(X_val)


# evaluating performance of our random forest model

train_acc = accuracy_score(
    y_train, train_pred
)

val_acc = accuracy_score(
    y_val, val_pred
)

train_f1 = f1_score(
    y_train,
    train_pred,
    average="macro"
)

val_f1 = f1_score(
    y_val,
    val_pred,
    average="macro"
)

print(f"Training Accuracy: {train_acc:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

print(f"Training Macro F1: {train_f1:.4f}")
print(f"Validation Macro F1: {val_f1:.4f}")

print(classification_report(
    y_val,
    val_pred,
    labels=range(len(train_data.classes)),
    target_names=train_data.classes,
    zero_division=0
))


# saving our performance metrics

results = pd.DataFrame({

    "model": ["Random Forest"],
    "train_accuracy": [train_acc],
    "val_accuracy": [val_acc],
    "train_macro_f1": [train_f1],
    "val_macro_f1": [val_f1]

})

results.to_csv(
    output_dir / "random_forest_results.csv",
    index=False
)


# creating confusion matrix to better understand
# which emotions our model struggles to classify

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay.from_predictions(
    y_val,
    val_pred,
    labels=range(len(train_data.classes)),
    display_labels=train_data.classes,
    cmap="Blues",
    xticks_rotation=45,
    ax=ax
)

plt.title("Random Forest Validation Confusion Matrix")

plt.tight_layout()

plt.savefig(
    output_dir / "random_forest_confusion_matrix.png",
    dpi=300
)

plt.close()


# following lecture 7 to determine variable importance

feature_imp = pd.DataFrame({

    "importance": emotion_forest.feature_importances_

})

# recording the original position of each pixel

feature_imp["pixel_row"] = (
    feature_imp.index // image_size
)

feature_imp["pixel_column"] = (
    feature_imp.index % image_size
)

feature_imp = feature_imp.sort_values(
    by="importance",
    ascending=False
)

print("Top 20 most important features:")

print(feature_imp.head(20))

feature_imp.to_csv(
    output_dir / "random_forest_feature_importance.csv",
    index=False
)


# reshaping our feature importance values back into
# a 32 by 32 image to visualize important regions

importance_map = emotion_forest.feature_importances_.reshape(
    image_size,
    image_size
)

plt.figure(figsize=(8, 6))

plt.imshow(
    importance_map,
    cmap="hot",
    interpolation="nearest"
)

plt.colorbar(label="Feature Importance")

plt.title("Random Forest Pixel Feature Importance")

plt.xlabel("Pixel Column")
plt.ylabel("Pixel Row")

plt.tight_layout()

plt.savefig(
    output_dir / "random_forest_importance.png",
    dpi=300
)

plt.close()


# creating an overlay of feature importance
# on the average face in our training dataset

average_face = X_train.mean(axis=0).reshape(
    image_size,
    image_size
)

plt.figure(figsize=(8, 6))

plt.imshow(
    average_face,
    cmap="gray"
)

plt.imshow(
    importance_map,
    cmap="hot",
    alpha=0.5,
    interpolation="nearest"
)

plt.colorbar(label="Feature Importance")

plt.title("Random Forest Feature Importance Overlay")

plt.axis("off")

plt.tight_layout()

plt.savefig(
    output_dir / "random_forest_importance_overlay.png",
    dpi=300
)

plt.close()


# saving our trained random forest model

joblib.dump(
    emotion_forest,
    output_dir / "random_forest.joblib"
)

print("Random Forest model saved.")
print("Results saved to:", output_dir)



# investigating the bias-variance tradeoff
# adapted from lecture 7: random forests

depth_vals = [5, 10, 15, 20, 30]

train_acc_vals = []
val_acc_vals = []
val_f1_vals = []

for depth_val in depth_vals:

    print(f"Training model with depth {depth_val}")

    forest_maker = RF(
        n_estimators=100,
        max_depth=depth_val,
        max_features="sqrt",
        random_state=301,
        n_jobs=n_jobs
    )

    forest_model = forest_maker.fit(
        X_train, y_train
    )

    train_pred = forest_model.predict(X_train)
    val_pred = forest_model.predict(X_val)

    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)

    val_f1 = f1_score(
        y_val, val_pred, average="macro"
    )

    train_acc_vals.append(train_acc)
    val_acc_vals.append(val_acc)
    val_f1_vals.append(val_f1)

    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")


# plotting the bias-variance tradeoff

fig, ax = plt.subplots()

ax.plot(
    depth_vals, train_acc_vals,
    label="Training Accuracy"
)

ax.plot(
    depth_vals, val_acc_vals,
    label="Validation Accuracy"
)

ax.plot(
    depth_vals, val_f1_vals,
    label="Validation Macro F1"
)

ax.legend()
ax.set_title("Random Forest Bias-Variance Tradeoff")
ax.set_xlabel("Tree Depth")
ax.set_ylabel("Performance")
ax.set_xticks(depth_vals)

plt.tight_layout()

plt.savefig(
    output_dir / "random_forest_bias_variance.png",
    dpi=300
)

plt.close()

# determining the optimal tree depth
# based on validation macro F1

print("Optimal depth:",
      depth_vals[np.argmax(val_f1_vals)])