import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw


import os
import cv2
import joblib

from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.metrics import ConfusionMatrixDisplay
from tqdm import tqdm



from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
# change directories to output appropiately output directories 
BASE_DIR = Path(__file__).resolve().parent
dataset_dir = BASE_DIR / "EmoCam.v1i.folder"

output_dir = BASE_DIR / "facial_region_outputs"
output_dir.mkdir(exist_ok=True)
 # my checkpoint with adroit
checkpoint_path = (
    BASE_DIR / "cnn_learning_rate_outputs" 
    / "resnet50_baseline.pth"
)

# resize images to 224x 224
# convert into numerical tensirs w values 0-1 pixel
# then finally normalize

RUN_CNN = False
RUN_RF = True
RUN_KNN = True


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_data = ImageFolder(
    root=f"{dataset_dir}/test"
)

print(f"Number of testing examples: {len(test_data)}")
print(f"Class names: {test_data.classes}")
print(f"Class Mapping: {test_data.class_to_idx}")

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(device)


"""Loading our best performing CNN model -- Learning rate = 0.001"""

def make_model(hidden_size=128, dropout=0.3):

    model = models.resnet50(weights=None)

    # freezing the pretrained backbone
    for param in model.parameters():
        param.requires_grad = False

    num_features = model.fc.in_features

    # replacing the classification head
    model.fc = nn.Sequential(
        nn.Linear(num_features, hidden_size),
        nn.LeakyReLU(negative_slope=0.01),
        nn.Dropout(dropout),
        nn.Linear(hidden_size, len(test_data.classes))
    )

    return model.to(device)


checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu"
)

hidden_size = checkpoint["hidden_size"]
dropout = checkpoint["dropout"]
learning_rate = checkpoint["learning_rate"]

assert checkpoint["class_mapping"] == test_data.class_to_idx

model = make_model(hidden_size, dropout)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded saved model:", checkpoint_path)
print("Learning rate:", learning_rate)
print("Hidden size:", hidden_size)
print("Dropout:", dropout)

print(
    "Best validation accuracy:",
    max(checkpoint["history"]["val_acc"])
)




"""Facial region analysis"""

# coordinates represented as proportions of image dimensions
# masks have approximately equal areas for fairer comparison
# provisional coordinates to be verified on sample images
regions = {
    "original": None,
    "eyes": (0.20, 0.25, 0.80, 0.40),
    "nose": (0.35, 0.40, 0.65, 0.70),
    "mouth": (0.25, 0.70, 0.75, 0.88)
}


def mask_region(image, region):

    image = image.copy()

    if region == "original":
        return image

    width, height = image.size

    x1, y1, x2, y2 = regions[region]

    coordinates = (
        int(x1 * width),
        int(y1 * height),
        int(x2 * width),
        int(y2 * height)
    )

    draw = ImageDraw.Draw(image)

    draw.rectangle(
        coordinates,
        fill=(128, 128, 128)
    )

    return image


"""Visualizing the masked images before evaluation"""

# plot made by GPT

fig, axes = plt.subplots(3, 4, figsize=(12, 9))

for row, idx in enumerate(
    [0, len(test_data)//2, len(test_data)-1]
):

    image, label = test_data[idx]

    for col, region in enumerate(regions):

        masked_image = mask_region(image, region)

        axes[row, col].imshow(masked_image)
        axes[row, col].set_title(region)
        axes[row, col].axis("off")

plt.tight_layout()

plt.savefig(
    output_dir / "facial_region_examples.png",
    dpi=300
)

plt.close()

print("Saved facial region examples")


"""Evaluating CNN performance across facial regions"""

def evaluate_region(model, region):

    # apply masking before preprocessing
    def masked_transform(image):

        image = mask_region(image, region)

        return transform(image)

    region_data = ImageFolder(
        root=f"{dataset_dir}/test",
        transform=masked_transform
    )

    region_load = DataLoader(
        region_data,
        batch_size=32,
        shuffle=False
    )

    all_predictions = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for images, labels in region_load:

            images = images.to(device)

            # forward pass
            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(labels.tolist())

    return all_labels, all_predictions


"""Calculating performance metrics"""

def calculate_metrics(labels, predictions):

    class_labels = list(range(len(test_data.classes)))

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),

        "macro_precision": precision_score(
            labels, predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        ),

        "macro_recall": recall_score(
            labels, predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        ),

        "macro_f1": f1_score(
            labels, predictions,
            labels=class_labels,
            average="macro",
            zero_division=0
        )
    }


cnn_results = []

for region in regions:

    print(f"\nEvaluating CNN: {region}", flush=True)

    labels, predictions = evaluate_region(model, region)

    metrics = calculate_metrics(labels, predictions)

    cnn_results.append({
        "model": "CNN",
        "region": region,
        **metrics
    })

    print(metrics, flush=True)

    # saving predictions for each region
    prediction_df = pd.DataFrame({
        "image": [
            str(Path(path).relative_to(dataset_dir))
            for path, _ in test_data.samples
        ],
        "actual": labels,
        "predicted": predictions
    })

    prediction_df.to_csv(
        output_dir / f"cnn_{region}_predictions.csv",
        index=False
    )

    # save after each region in case compute time expires
    pd.DataFrame(cnn_results).to_csv(
        output_dir / "cnn_region_results.csv",
        index=False
    )

    if region == "original":

        cm = confusion_matrix(
            labels,
            predictions,
            labels=list(range(len(test_data.classes)))
        )

        plt.figure(figsize=(9, 7))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=test_data.classes,
            yticklabels=test_data.classes
        )

        plt.xlabel("Predicted Emotion")
        plt.ylabel("Actual Emotion")
        plt.title("CNN Test Set Confusion Matrix")
        plt.tight_layout()

        plt.savefig(
            output_dir / "cnn_test_confusion_matrix.png",
            dpi=300
        )

        plt.close()


"""Comparing performance reductions across regions"""

cnn_df = pd.DataFrame(cnn_results)

original_accuracy = cnn_df.loc[
    cnn_df["region"] == "original", "accuracy"
].iloc[0]

original_f1 = cnn_df.loc[
    cnn_df["region"] == "original", "macro_f1"
].iloc[0]

cnn_df["accuracy_drop"] = (
    original_accuracy - cnn_df["accuracy"]
)

cnn_df["macro_f1_drop"] = (
    original_f1 - cnn_df["macro_f1"]
)

print(cnn_df)

cnn_df.to_csv(
    output_dir / "cnn_region_results.csv",
    index=False
)

# plot made by GPT

plt.figure(figsize=(9, 6))

sns.barplot(
    data=cnn_df,
    x="region",
    y="accuracy"
)

plt.title("CNN Accuracy Across Facial Regions")
plt.xlabel("Masked Region")
plt.ylabel("Test Accuracy")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    output_dir / "cnn_region_comparison.png",
    dpi=300
)

plt.close()

print("Facial region analysis complete")



###uses random forests


"""Loading our best performing classical machine learning models"""

classical_output_dir = BASE_DIR / "outputs"

image_size = 32
random_state = 301
n_estimators = 100

n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))

classical_models = {}

# confirming consistent class mappings

classes = [
    "angry", "disgust", "fear", "happy",
    "neutral", "sad", "surprise"
]

assert test_data.classes == classes


# loading our best performing random forest model

if RUN_RF:

    rf_path = classical_output_dir / "random_forest_depth30.joblib"

    if rf_path.exists():

        emotion_forest = joblib.load(rf_path)

    else:

        # loading our previously extracted image features

        with np.load(
            classical_output_dir / "train_pixel_features_32.npz"
        ) as data:

            X_train = data["X"]
            y_train = data["y"]

        # creating our random forest model for classification
        # adapted from lecture 7: random forests

        emotion_forest = RF(
            n_estimators=n_estimators,
            max_depth=30,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=n_jobs
        )

        print("Training selected Random Forest...")

        emotion_forest.fit(X_train, y_train)

        joblib.dump(
            emotion_forest,
            rf_path
        )

    assert emotion_forest.max_depth == 30

    classical_models["Random Forest"] = emotion_forest

    print("Random Forest loaded.")


# loading our best performing KNN model 

if RUN_KNN:

    knn_model = joblib.load(
        classical_output_dir / "knn_best_model.joblib"
    )

    assert knn_model.n_neighbors == 1

    classical_models["KNN"] = knn_model

    print("KNN loaded.")




"""Extracting features for our classical models
under different facial occlusion conditions"""

# creating features for machine learning
# adapted from lecture 14: image processing
# converting images to grayscale, resizing, and flattening

def extract_region_features(dataset, region):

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

        # applying our facial region mask---TBD

        image = Image.fromarray(image).convert("RGB")

        image = mask_region(image, region)

        image = np.array(image)

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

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



    #########
"""Evaluating our classical machine learning models
across different facial regions"""

classical_results = []

if RUN_RF or RUN_KNN:

    for region in regions:

        print(f"\nExtracting features: {region}")

        X_test, y_test = extract_region_features(
            test_data,
            region
        )

        for model_name, model in classical_models.items():

            print(f"Evaluating {model_name}: {region}")

            if model_name == "KNN":

                # rescaling pixel values to be between 0 and 1

                X_model = X_test.astype(np.float32) / 255.0

            else:

                X_model = X_test

            # generating predictions for our test dataset

            predictions = model.predict(X_model)

            # calculating performance metrics

            metrics = calculate_metrics(
                y_test,
                predictions
            )

            classical_results.append({

                "model": model_name,
                "region": region,
                **metrics

            })

            print(metrics)

            model_filename = model_name.lower().replace(" ", "_")

            # saving predictions for each facial region

            prediction_df = pd.DataFrame({

                "image": [
                    str(Path(path).relative_to(dataset_dir))
                    for path, _ in test_data.samples
                ],

                "actual": y_test,
                "predicted": predictions

            })

            prediction_df.to_csv(
                output_dir / (
                    f"{model_filename}_{region}_predictions.csv"
                ),
                index=False
            )

            # saving results after each evaluation

            pd.DataFrame(classical_results).to_csv(
                output_dir / "classical_region_results.csv",
                index=False
            )

            # creating a confusion matrix for our
            # original unmasked test images

            if region == "original":

                fig, ax = plt.subplots(figsize=(10, 8))

                ConfusionMatrixDisplay.from_predictions(
                    y_test,
                    predictions,
                    labels=range(len(classes)),
                    display_labels=classes,
                    cmap="Blues",
                    xticks_rotation=45,
                    ax=ax
                )

                plt.title(
                    f"{model_name} Test Confusion Matrix"
                )

                plt.tight_layout()

                plt.savefig(
                    output_dir / (
                        f"{model_filename}_test_confusion_matrix.png"
                    ),
                    dpi=300
                )

                plt.close()

####GPT produced
                

"""Comparing performance reductions across facial regions"""

if classical_results:

    classical_df = pd.DataFrame(classical_results)

    for model_name in classical_df["model"].unique():

        model_rows = classical_df["model"] == model_name

        original_accuracy = classical_df.loc[
            model_rows &
            (classical_df["region"] == "original"),
            "accuracy"
        ].iloc[0]

        original_f1 = classical_df.loc[
            model_rows &
            (classical_df["region"] == "original"),
            "macro_f1"
        ].iloc[0]

        classical_df.loc[model_rows, "accuracy_drop"] = (
            original_accuracy -
            classical_df.loc[model_rows, "accuracy"]
        )

        classical_df.loc[model_rows, "macro_f1_drop"] = (
            original_f1 -
            classical_df.loc[model_rows, "macro_f1"]
        )

    print(classical_df)

    classical_df.to_csv(
        output_dir / "classical_region_results.csv",
        index=False
    )



    """Comparing facial region importance across all three models"""

cnn_path = output_dir / "cnn_region_results.csv"

classical_path = output_dir / "classical_region_results.csv"

if cnn_path.exists() and classical_path.exists():

    cnn_df = pd.read_csv(cnn_path)

    classical_df = pd.read_csv(classical_path)

    results = pd.concat(
        [cnn_df, classical_df],
        ignore_index=True
    )

    results.to_csv(
        output_dir / "all_model_region_results.csv",
        index=False
    )

    print(results)

    # comparing final model performance on unmasked images

    final_results = results[
        results["region"] == "original"
    ]

    final_results.to_csv(
        output_dir / "final_model_comparison.csv",
        index=False
    )

    # plot made by GPT

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=results,
        x="region",
        y="accuracy",
        hue="model"
    )

    plt.title("Model Accuracy Across Facial Regions")
    plt.xlabel("Masked Region")
    plt.ylabel("Test Accuracy")
    plt.ylim(0, 1)

    plt.tight_layout()

    plt.savefig(
        output_dir / "all_model_region_comparison.png",
        dpi=300
    )

    plt.close()


    # comparing the reduction in classification performance

    masked_results = results[
        results["region"] != "original"
    ]

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=masked_results,
        x="region",
        y="accuracy_drop",
        hue="model"
    )

    plt.axhline(0, color="black", linewidth=1)

    plt.title("Facial Region Importance Across Models")
    plt.xlabel("Masked Facial Region")
    plt.ylabel("Reduction in Test Accuracy")

    plt.tight_layout()

    plt.savefig(
        output_dir / "facial_region_importance.png",
        dpi=300
    )

    plt.close()