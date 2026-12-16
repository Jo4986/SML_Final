# used gpt to write script to put exact percentages for comparision table
import torch
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

checkpoints = {
    "Baseline": "cnn_baseline_outputs/resnet50_baseline.pth",
    "Learning Rate": "cnn_learning_rate_outputs/resnet50_baseline.pth",
    "Hidden Size": "cnn_hidden_size_outputs/resnet50_baseline.pth",
    "Dropout": "cnn_droupout_outputs/resnet50_baseline.pth"
}

results = []

for name, path in checkpoints.items():

    checkpoint = torch.load(
        BASE_DIR / path,
        map_location="cpu"
    )

    history = checkpoint["history"]

    print(f"\n{name}")
    print("-" * 50)

    for i in range(len(history["train_acc"])):
        print(
            f"Epoch {i+1}: "
            f"Train Acc: {history['train_acc'][i]:.4f}, "
            f"Val Acc: {history['val_acc'][i]:.4f}, "
            f"Train Loss: {history['train_loss'][i]:.4f}, "
            f"Val Loss: {history['val_loss'][i]:.4f}"
        )

    best_epoch = history["val_acc"].index(
        max(history["val_acc"])
    )

    results.append({
        "Model": name,
        "Learning Rate": checkpoint["learning_rate"],
        "Hidden Size": checkpoint["hidden_size"],
        "Dropout": checkpoint["dropout"],
        "Best Epoch": best_epoch + 1,
        "Train Accuracy": history["train_acc"][best_epoch],
        "Validation Accuracy": history["val_acc"][best_epoch],
        "Final Train Accuracy": history["train_acc"][-1],
        "Final Validation Accuracy": history["val_acc"][-1]
    })

df = pd.DataFrame(results)

print("\nHYPERPARAMETER COMPARISON")
print(df.to_string(index=False))

df.to_csv(
    BASE_DIR / "cnn_hyperparameter_results.csv",
    index=False
)