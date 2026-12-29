import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model_assets"

MODEL_PATH = MODEL_DIR / "nutrivision_efficientnet_b0.pth"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


class FoodClassifier:
    """EfficientNet-B0 classifier for 104 Indian food categories."""

    def __init__(self, model_path=None, class_names_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        self.class_names_path = Path(class_names_path) if class_names_path else CLASS_NAMES_PATH

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")

        if not self.class_names_path.exists():
            raise FileNotFoundError(f"Class names file not found: {self.class_names_path}")

        with open(self.class_names_path, "r", encoding="utf-8") as file:
            self.class_names = json.load(file)

        if not isinstance(self.class_names, list) or len(self.class_names) < 3:
            raise ValueError("class_names.json must be a JSON list with at least 3 classes.")

        self.model = models.efficientnet_b0(weights=None)
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, len(self.class_names))

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=False,
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.metadata = {
            "architecture": checkpoint.get("architecture", "efficientnet_b0"),
            "num_classes": checkpoint.get("num_classes", len(self.class_names)),
            "best_epoch": checkpoint.get("best_epoch"),
            "test_accuracy": checkpoint.get("test_accuracy"),
            "test_f1": checkpoint.get("test_f1"),
        }

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        print("\n===================================")
        print("NutriVision Food Classifier Loaded!")
        print("Device:", self.device)
        print("Architecture:", self.metadata["architecture"])
        print("Number of Classes:", len(self.class_names))
        print("===================================\n")

    def predict_pil(self, image: Image.Image, top_k: int = 3) -> dict:
        """Run Top-K classification on an in-memory PIL Image."""
        rgb_image = image.convert("RGB")
        image_tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        k = min(max(1, int(top_k)), len(self.class_names))

        with torch.inference_mode():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            top_probabilities, top_indices = torch.topk(probabilities, k=k, dim=1)

        predictions = [
            {
                "food_name": self.class_names[index.item()],
                "confidence": round(probability.item() * 100, 2),
            }
            for probability, index in zip(top_probabilities[0], top_indices[0])
        ]

        return {
            "food_name": predictions[0]["food_name"],
            "confidence": predictions[0]["confidence"],
            "top_predictions": predictions,
        }

    def predict(self, image_path, top_k: int = 3) -> dict:
        """Run Top-K classification on an image file path."""
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")

        try:
            with Image.open(image_path) as image:
                return self.predict_pil(image, top_k=top_k)
        except Exception as error:
            raise ValueError(f"Unable to read image: {error}") from error
