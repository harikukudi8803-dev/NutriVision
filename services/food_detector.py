from pathlib import Path

from PIL import Image
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "model_assets" / "best.pt"
FALLBACK_MODEL_PATH = BASE_DIR / "model_assets" / "nutrivision_yolov8n_best.pt"


class FoodDetector:
    """YOLOv8 food region detector.

    Prefers the 1-class class-agnostic food localizer (model_assets/best.pt,
    mAP50=0.857) so it pairs cleanly with the 104-class EfficientNet-B0
    classifier in a two-stage detect-then-classify pipeline.
    """

    def __init__(self, model_path=None):
        if model_path is not None:
            resolved_path = Path(model_path)
        elif DEFAULT_MODEL_PATH.exists():
            resolved_path = DEFAULT_MODEL_PATH
        else:
            resolved_path = FALLBACK_MODEL_PATH

        if not resolved_path.exists():
            raise FileNotFoundError(f"YOLO model not found: {resolved_path}")

        self.model_path = resolved_path
        self.model = YOLO(str(resolved_path))
        self.class_names = self.model.names
        self.is_class_agnostic = len(self.class_names) == 1

        print("\n===================================")
        print("NutriVision Food Detector Loaded!")
        print("Model:", resolved_path.name)
        print("Classes:", self.class_names)
        print("===================================\n")

    def detect(
        self,
        image_source,
        confidence=0.25,
        iou=0.45,
        imgsz=640,
        max_detections=15,
    ):
        """Return detected food bounding boxes sorted left-to-right, top-to-bottom.

        Accepts either a file path or a PIL Image (preferred after EXIF transpose
        so rotated smartphone photos match cropped coordinates).
        """
        source = image_source if isinstance(image_source, Image.Image) else str(image_source)
        results = self.model.predict(
            source=source,
            conf=float(confidence),
            iou=float(iou),
            imgsz=int(imgsz),
            max_det=int(max_detections),
            verbose=False,
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0])
                food_name = self.class_names[class_id]
                score = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]

                detections.append({
                    "label": food_name,
                    "confidence": round(score * 100, 2),
                    "bounding_box": {
                        "x1": round(x1, 1),
                        "y1": round(y1, 1),
                        "x2": round(x2, 1),
                        "y2": round(y2, 1),
                    },
                })

        # Sort consistently: roughly top-to-bottom rows, then left-to-right
        detections.sort(
            key=lambda d: (
                round(d["bounding_box"]["y1"] / 80),
                d["bounding_box"]["x1"],
            )
        )
        return detections

    @staticmethod
    def crop_region(image: Image.Image, bounding_box: dict, padding_ratio: float = 0.08):
        """Crop a detected box with gentle padding so dish edges stay intact."""
        width, height = image.size
        x1 = bounding_box["x1"]
        y1 = bounding_box["y1"]
        x2 = bounding_box["x2"]
        y2 = bounding_box["y2"]

        pad_x = (x2 - x1) * padding_ratio
        pad_y = (y2 - y1) * padding_ratio

        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(width, int(round(x2 + pad_x)))
        cy2 = min(height, int(round(y2 + pad_y)))

        if cx2 <= cx1 or cy2 <= cy1:
            return image.copy()

        return image.crop((cx1, cy1, cx2, cy2))
