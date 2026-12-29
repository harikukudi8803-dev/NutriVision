import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from services.food_classifier import FoodClassifier
from services.food_detector import FoodDetector
from services.gradcam import generate_gradcam_overlay
from services.nutrition_service import NutritionService


BASE_DIR = Path(__file__).resolve().parent.parent
YOLO81_MODEL_PATH = BASE_DIR / "model_assets" / "nutrivision_yolov8n_best.pt"

BOX_PALETTE = [
    (22, 138, 92),    # Emerald
    (230, 126, 34),   # Amber/Orange
    (41, 128, 185),   # Blue
    (155, 89, 182),   # Purple
    (211, 84, 0),     # Burnt Orange
    (22, 160, 133),   # Teal
    (192, 57, 43),    # Crimson
    (52, 73, 94),     # Slate
]


def _load_font(size: int):
    for candidate in (
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _box_iou(box_a: dict, box_b: dict) -> float:
    ax1, ay1, ax2, ay2 = box_a["x1"], box_a["y1"], box_a["x2"], box_a["y2"]
    bx1, by1, bx2, by2 = box_b["x1"], box_b["y1"], box_b["x2"], box_b["y2"]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


class MealAnalyzer:
    """Three-model NutriVision pipeline:
    - detector (best.pt): 1-class class-agnostic food localizer (Val mAP@50 85.73%)
    - specialist_detector (nutrivision_yolov8n_best.pt): 81-class Indian food detector
    - classifier (nutrivision_efficientnet_b0.pth): 104-class EfficientNet-B0 classifier

    Supports modes:
      - 'two_stage': best.pt -> crops -> EfficientNet-B0 (default)
      - 'yolo81':    nutrivision_yolov8n_best.pt direct 81-class detection
      - 'ensemble':  merges boxes from BOTH YOLO models + EfficientNet-B0 + 81-class cross-check
    """

    def __init__(self, detector=None, specialist_detector=None, classifier=None, nutrition=None):
        self.detector = detector or FoodDetector()
        if specialist_detector is not None:
            self.specialist_detector = specialist_detector
        elif YOLO81_MODEL_PATH.exists():
            try:
                self.specialist_detector = FoodDetector(model_path=YOLO81_MODEL_PATH)
            except Exception as exc:
                print(f"WARNING: Could not load 81-class YOLO detector: {exc}")
                self.specialist_detector = None
        else:
            self.specialist_detector = None

        self.classifier = classifier or FoodClassifier()
        self.nutrition = nutrition or NutritionService()

    def _draw_annotations(self, image: Image.Image, items: list, output_path: Path):
        annotated = image.convert("RGB").copy()
        draw = ImageDraw.Draw(annotated)
        img_w, img_h = annotated.size

        stroke = max(3, int(round(min(img_w, img_h) / 180)))
        font_size = max(14, int(round(min(img_w, img_h) / 34)))
        font = _load_font(font_size)

        for item in items:
            bbox = item.get("bbox")
            if not bbox:
                continue

            color = BOX_PALETTE[(item["item_index"] - 1) % len(BOX_PALETTE)]
            x1 = max(0, bbox["x1"])
            y1 = max(0, bbox["y1"])
            x2 = min(img_w - 1, bbox["x2"])
            y2 = min(img_h - 1, bbox["y2"])

            draw.rectangle([x1, y1, x2, y2], outline=color, width=stroke)

            label_text = f"#{item['item_index']} {item['display_name']} ({item['confidence']:.0f}%)"
            text_box = draw.textbbox((0, 0), label_text, font=font)
            text_w = text_box[2] - text_box[0]
            text_h = text_box[3] - text_box[1]
            pad_x = 8
            pad_y = 5

            pill_w = text_w + pad_x * 2
            pill_h = text_h + pad_y * 2
            pill_x1 = max(0, min(x1, img_w - pill_w))
            pill_y1 = y1 - pill_h - 2 if y1 - pill_h - 2 >= 0 else min(y1 + stroke, img_h - pill_h)

            draw.rectangle(
                [pill_x1, pill_y1, pill_x1 + pill_w, pill_y1 + pill_h],
                fill=color,
            )
            draw.text(
                (pill_x1 + pad_x, pill_y1 + pad_y - text_box[1]),
                label_text,
                fill=(255, 255, 255),
                font=font,
            )

        annotated.save(output_path, format="JPEG", quality=92)

    @staticmethod
    def _merge_detections(primary: list, secondary: list, iou_threshold: float = 0.45) -> list:
        """Keep all primary (best.pt) boxes, attach overlapping 81-class label, add missed boxes."""
        merged = []
        for det in primary:
            entry = dict(det)
            entry["source"] = "best.pt"
            entry["yolo81_label"] = None
            entry["yolo81_confidence"] = None
            best_iou = 0.0
            for sec in secondary:
                ov = _box_iou(det["bounding_box"], sec["bounding_box"])
                if ov >= iou_threshold and ov > best_iou:
                    best_iou = ov
                    entry["yolo81_label"] = sec["label"]
                    entry["yolo81_confidence"] = sec["confidence"]
            merged.append(entry)

        for sec in secondary:
            if all(_box_iou(sec["bounding_box"], m["bounding_box"]) < iou_threshold for m in merged):
                merged.append({
                    "label": sec["label"],
                    "confidence": sec["confidence"],
                    "bounding_box": sec["bounding_box"],
                    "source": "yolov8n_81",
                    "yolo81_label": sec["label"],
                    "yolo81_confidence": sec["confidence"],
                })

        merged.sort(
            key=lambda d: (
                round(d["bounding_box"]["y1"] / 80),
                d["bounding_box"]["x1"],
            )
        )
        return merged

    def analyze(
        self,
        image_path: Path,
        output_dir: Path,
        annotated_filename: str,
        conf_threshold: float = 0.25,
        portion_scale: float = 1.0,
        detector_mode: str = "two_stage",
        generate_gradcam: bool = False,
        gradcam_filename: str | None = None,
    ) -> dict:
        start_time = time.perf_counter()
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        conf_threshold = max(0.05, min(0.90, float(conf_threshold)))
        if detector_mode not in {"two_stage", "yolo81", "ensemble"}:
            detector_mode = "two_stage"
        if detector_mode in {"yolo81", "ensemble"} and self.specialist_detector is None:
            detector_mode = "two_stage"

        with Image.open(image_path) as raw_img:
            image = ImageOps.exif_transpose(raw_img).convert("RGB")
        img_w, img_h = image.size
        img_area = max(1.0, float(img_w * img_h))

        # Run selected detector(s) on EXIF-transposed PIL image
        if detector_mode == "yolo81":
            detections = self.specialist_detector.detect(
                image_source=image,
                confidence=conf_threshold,
                iou=0.45,
                imgsz=640,
                max_detections=12,
            )
            for d in detections:
                d["source"] = "yolov8n_81"
                d["yolo81_label"] = d["label"]
                d["yolo81_confidence"] = d["confidence"]
        elif detector_mode == "ensemble":
            primary_dets = self.detector.detect(
                image_source=image,
                confidence=conf_threshold,
                iou=0.45,
                imgsz=640,
                max_detections=12,
            )
            secondary_dets = self.specialist_detector.detect(
                image_source=image,
                confidence=max(0.15, conf_threshold),
                iou=0.45,
                imgsz=640,
                max_detections=12,
            )
            detections = self._merge_detections(primary_dets, secondary_dets, iou_threshold=0.45)
        else:
            detections = self.detector.detect(
                image_source=image,
                confidence=conf_threshold,
                iou=0.45,
                imgsz=640,
                max_detections=12,
            )
            for d in detections:
                d["source"] = "best.pt"
                d["yolo81_label"] = None
                d["yolo81_confidence"] = None

        items = []
        gradcam_canvas = image.copy() if generate_gradcam else None

        if detections:
            actual_mode = detector_mode
            for idx, det in enumerate(detections, start=1):
                bbox = det["bounding_box"]
                crop = self.detector.crop_region(image, bbox, padding_ratio=0.08)

                if detector_mode == "yolo81":
                    food_key = self.nutrition.canonical_key(det["label"])
                    conf_pct = det["confidence"]
                    raw_top_preds = [{
                        "food_name": det["label"],
                        "confidence": conf_pct,
                    }]
                else:
                    prediction = self.classifier.predict_pil(crop, top_k=3)
                    food_key = self.nutrition.canonical_key(prediction["food_name"])
                    conf_pct = prediction["confidence"]
                    raw_top_preds = list(prediction["top_predictions"])

                    # In ensemble mode, add 81-class label as a quick-pick option if different
                    y81_lbl = det.get("yolo81_label")
                    y81_conf = det.get("yolo81_confidence")
                    if y81_lbl:
                        y81_key = self.nutrition.canonical_key(y81_lbl)
                        if all(self.nutrition.canonical_key(p["food_name"]) != y81_key for p in raw_top_preds):
                            raw_top_preds.append({"food_name": y81_key, "confidence": y81_conf or 0.0})
                        # Fallback to confident 81-class specialist when EfficientNet is uncertain
                        if conf_pct < 40.0 and (y81_conf or 0.0) >= 60.0:
                            food_key = y81_key
                            conf_pct = y81_conf

                if generate_gradcam and gradcam_canvas is not None:
                    try:
                        cam_crop = generate_gradcam_overlay(self.classifier, crop)
                        pad_x = (bbox["x2"] - bbox["x1"]) * 0.08
                        pad_y = (bbox["y2"] - bbox["y1"]) * 0.08
                        px1 = max(0, int(round(bbox["x1"] - pad_x)))
                        py1 = max(0, int(round(bbox["y1"] - pad_y)))
                        px2 = min(img_w, int(round(bbox["x2"] + pad_x)))
                        py2 = min(img_h, int(round(bbox["y2"] + pad_y)))
                        if px2 > px1 and py2 > py1:
                            gradcam_canvas.paste(cam_crop.resize((px2 - px1, py2 - py1)), (px1, py1))
                    except Exception:
                        pass

                box_w = max(1.0, bbox["x2"] - bbox["x1"])
                box_h = max(1.0, bbox["y2"] - bbox["y1"])
                box_area_ratio = (box_w * box_h) / img_area

                weight_g = self.nutrition.estimate_portion_weight(
                    food_key=food_key,
                    box_area_ratio=box_area_ratio,
                    mode="detected",
                )
                weight_g = max(20.0, round((weight_g * float(portion_scale)) / 5.0) * 5.0)
                nutr = self.nutrition.calculate_nutrition(food_key, weight_g)

                top_predictions = [
                    {
                        "food_name": self.nutrition.canonical_key(p["food_name"]),
                        "display_name": self.nutrition.get_food_info(p["food_name"])["display_name"],
                        "confidence": p["confidence"],
                    }
                    for p in raw_top_preds
                ]

                items.append({
                    "item_index": idx,
                    "color_hex": "#%02x%02x%02x" % BOX_PALETTE[(idx - 1) % len(BOX_PALETTE)],
                    "food_key": nutr["food_key"],
                    "display_name": nutr["display_name"],
                    "category": nutr["category"],
                    "confidence": conf_pct,
                    "detection_confidence": det["confidence"],
                    "detector_source": det.get("source", "best.pt"),
                    "yolo81_label": det.get("yolo81_label"),
                    "yolo81_confidence": det.get("yolo81_confidence"),
                    "low_confidence": conf_pct < 55.0,
                    "top_predictions": top_predictions,
                    "bbox": bbox,
                    "serving_unit": nutr["serving_unit"],
                    "default_serving_g": nutr["default_serving_g"],
                    "estimated_weight_g": nutr["estimated_weight_g"],
                    "calories_per_100g": nutr["calories_per_100g"],
                    "calories_kcal": nutr["calories_kcal"],
                    "protein_g": nutr["protein_g"],
                    "carbs_g": nutr["carbs_g"],
                    "fat_g": nutr["fat_g"],
                    "fiber_g": nutr["fiber_g"],
                })

            annotated_path = output_dir / annotated_filename
            self._draw_annotations(image, items, annotated_path)
            saved_annotated = annotated_filename
        else:
            actual_mode = "whole_image"
            prediction = self.classifier.predict_pil(image, top_k=3)
            food_key = self.nutrition.canonical_key(prediction["food_name"])
            weight_g = self.nutrition.estimate_portion_weight(
                food_key=food_key,
                mode="whole_image",
            )
            weight_g = max(20.0, round((weight_g * float(portion_scale)) / 5.0) * 5.0)
            nutr = self.nutrition.calculate_nutrition(food_key, weight_g)
            if generate_gradcam and gradcam_canvas is not None:
                try:
                    gradcam_canvas = generate_gradcam_overlay(self.classifier, image)
                except Exception:
                    pass
            top_predictions = [
                {
                    "food_name": self.nutrition.canonical_key(p["food_name"]),
                    "display_name": self.nutrition.get_food_info(p["food_name"])["display_name"],
                    "confidence": p["confidence"],
                }
                for p in prediction["top_predictions"]
            ]

            items.append({
                "item_index": 1,
                "color_hex": "#%02x%02x%02x" % BOX_PALETTE[0],
                "food_key": nutr["food_key"],
                "display_name": nutr["display_name"],
                "category": nutr["category"],
                "confidence": prediction["confidence"],
                "detection_confidence": None,
                "detector_source": "whole_image",
                "yolo81_label": None,
                "yolo81_confidence": None,
                "low_confidence": prediction["confidence"] < 55.0,
                "top_predictions": top_predictions,
                "bbox": None,
                "serving_unit": nutr["serving_unit"],
                "default_serving_g": nutr["default_serving_g"],
                "estimated_weight_g": nutr["estimated_weight_g"],
                "calories_per_100g": nutr["calories_per_100g"],
                "calories_kcal": nutr["calories_kcal"],
                "protein_g": nutr["protein_g"],
                "carbs_g": nutr["carbs_g"],
                "fat_g": nutr["fat_g"],
                "fiber_g": nutr["fiber_g"],
            })
            saved_annotated = None

        saved_gradcam = None
        if generate_gradcam and gradcam_canvas is not None and gradcam_filename:
            gradcam_path = output_dir / gradcam_filename
            if detections:
                self._draw_annotations(gradcam_canvas, items, gradcam_path)
            else:
                gradcam_canvas.save(gradcam_path, format="JPEG", quality=92)
            saved_gradcam = gradcam_filename

        totals = self.nutrition.aggregate_totals(items)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

        return {
            "detection_mode": actual_mode,
            "num_items": len(items),
            "items": items,
            "totals": totals,
            "primary_food": items[0]["display_name"],
            "primary_confidence": items[0]["confidence"],
            "annotated_filename": saved_annotated,
            "gradcam_filename": saved_gradcam,
            "conf_threshold": conf_threshold,
            "inference_ms": elapsed_ms,
            "models": {
                "detector": self.detector.model_path.name,
                "detector_type": "1-class food" if self.detector.is_class_agnostic else f"{len(self.detector.class_names)}-class",
                "specialist_detector": self.specialist_detector.model_path.name if self.specialist_detector else None,
                "classifier": f"{self.classifier.metadata['architecture']} ({self.classifier.metadata['num_classes']} classes)",
            },
            "nutrition_source": self.nutrition.metadata.get("source", ""),
            "disclaimer": self.nutrition.metadata.get("disclaimer", ""),
        }
