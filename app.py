import csv
import io
import json
import math
import os
import secrets
import time
import uuid
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from PIL import Image, UnidentifiedImageError
from sqlalchemy import func, inspect, text
from werkzeug.utils import secure_filename

from config import Config
from extensions import db
from models import FoodAnalysis, MealItem, NutritionItem, User
from services.ai_assistant import GeminiNutritionAssistant
from services.dietary_service import check_item_warnings
from services.meal_analyzer import MealAnalyzer


ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
SAMPLE_DEMOS = {
    "thali": {"filename": "food_test.jpg", "label": "Multi-Dish Indian Meal", "meal_type": "Lunch"},
    "pizza": {"filename": "pizza.jpg", "label": "Single Pizza", "meal_type": "Snack"},
    "feast": {"filename": "food_test1.jpg", "label": "Indian Feast Table", "meal_type": "Dinner"},
}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _safe_extension(filename: str | None) -> str:
    """Safely extract an allowed image extension even when filenames contain emoji/Unicode."""
    raw = filename or ""
    if "." in raw:
        ext = raw.rsplit(".", 1)[1].lower().strip()
        if ext in ALLOWED_EXTENSIONS:
            return ext
    cleaned = secure_filename(raw)
    if "." in cleaned:
        ext = cleaned.rsplit(".", 1)[1].lower().strip()
        if ext in ALLOWED_EXTENSIONS:
            return ext
    return "jpg"


def _safe_float(value, default: float, min_val: float, max_val: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(min_val, min(max_val, num))


def _csv_safe(value):
    """Prevent spreadsheet formula injection (=, +, -, @) in exported CSV cells."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


def _is_safe_next_url(target: str | None) -> bool:
    if not target:
        return False
    return target.startswith("/") and not target.startswith("//") and not target.startswith("/\\")


def _default_meal_type_by_hour() -> str:
    hour = datetime.now().hour
    if 5 <= hour < 11:
        return "Breakfast"
    if 11 <= hour < 16:
        return "Lunch"
    if 16 <= hour < 19:
        return "Snack"
    return "Dinner"


def _ensure_sqlite_columns():
    """Safely add new columns to an existing SQLite DB created before this upgrade."""
    inspector = inspect(db.engine)
    migrations = {
        "user": [
            ("daily_calorie_goal", "INTEGER NOT NULL DEFAULT 2000"),
            ("age", "INTEGER"),
            ("gender", "VARCHAR(16)"),
            ("height_cm", "FLOAT"),
            ("weight_kg", "FLOAT"),
            ("activity_level", "VARCHAR(24) NOT NULL DEFAULT 'moderate'"),
            ("fitness_goal", "VARCHAR(24) NOT NULL DEFAULT 'maintain'"),
            ("macro_preset", "VARCHAR(24) NOT NULL DEFAULT 'balanced'"),
            ("protein_goal_g", "INTEGER NOT NULL DEFAULT 120"),
            ("carbs_goal_g", "INTEGER NOT NULL DEFAULT 225"),
            ("fat_goal_g", "INTEGER NOT NULL DEFAULT 65"),
            ("diet_preference", "VARCHAR(24) NOT NULL DEFAULT 'anything'"),
            ("allergens_json", "TEXT NOT NULL DEFAULT '[]'"),
            ("default_conf_threshold", "FLOAT NOT NULL DEFAULT 0.25"),
            ("default_portion_scale", "FLOAT NOT NULL DEFAULT 1.0"),
            ("preferred_unit_mode", "VARCHAR(16) NOT NULL DEFAULT 'grams'"),
            ("is_admin", "BOOLEAN NOT NULL DEFAULT 0"),
            ("is_active", "BOOLEAN NOT NULL DEFAULT 1"),
            ("created_at", "DATETIME"),
        ],
        "nutrition_item": [
            ("diet_type", "VARCHAR(16) NOT NULL DEFAULT 'veg'"),
            ("allergens_json", "TEXT NOT NULL DEFAULT '[]'"),
        ],
        "food_analysis": [
            ("annotated_filename", "VARCHAR(255)"),
            ("detection_mode", "VARCHAR(32) NOT NULL DEFAULT 'whole_image'"),
            ("meal_type", "VARCHAR(24) NOT NULL DEFAULT 'Meal'"),
            ("confidence", "FLOAT"),
            ("protein_g", "FLOAT DEFAULT 0.0"),
            ("carbs_g", "FLOAT DEFAULT 0.0"),
            ("fat_g", "FLOAT DEFAULT 0.0"),
            ("fiber_g", "FLOAT DEFAULT 0.0"),
        ],
    }

    with db.engine.begin() as conn:
        for table_name, columns in migrations.items():
            if table_name not in inspector.get_table_names():
                continue
            existing = {col["name"] for col in inspector.get_columns(table_name)}
            for col_name, col_def in columns:
                if col_name not in existing:
                    conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}"))


def _serialize_analysis(analysis: FoodAnalysis, user: User | None = None, nutrition_service=None) -> dict:
    diet_pref = user.diet_preference if user else "anything"
    user_allergens = user.allergens if user else []

    items_payload = []
    for item in analysis.items:
        top_preds = []
        if item.top_predictions_json:
            try:
                top_preds = json.loads(item.top_predictions_json)
            except json.JSONDecodeError:
                top_preds = []
        bbox = None
        if item.bbox_json:
            try:
                bbox = json.loads(item.bbox_json)
            except json.JSONDecodeError:
                bbox = None

        food_info = nutrition_service.get_food_info(item.food_key) if nutrition_service else {}
        warnings = check_item_warnings(
            food_key=item.food_key,
            diet_preference=diet_pref,
            user_allergens=user_allergens,
            item_diet_type=food_info.get("diet_type"),
            item_allergens=food_info.get("allergens"),
        )

        items_payload.append({
            "id": item.id,
            "item_index": item.item_index,
            "color_hex": item.color_hex,
            "food_key": item.food_key,
            "display_name": item.display_name,
            "category": item.category,
            "diet_type": food_info.get("diet_type", "veg"),
            "warnings": warnings,
            "confidence": round(item.confidence or 0.0, 2),
            "detection_confidence": item.detection_confidence,
            "low_confidence": (item.confidence or 0.0) < 55.0,
            "top_predictions": top_preds,
            "bbox": bbox,
            "serving_unit": item.serving_unit,
            "default_serving_g": item.default_serving_g,
            "estimated_weight_g": item.estimated_weight_g,
            "calories_per_100g": item.calories_per_100g,
            "calories_kcal": item.calories_kcal,
            "protein_g": item.protein_g,
            "carbs_g": item.carbs_g,
            "fat_g": item.fat_g,
            "fiber_g": item.fiber_g,
        })

    return {
        "id": analysis.id,
        "detection_mode": analysis.detection_mode,
        "meal_type": analysis.meal_type or "Meal",
        "num_items": len(items_payload),
        "primary_food": analysis.predicted_food,
        "primary_confidence": round(analysis.confidence or 0.0, 2) if analysis.confidence is not None else None,
        "image_url": url_for("uploaded_file", filename=analysis.image_filename),
        "annotated_url": (
            url_for("uploaded_file", filename=analysis.annotated_filename)
            if analysis.annotated_filename
            else None
        ),
        "created_at": analysis.created_at.strftime("%Y-%m-%d %H:%M") if analysis.created_at else "",
        "items": items_payload,
        "totals": {
            "total_calories_kcal": round(analysis.calories_kcal or 0.0, 1),
            "total_weight_g": round(analysis.estimated_weight_g or 0.0, 1),
            "total_protein_g": round(analysis.protein_g or 0.0, 1),
            "total_carbs_g": round(analysis.carbs_g or 0.0, 1),
            "total_fat_g": round(analysis.fat_g or 0.0, 1),
            "total_fiber_g": round(analysis.fiber_g or 0.0, 1),
        },
    }


def _persist_analysis(
    unique_filename: str,
    pipeline_result: dict,
    user_id: int | None,
    meal_type: str = "Meal",
) -> FoodAnalysis:
    analysis = FoodAnalysis(
        user_id=user_id,
        image_filename=unique_filename,
        annotated_filename=pipeline_result["annotated_filename"],
        detection_mode=pipeline_result["detection_mode"],
        meal_type=meal_type or "Meal",
        predicted_food=pipeline_result["primary_food"],
        confidence=pipeline_result["primary_confidence"],
    )
    db.session.add(analysis)
    db.session.flush()

    for item in pipeline_result["items"]:
        meal_item = MealItem(
            analysis_id=analysis.id,
            item_index=item["item_index"],
            color_hex=item["color_hex"],
            food_key=item["food_key"],
            display_name=item["display_name"],
            category=item["category"],
            confidence=item["confidence"],
            detection_confidence=item["detection_confidence"],
            top_predictions_json=json.dumps(item["top_predictions"]),
            bbox_json=json.dumps(item["bbox"]) if item["bbox"] else None,
            serving_unit=item["serving_unit"],
            default_serving_g=item["default_serving_g"],
            estimated_weight_g=item["estimated_weight_g"],
            calories_per_100g=item["calories_per_100g"],
            calories_kcal=item["calories_kcal"],
            protein_g=item["protein_g"],
            carbs_g=item["carbs_g"],
            fat_g=item["fat_g"],
            fiber_g=item["fiber_g"],
        )
        db.session.add(meal_item)

    db.session.flush()
    db.session.refresh(analysis)
    analysis.recalculate_totals()
    db.session.commit()
    return analysis


def _bootstrap_admin_from_env():
    """Optional cloud-deploy helper: auto-create/promote admin if ADMIN_EMAIL & ADMIN_PASSWORD are set."""
    admin_email = (os.environ.get("ADMIN_EMAIL") or "").strip().lower()
    admin_password = (os.environ.get("ADMIN_PASSWORD") or "").strip()
    admin_username = (os.environ.get("ADMIN_USERNAME") or "admin").strip()
    if not admin_email or len(admin_password) < 6:
        return

    user = User.query.filter((User.email == admin_email) | (User.username == admin_username)).first()
    if user:
        user.is_admin = True
        user.is_active = True
    else:
        user = User(
            username=admin_username,
            email=admin_email,
            is_admin=True,
            is_active=True,
            daily_calorie_goal=2000,
        )
        user.set_password(admin_password)
        db.session.add(user)
    db.session.commit()


def create_app(analyzer=None, assistant=None):
    app = Flask(__name__)
    app.config.from_object(Config)

    db.init_app(app)

    meal_analyzer = analyzer or MealAnalyzer()
    ai_assistant = assistant or GeminiNutritionAssistant()
    app.config["MEAL_ANALYZER"] = meal_analyzer
    app.config["AI_ASSISTANT"] = ai_assistant

    with app.app_context():
        db.create_all()
        _ensure_sqlite_columns()
        meal_analyzer.nutrition.seed_database(db.session, NutritionItem)
        _bootstrap_admin_from_env()

    def get_food_choices():
        return meal_analyzer.nutrition.list_food_choices()

    def get_csrf_token():
        token = session.get("_csrf_token")
        if not token:
            token = secrets.token_urlsafe(32)
            session["_csrf_token"] = token
        return token

    @app.before_request
    def protect_csrf():
        if app.config.get("TESTING") or request.method != "POST":
            return None
        # Keep external REST API stateless
        if request.path == "/api/predict":
            return None
        expected = session.get("_csrf_token")
        provided = request.form.get("csrf_token") or request.headers.get("X-CSRFToken")
        if not expected or not provided or not secrets.compare_digest(expected, provided):
            if request.is_json or request.path.startswith("/api/") or "/item/" in request.path:
                return jsonify({"error": "Invalid or missing CSRF token. Refresh the page."}), 400
            abort(400)
        return None

    def get_current_user():
        uid = session.get("user_id")
        if not uid:
            return None
        user = db.session.get(User, uid)
        if not user or not user.is_active:
            session.pop("user_id", None)
            return None
        return user

    def login_required(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            if not get_current_user():
                flash("Please sign in to access this page.", "warning")
                return redirect(url_for("login", next=request.path))
            return view_func(*args, **kwargs)
        return wrapped

    def admin_required(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            user = get_current_user()
            if not user:
                flash("Please sign in with an admin account to access the Admin Dashboard.", "warning")
                return redirect(url_for("login", next=request.path))
            if not user.is_admin:
                abort(403)
            return view_func(*args, **kwargs)
        return wrapped

    @app.context_processor
    def inject_globals():
        return {
            "current_user": get_current_user(),
            "csrf_token": get_csrf_token,
            "ai_configured": ai_assistant.is_configured,
        }

    def _delete_analysis_files(analysis: FoodAnalysis):
        upload_dir = Path(app.config["UPLOAD_FOLDER"])
        candidates = [analysis.image_filename, analysis.annotated_filename]
        if analysis.image_filename and "." in analysis.image_filename:
            stem = analysis.image_filename.rsplit(".", 1)[0]
            candidates.append(f"{stem}_gradcam.jpg")
        for fname in candidates:
            if fname:
                path = upload_dir / fname
                if path.exists():
                    try:
                        path.unlink()
                    except OSError:
                        pass

    def _run_pipeline_on_saved_image(
        image_path: Path,
        unique_filename: str,
        annotated_filename: str,
        gradcam_filename: str | None,
        conf_threshold: float,
        portion_scale: float,
        meal_type: str,
        generate_gradcam: bool,
        detector_mode: str = "ensemble",
    ):
        upload_dir = Path(app.config["UPLOAD_FOLDER"])
        pipeline_result = meal_analyzer.analyze(
            image_path=image_path,
            output_dir=upload_dir,
            annotated_filename=annotated_filename,
            conf_threshold=conf_threshold,
            portion_scale=portion_scale,
            detector_mode=detector_mode,
            generate_gradcam=generate_gradcam,
            gradcam_filename=gradcam_filename,
        )
        current_user = get_current_user()
        analysis = _persist_analysis(
            unique_filename=unique_filename,
            pipeline_result=pipeline_result,
            user_id=current_user.id if current_user else None,
            meal_type=meal_type,
        )
        return analysis, pipeline_result

    def _save_and_analyze(
        file_storage,
        conf_threshold: float,
        portion_scale: float = 1.0,
        meal_type: str = "Meal",
        generate_gradcam: bool = False,
        detector_mode: str = "ensemble",
    ):
        extension = _safe_extension(file_storage.filename)
        stem = uuid.uuid4().hex
        unique_filename = f"{stem}.{extension}"
        annotated_filename = f"{stem}_annotated.jpg"
        gradcam_filename = f"{stem}_gradcam.jpg" if generate_gradcam else None

        upload_dir = Path(app.config["UPLOAD_FOLDER"])
        upload_dir.mkdir(parents=True, exist_ok=True)
        image_path = upload_dir / unique_filename

        file_storage.save(image_path)

        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception:
            if image_path.exists():
                image_path.unlink()
            raise

        try:
            return _run_pipeline_on_saved_image(
                image_path=image_path,
                unique_filename=unique_filename,
                annotated_filename=annotated_filename,
                gradcam_filename=gradcam_filename,
                conf_threshold=conf_threshold,
                portion_scale=portion_scale,
                meal_type=meal_type,
                generate_gradcam=generate_gradcam,
            )
        except Exception:
            db.session.rollback()
            for p in (
                image_path,
                upload_dir / annotated_filename,
                upload_dir / gradcam_filename if gradcam_filename else None,
            ):
                if p and p.exists():
                    p.unlink()
            raise

    def _home_defaults():
        user = get_current_user()
        return {
            "default_conf": user.default_conf_threshold if user else 0.25,
            "default_scale": user.default_portion_scale if user else 1.0,
            "default_meal_type": _default_meal_type_by_hour(),
            "sample_demos": SAMPLE_DEMOS,
        }

    def _get_today_summary(user: User | None) -> dict:
        today = datetime.now(timezone.utc).date()
        query = FoodAnalysis.query
        if user:
            query = query.filter_by(user_id=user.id)
        else:
            query = query.filter_by(user_id=None)

        totals = {"calories": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0}
        for m in query.order_by(FoodAnalysis.created_at.desc()).limit(30).all():
            if m.created_at and m.created_at.date() == today:
                totals["calories"] += float(m.calories_kcal or 0.0)
                totals["protein"] += float(m.protein_g or 0.0)
                totals["carbs"] += float(m.carbs_g or 0.0)
                totals["fat"] += float(m.fat_g or 0.0)
        return {k: round(v, 1) for k, v in totals.items()}

    @app.route("/")
    def home():
        return render_template(
            "index.html",
            food_choices=get_food_choices(),
            nutrition_meta=meal_analyzer.nutrition.metadata,
            **_home_defaults(),
        )

    @app.route("/health")
    def health():
        return jsonify({
            "status": "ok",
            "project": "NutriVision",
            "pipeline": "two-stage (YOLOv8 -> EfficientNet-B0 -> Nutrition)",
            "detector_model": meal_analyzer.detector.model_path.name,
            "detector_classes": len(meal_analyzer.detector.class_names),
            "specialist_detector_model": (
                meal_analyzer.specialist_detector.model_path.name
                if meal_analyzer.specialist_detector
                else None
            ),
            "specialist_detector_classes": (
                len(meal_analyzer.specialist_detector.class_names)
                if meal_analyzer.specialist_detector
                else 0
            ),
            "classifier_classes": len(meal_analyzer.classifier.class_names),
            "nutrition_entries": meal_analyzer.nutrition.num_foods,
            "ai_assistant_configured": ai_assistant.is_configured,
        })

    @app.route("/predict", methods=["POST"])
    def predict():
        if "food_image" not in request.files:
            return render_template(
                "index.html",
                error="Please select a food image.",
                food_choices=get_food_choices(),
                nutrition_meta=meal_analyzer.nutrition.metadata,
                **_home_defaults(),
            ), 400

        file = request.files["food_image"]
        if not file or file.filename == "":
            return render_template(
                "index.html",
                error="No image selected.",
                food_choices=get_food_choices(),
                nutrition_meta=meal_analyzer.nutrition.metadata,
                **_home_defaults(),
            ), 400

        if not allowed_file(file.filename):
            return render_template(
                "index.html",
                error="Please upload JPG, JPEG, PNG, or WEBP images.",
                food_choices=get_food_choices(),
                nutrition_meta=meal_analyzer.nutrition.metadata,
                **_home_defaults(),
            ), 400

        current_user = get_current_user()
        default_conf = current_user.default_conf_threshold if current_user else 0.25
        default_scale = current_user.default_portion_scale if current_user else 1.0
        conf_threshold = _safe_float(request.form.get("conf_threshold", default_conf), default_conf, 0.05, 0.90)
        portion_scale = _safe_float(request.form.get("portion_scale", default_scale), default_scale, 0.5, 2.0)

        meal_type = (request.form.get("meal_type") or _default_meal_type_by_hour()).strip()
        if meal_type not in {"Breakfast", "Lunch", "Snack", "Dinner", "Meal"}:
            meal_type = "Meal"
        generate_gradcam = request.form.get("enable_gradcam") == "1"
        detector_mode = (request.form.get("detector_mode") or "ensemble").strip()
        if detector_mode not in {"ensemble", "two_stage", "yolo81"}:
            detector_mode = "ensemble"

        try:
            analysis, pipeline_result = _save_and_analyze(
                file,
                conf_threshold=conf_threshold,
                portion_scale=portion_scale,
                meal_type=meal_type,
                generate_gradcam=generate_gradcam,
                detector_mode=detector_mode,
            )
            result = _serialize_analysis(analysis, user=current_user, nutrition_service=meal_analyzer.nutrition)
            result["inference_ms"] = pipeline_result["inference_ms"]
            result["models"] = pipeline_result["models"]
            if pipeline_result.get("gradcam_filename"):
                result["gradcam_url"] = url_for("uploaded_file", filename=pipeline_result["gradcam_filename"])

            return render_template(
                "index.html",
                result=result,
                food_choices=get_food_choices(),
                nutrition_meta=meal_analyzer.nutrition.metadata,
                **_home_defaults(),
            )
        except (UnidentifiedImageError, OSError, ValueError):
            return render_template(
                "index.html",
                error="Invalid or corrupted image. Please upload another image.",
                food_choices=get_food_choices(),
                nutrition_meta=meal_analyzer.nutrition.metadata,
                **_home_defaults(),
            ), 400
        except Exception:
            app.logger.exception("Meal analysis failed")
            return render_template(
                "index.html",
                error="Something went wrong while analyzing the image.",
                food_choices=get_food_choices(),
                nutrition_meta=meal_analyzer.nutrition.metadata,
                **_home_defaults(),
            ), 500

    @app.route("/predict/sample/<sample_key>", methods=["POST"])
    def predict_sample(sample_key: str):
        sample = SAMPLE_DEMOS.get(sample_key)
        if not sample:
            abort(404)

        source_path = Path(app.root_path) / "test_images" / sample["filename"]
        if not source_path.is_file():
            flash("Sample image not found on disk.", "danger")
            return redirect(url_for("home"))

        stem = uuid.uuid4().hex
        unique_filename = f"{stem}.jpg"
        annotated_filename = f"{stem}_annotated.jpg"
        gradcam_filename = f"{stem}_gradcam.jpg"
        upload_dir = Path(app.config["UPLOAD_FOLDER"])
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / unique_filename
        dest_path.write_bytes(source_path.read_bytes())

        current_user = get_current_user()
        analysis, pipeline_result = _run_pipeline_on_saved_image(
            image_path=dest_path,
            unique_filename=unique_filename,
            annotated_filename=annotated_filename,
            gradcam_filename=gradcam_filename,
            conf_threshold=current_user.default_conf_threshold if current_user else 0.25,
            portion_scale=current_user.default_portion_scale if current_user else 1.0,
            meal_type=sample["meal_type"],
            generate_gradcam=True,
        )
        result = _serialize_analysis(analysis, user=current_user, nutrition_service=meal_analyzer.nutrition)
        result["inference_ms"] = pipeline_result["inference_ms"]
        result["models"] = pipeline_result["models"]
        if pipeline_result.get("gradcam_filename"):
            result["gradcam_url"] = url_for("uploaded_file", filename=pipeline_result["gradcam_filename"])

        return render_template(
            "index.html",
            result=result,
            food_choices=get_food_choices(),
            nutrition_meta=meal_analyzer.nutrition.metadata,
            **_home_defaults(),
        )

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        if "food_image" not in request.files:
            return jsonify({"error": "Missing 'food_image' file field."}), 400

        file = request.files["food_image"]
        if not file or file.filename == "" or not allowed_file(file.filename):
            return jsonify({"error": "Upload a valid JPG, JPEG, PNG, or WEBP image."}), 400

        conf_threshold = _safe_float(request.form.get("conf_threshold", 0.25), 0.25, 0.05, 0.90)

        meal_type = (request.form.get("meal_type") or _default_meal_type_by_hour()).strip()
        detector_mode = (request.form.get("detector_mode") or "ensemble").strip()

        try:
            analysis, pipeline_result = _save_and_analyze(
                file, conf_threshold, meal_type=meal_type, detector_mode=detector_mode
            )
            payload = _serialize_analysis(analysis, user=get_current_user(), nutrition_service=meal_analyzer.nutrition)
            payload["inference_ms"] = pipeline_result["inference_ms"]
            payload["models"] = pipeline_result["models"]
            payload["nutrition_source"] = pipeline_result["nutrition_source"]
            payload["disclaimer"] = pipeline_result["disclaimer"]
            return jsonify(payload), 200
        except (UnidentifiedImageError, OSError, ValueError):
            return jsonify({"error": "Invalid or corrupted image."}), 400
        except Exception:
            app.logger.exception("API prediction failed")
            return jsonify({"error": "Internal error during meal analysis."}), 500

    @app.route("/meal/<int:meal_id>")
    def view_meal(meal_id: int):
        analysis = db.session.get(FoodAnalysis, meal_id)
        if not analysis:
            abort(404)
        current_user = get_current_user()
        is_owner = not analysis.user_id or (current_user and analysis.user_id == current_user.id)
        is_admin = bool(current_user and current_user.is_admin)
        if not is_owner and not is_admin:
            abort(403)

        result = _serialize_analysis(analysis, user=current_user, nutrition_service=meal_analyzer.nutrition)
        if analysis.image_filename and "." in analysis.image_filename:
            gradcam_name = f"{analysis.image_filename.rsplit('.', 1)[0]}_gradcam.jpg"
            if (Path(app.config["UPLOAD_FOLDER"]) / gradcam_name).is_file():
                result["gradcam_url"] = url_for("uploaded_file", filename=gradcam_name)
        return render_template(
            "index.html",
            result=result,
            food_choices=get_food_choices(),
            nutrition_meta=meal_analyzer.nutrition.metadata,
            viewing_saved=True,
            **_home_defaults(),
        )

    @app.route("/meal/<int:meal_id>/item/<int:item_id>/update", methods=["POST"])
    def update_meal_item(meal_id: int, item_id: int):
        analysis = db.session.get(FoodAnalysis, meal_id)
        if not analysis:
            return jsonify({"error": "Meal not found."}), 404

        current_user = get_current_user()
        is_owner = not analysis.user_id or (current_user and analysis.user_id == current_user.id)
        is_admin = bool(current_user and current_user.is_admin)
        if not is_owner and not is_admin:
            return jsonify({"error": "Unauthorized."}), 403

        item = db.session.get(MealItem, item_id)
        if not item or item.analysis_id != analysis.id:
            return jsonify({"error": "Meal item not found."}), 404

        data = request.get_json(silent=True) or {}
        new_food_key = (data.get("food_key") or item.food_key).strip().lower()
        try:
            new_weight_g = float(data.get("estimated_weight_g", item.estimated_weight_g))
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid portion weight."}), 400

        new_weight_g = max(5.0, min(2000.0, new_weight_g))
        nutr = meal_analyzer.nutrition.calculate_nutrition(new_food_key, new_weight_g)

        item.food_key = nutr["food_key"]
        item.display_name = nutr["display_name"]
        item.category = nutr["category"]
        item.serving_unit = nutr["serving_unit"]
        item.default_serving_g = nutr["default_serving_g"]
        item.estimated_weight_g = nutr["estimated_weight_g"]
        item.calories_per_100g = nutr["calories_per_100g"]
        item.calories_kcal = nutr["calories_kcal"]
        item.protein_g = nutr["protein_g"]
        item.carbs_g = nutr["carbs_g"]
        item.fat_g = nutr["fat_g"]
        item.fiber_g = nutr["fiber_g"]

        db.session.flush()
        analysis.recalculate_totals()
        db.session.commit()

        return jsonify(_serialize_analysis(analysis, user=current_user, nutrition_service=meal_analyzer.nutrition)), 200

    @app.route("/meal/<int:meal_id>/item/add", methods=["POST"])
    def add_meal_item(meal_id: int):
        analysis = db.session.get(FoodAnalysis, meal_id)
        if not analysis:
            abort(404)
        current_user = get_current_user()
        is_owner = not analysis.user_id or (current_user and analysis.user_id == current_user.id)
        is_admin = bool(current_user and current_user.is_admin)
        if not is_owner and not is_admin:
            abort(403)

        food_key = (request.form.get("food_key") or "").strip().lower()
        try:
            weight_g = float(request.form.get("estimated_weight_g") or 0)
        except ValueError:
            weight_g = 0

        info = meal_analyzer.nutrition.get_food_info(food_key)
        if weight_g <= 0:
            weight_g = float(info["serving_g"])
        weight_g = max(5.0, min(2000.0, weight_g))
        nutr = meal_analyzer.nutrition.calculate_nutrition(food_key, weight_g)

        next_index = (max((i.item_index for i in analysis.items), default=0)) + 1
        new_item = MealItem(
            analysis_id=analysis.id,
            item_index=next_index,
            color_hex="#6c757d",
            food_key=nutr["food_key"],
            display_name=nutr["display_name"],
            category=nutr["category"],
            confidence=100.0,
            detection_confidence=None,
            top_predictions_json="[]",
            bbox_json=None,
            serving_unit=nutr["serving_unit"],
            default_serving_g=nutr["default_serving_g"],
            estimated_weight_g=nutr["estimated_weight_g"],
            calories_per_100g=nutr["calories_per_100g"],
            calories_kcal=nutr["calories_kcal"],
            protein_g=nutr["protein_g"],
            carbs_g=nutr["carbs_g"],
            fat_g=nutr["fat_g"],
            fiber_g=nutr["fiber_g"],
        )
        db.session.add(new_item)
        db.session.flush()
        db.session.refresh(analysis)
        analysis.recalculate_totals()
        db.session.commit()
        flash(f"Added {nutr['display_name']} ({nutr['estimated_weight_g']:.0f} g) to meal.", "success")
        return redirect(url_for("view_meal", meal_id=analysis.id))

    @app.route("/meal/<int:meal_id>/delete", methods=["POST"])
    def delete_meal(meal_id: int):
        analysis = db.session.get(FoodAnalysis, meal_id)
        if not analysis:
            abort(404)
        current_user = get_current_user()
        is_owner = not analysis.user_id or (current_user and analysis.user_id == current_user.id)
        is_admin = bool(current_user and current_user.is_admin)
        if not is_owner and not is_admin:
            abort(403)

        _delete_analysis_files(analysis)
        db.session.delete(analysis)
        db.session.commit()
        flash("Meal removed from history.", "success")
        return redirect(url_for("history"))

    @app.route("/history")
    def history():
        current_user = get_current_user()
        meal_type_filter = (request.args.get("meal_type") or "").strip()

        base_query = FoodAnalysis.query
        if current_user:
            base_query = base_query.filter_by(user_id=current_user.id)
            daily_goal = current_user.daily_calorie_goal
            protein_goal = current_user.protein_goal_g
            carbs_goal = current_user.carbs_goal_g
            fat_goal = current_user.fat_goal_g
        else:
            base_query = base_query.filter_by(user_id=None)
            daily_goal, protein_goal, carbs_goal, fat_goal = 2000, 120, 225, 65

        all_recent = base_query.order_by(FoodAnalysis.created_at.desc()).limit(100).all()
        if meal_type_filter in {"Breakfast", "Lunch", "Snack", "Dinner", "Meal"}:
            meals = [m for m in all_recent if m.meal_type == meal_type_filter][:50]
        else:
            meals = all_recent[:50]

        today = datetime.now(timezone.utc).date()
        days = [today - timedelta(days=offset) for offset in range(6, -1, -1)]
        calories_by_day = defaultdict(float)
        logged_dates = set()

        total_protein = total_carbs = total_fat = total_calories = 0.0
        today_calories = today_protein = today_carbs = today_fat = 0.0

        for meal in all_recent:
            cal = float(meal.calories_kcal or 0.0)
            pro = float(meal.protein_g or 0.0)
            carb = float(meal.carbs_g or 0.0)
            fat = float(meal.fat_g or 0.0)
            total_calories += cal
            total_protein += pro
            total_carbs += carb
            total_fat += fat
            if meal.created_at:
                meal_date = meal.created_at.date()
                logged_dates.add(meal_date)
                calories_by_day[meal_date] += cal
                if meal_date == today:
                    today_calories += cal
                    today_protein += pro
                    today_carbs += carb
                    today_fat += fat

        # Compute consecutive logging streak ending today (or yesterday)
        streak_days = 0
        cursor = today if today in logged_dates else today - timedelta(days=1)
        while cursor in logged_dates:
            streak_days += 1
            cursor -= timedelta(days=1)

        chart_data = {
            "labels": [d.strftime("%b %d") for d in days],
            "calories": [round(calories_by_day[d], 1) for d in days],
            "goal": daily_goal,
            "macros": {
                "protein": round(total_protein, 1),
                "carbs": round(total_carbs, 1),
                "fat": round(total_fat, 1),
            },
        }

        goal_pct = min(100, round((today_calories / daily_goal) * 100)) if daily_goal > 0 else 0
        protein_pct = min(100, round((today_protein / protein_goal) * 100)) if protein_goal > 0 else 0
        carbs_pct = min(100, round((today_carbs / carbs_goal) * 100)) if carbs_goal > 0 else 0
        fat_pct = min(100, round((today_fat / fat_goal) * 100)) if fat_goal > 0 else 0

        return render_template(
            "history.html",
            meals=meals,
            meal_type_filter=meal_type_filter,
            daily_goal=daily_goal,
            today_calories=round(today_calories, 1),
            today_protein=round(today_protein, 1),
            today_carbs=round(today_carbs, 1),
            today_fat=round(today_fat, 1),
            protein_goal=protein_goal,
            carbs_goal=carbs_goal,
            fat_goal=fat_goal,
            goal_pct=goal_pct,
            protein_pct=protein_pct,
            carbs_pct=carbs_pct,
            fat_pct=fat_pct,
            streak_days=streak_days,
            total_calories=round(total_calories, 1),
            total_meals=len(meals),
            total_protein=round(total_protein, 1),
            total_carbs=round(total_carbs, 1),
            total_fat=round(total_fat, 1),
            chart_data=chart_data,
        )

    @app.route("/history/export.csv")
    @login_required
    def export_my_history_csv():
        user = get_current_user()
        analyses = FoodAnalysis.query.filter_by(user_id=user.id).order_by(FoodAnalysis.created_at.desc()).all()
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "id", "meal_type", "predicted_food", "estimated_weight_g",
            "calories_kcal", "protein_g", "carbs_g", "fat_g", "fiber_g", "created_at",
        ])
        for a in analyses:
            writer.writerow([
                a.id, _csv_safe(a.meal_type), _csv_safe(a.predicted_food or ""), a.estimated_weight_g or 0,
                a.calories_kcal or 0, a.protein_g or 0, a.carbs_g or 0, a.fat_g or 0,
                a.fiber_g or 0, a.created_at.strftime("%Y-%m-%d %H:%M:%S") if a.created_at else "",
            ])
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename=nutrivision_{user.username}_history.csv"},
        )

    @app.route("/settings", methods=["GET", "POST"])
    @login_required
    def settings():
        user = get_current_user()
        if request.method == "POST":
            action = request.form.get("action") or "save_preferences"

            if action == "save_preferences":
                try:
                    user.age = int(request.form["age"]) if request.form.get("age") else None
                except ValueError:
                    user.age = None
                user.gender = request.form.get("gender") or None
                try:
                    user.height_cm = float(request.form["height_cm"]) if request.form.get("height_cm") else None
                except ValueError:
                    user.height_cm = None
                try:
                    user.weight_kg = float(request.form["weight_kg"]) if request.form.get("weight_kg") else None
                except ValueError:
                    user.weight_kg = None

                user.activity_level = request.form.get("activity_level") or "moderate"
                user.fitness_goal = request.form.get("fitness_goal") or "maintain"
                user.macro_preset = request.form.get("macro_preset") or "balanced"
                user.diet_preference = request.form.get("diet_preference") or "anything"
                user.allergens = request.form.getlist("allergens")

                try:
                    user.daily_calorie_goal = max(1000, min(6000, int(request.form.get("daily_calorie_goal", 2000))))
                    user.protein_goal_g = max(20, min(400, int(request.form.get("protein_goal_g", 120))))
                    user.carbs_goal_g = max(20, min(700, int(request.form.get("carbs_goal_g", 225))))
                    user.fat_goal_g = max(15, min(250, int(request.form.get("fat_goal_g", 65))))
                    user.default_conf_threshold = float(request.form.get("default_conf_threshold", 0.25))
                    user.default_portion_scale = float(request.form.get("default_portion_scale", 1.0))
                except ValueError:
                    flash("Invalid numeric preference values.", "danger")
                    return redirect(url_for("settings"))

                unit_mode = request.form.get("preferred_unit_mode") or "grams"
                user.preferred_unit_mode = unit_mode if unit_mode in {"grams", "household"} else "grams"
                db.session.commit()
                flash("Your nutrition & analyzer preferences have been saved.", "success")

            elif action == "update_account":
                new_username = (request.form.get("username") or "").strip()
                new_email = (request.form.get("email") or "").strip().lower()
                if not new_username or not new_email:
                    flash("Username and email are required.", "danger")
                    return redirect(url_for("settings"))
                conflict = User.query.filter(
                    ((User.username == new_username) | (User.email == new_email)) & (User.id != user.id)
                ).first()
                if conflict:
                    flash("Another account already uses that username or email.", "danger")
                    return redirect(url_for("settings"))
                user.username = new_username
                user.email = new_email
                db.session.commit()
                flash("Account details updated.", "success")

            elif action == "change_password":
                current_pw = request.form.get("current_password") or ""
                new_pw = request.form.get("new_password") or ""
                if not user.check_password(current_pw):
                    flash("Current password is incorrect.", "danger")
                    return redirect(url_for("settings"))
                if len(new_pw) < 6:
                    flash("New password must be at least 6 characters.", "danger")
                    return redirect(url_for("settings"))
                user.set_password(new_pw)
                db.session.commit()
                flash("Password changed successfully.", "success")

            elif action == "clear_history":
                user_meals = FoodAnalysis.query.filter_by(user_id=user.id).all()
                for m in user_meals:
                    _delete_analysis_files(m)
                    db.session.delete(m)
                db.session.commit()
                flash("Cleared all saved meals from your history.", "info")

            return redirect(url_for("settings"))

        return render_template("settings.html")

    @app.route("/settings/goal", methods=["POST"])
    def update_goal():
        current_user = get_current_user()
        if not current_user:
            flash("Sign in to save a personal daily calorie goal.", "warning")
            return redirect(url_for("login"))

        try:
            goal = max(1000, min(6000, int(request.form.get("daily_calorie_goal", 2000))))
            current_user.daily_calorie_goal = goal
            db.session.commit()
            flash(f"Daily calorie goal updated to {goal} kcal.", "success")
        except ValueError:
            flash("Please enter a valid number.", "danger")
        return redirect(url_for("history"))

    # ==========================================
    # AI NUTRITION ASSISTANT (GOOGLE AI STUDIO)
    # ==========================================

    @app.route("/assistant")
    def assistant_page():
        return render_template("assistant.html")

    ai_rate_buckets = defaultdict(deque)
    AI_RATE_LIMIT = 20
    AI_RATE_WINDOW_SEC = 60

    @app.route("/api/assistant/ask", methods=["POST"])
    def api_assistant_ask():
        client_ip = (request.headers.get("X-Forwarded-For", "").split(",")[0].strip() or request.remote_addr or "unknown")
        now_ts = time.monotonic()
        bucket = ai_rate_buckets[client_ip]
        while bucket and now_ts - bucket[0] > AI_RATE_WINDOW_SEC:
            bucket.popleft()
        if len(bucket) >= AI_RATE_LIMIT:
            return jsonify({"ok": False, "error": "Too many AI requests. Please wait a minute and try again."}), 429
        bucket.append(now_ts)

        data = request.get_json(silent=True) or {}
        question = data.get("question") or ""
        raw_meal_id = data.get("meal_id")

        current_user = get_current_user()
        meal_data = None
        if raw_meal_id not in (None, ""):
            try:
                meal_id = int(raw_meal_id)
            except (TypeError, ValueError):
                return jsonify({"ok": False, "error": "Invalid meal_id."}), 400
            analysis = db.session.get(FoodAnalysis, meal_id)
            if analysis:
                is_owner = not analysis.user_id or (current_user and analysis.user_id == current_user.id)
                is_admin = bool(current_user and current_user.is_admin)
                if is_owner or is_admin:
                    meal_data = _serialize_analysis(
                        analysis,
                        user=current_user,
                        nutrition_service=meal_analyzer.nutrition,
                    )

        today_summary = _get_today_summary(current_user)
        reply = ai_assistant.ask(
            question=question,
            user=current_user,
            meal_data=meal_data,
            today_summary=today_summary,
        )
        status_code = 200 if reply.get("ok") else (503 if reply.get("not_configured") else 400)
        return jsonify(reply), status_code

    # ==========================================
    # ADMIN DASHBOARD ROUTES
    # ==========================================

    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        total_users = User.query.count()
        active_users = User.query.filter_by(is_active=True).count()
        total_analyses = FoodAnalysis.query.count()
        total_items = MealItem.query.count()
        total_nutrition = NutritionItem.query.count()

        two_stage_count = FoodAnalysis.query.filter(
            FoodAnalysis.detection_mode.in_(["two_stage", "ensemble", "yolo81"])
        ).count()
        fallback_count = total_analyses - two_stage_count

        avg_calories = db.session.query(func.avg(FoodAnalysis.calories_kcal)).filter(
            FoodAnalysis.calories_kcal > 0
        ).scalar() or 0.0
        avg_confidence = db.session.query(func.avg(MealItem.confidence)).scalar() or 0.0

        today = datetime.now(timezone.utc).date()
        days = [today - timedelta(days=offset) for offset in range(13, -1, -1)]
        analyses_by_day = defaultdict(int)
        for row in FoodAnalysis.query.with_entities(FoodAnalysis.created_at).all():
            if row.created_at:
                analyses_by_day[row.created_at.date()] += 1

        dish_counter = Counter()
        for row in MealItem.query.with_entities(MealItem.display_name).all():
            dish_counter[row.display_name] += 1
        if not dish_counter:
            for row in FoodAnalysis.query.with_entities(FoodAnalysis.predicted_food).all():
                if row.predicted_food:
                    dish_counter[row.predicted_food] += 1
        top_dishes = dish_counter.most_common(10)

        recent_analyses = FoodAnalysis.query.order_by(FoodAnalysis.created_at.desc()).limit(8).all()

        model_registry = [
            {
                "name": "EfficientNet-B0 Classifier",
                "file": "nutrivision_efficientnet_b0.pth",
                "status": "Active",
                "classes": "104 Indian food classes",
                "metrics": "Test Acc 90.15% · Macro P 84.64% · Macro R 87.28% · Macro F1 85.59% · Weighted F1 90.28%",
            },
            {
                "name": "YOLOv8n Food Detector (1-class)",
                "file": "best.pt",
                "status": "Active" if meal_analyzer.detector.model_path.name == "best.pt" else "Standby",
                "classes": "1 class ('food')",
                "metrics": "Val P 83.21% · R 78.43% · mAP@50 85.73% · mAP@50–95 64.55%",
            },
            {
                "name": "YOLOv8n Indian Food Detector (81-class)",
                "file": "nutrivision_yolov8n_best.pt",
                "status": "Active" if meal_analyzer.specialist_detector else "Missing",
                "classes": "81 Indian food classes (separate vocabulary)",
                "metrics": "Checkpoint Val mAP@50 56.07% (mAP@50–95 44.92%) · Reported Test mAP@50 62.89% (51.47%)",
            },
        ]

        admin_chart_data = {
            "trend_labels": [d.strftime("%b %d") for d in days],
            "trend_counts": [analyses_by_day[d] for d in days],
            "top_food_labels": [name for name, _ in top_dishes],
            "top_food_counts": [count for _, count in top_dishes],
            "modes": {"two_stage": two_stage_count, "fallback": fallback_count},
        }

        return render_template(
            "admin/dashboard.html",
            active_tab="overview",
            total_users=total_users,
            active_users=active_users,
            total_analyses=total_analyses,
            total_items=total_items,
            total_nutrition=total_nutrition,
            two_stage_count=two_stage_count,
            fallback_count=fallback_count,
            avg_calories=round(float(avg_calories), 1),
            avg_confidence=round(float(avg_confidence), 1),
            recent_analyses=recent_analyses,
            model_registry=model_registry,
            admin_chart_data=admin_chart_data,
        )

    @app.route("/admin/analyses")
    @admin_required
    def admin_analyses():
        q = (request.args.get("q") or "").strip().lower()
        mode_filter = (request.args.get("mode") or "").strip()

        query = FoodAnalysis.query
        if mode_filter in {"two_stage", "ensemble", "yolo81", "whole_image"}:
            query = query.filter_by(detection_mode=mode_filter)
        if q:
            query = query.filter(FoodAnalysis.predicted_food.ilike(f"%{q}%"))

        analyses = query.order_by(FoodAnalysis.created_at.desc()).limit(200).all()
        return render_template(
            "admin/analyses.html",
            active_tab="analyses",
            analyses=analyses,
            q=q,
            mode_filter=mode_filter,
        )

    @app.route("/admin/analyses/<int:meal_id>/delete", methods=["POST"])
    @admin_required
    def admin_delete_analysis(meal_id: int):
        analysis = db.session.get(FoodAnalysis, meal_id)
        if not analysis:
            abort(404)
        _delete_analysis_files(analysis)
        db.session.delete(analysis)
        db.session.commit()
        flash(f"Deleted analysis #{meal_id}.", "success")
        return redirect(url_for("admin_analyses"))

    @app.route("/admin/export/analyses.csv")
    @admin_required
    def admin_export_analyses_csv():
        analyses = FoodAnalysis.query.order_by(FoodAnalysis.created_at.desc()).all()
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "id", "user", "meal_type", "detection_mode", "predicted_food", "confidence_pct",
            "estimated_weight_g", "calories_kcal", "protein_g", "carbs_g", "fat_g",
            "fiber_g", "num_items", "created_at",
        ])
        for a in analyses:
            writer.writerow([
                a.id,
                _csv_safe(a.user.username if a.user else "Guest"),
                _csv_safe(a.meal_type),
                _csv_safe(a.detection_mode),
                _csv_safe(a.predicted_food or ""),
                a.confidence or "",
                a.estimated_weight_g or 0,
                a.calories_kcal or 0,
                a.protein_g or 0,
                a.carbs_g or 0,
                a.fat_g or 0,
                a.fiber_g or 0,
                len(a.items),
                a.created_at.strftime("%Y-%m-%d %H:%M:%S") if a.created_at else "",
            ])
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=nutrivision_analyses.csv"},
        )

    @app.route("/admin/users")
    @admin_required
    def admin_users():
        users = User.query.order_by(User.created_at.desc()).all()
        analysis_counts = dict(
            db.session.query(FoodAnalysis.user_id, func.count(FoodAnalysis.id))
            .filter(FoodAnalysis.user_id.isnot(None))
            .group_by(FoodAnalysis.user_id)
            .all()
        )
        guest_count = FoodAnalysis.query.filter(FoodAnalysis.user_id.is_(None)).count()
        return render_template(
            "admin/users.html",
            active_tab="users",
            users=users,
            analysis_counts=analysis_counts,
            guest_count=guest_count,
        )

    @app.route("/admin/users/<int:user_id>/toggle-admin", methods=["POST"])
    @admin_required
    def admin_toggle_user_admin(user_id: int):
        current = get_current_user()
        user = db.session.get(User, user_id)
        if not user:
            abort(404)
        if current and user.id == current.id:
            flash("You cannot remove your own admin role.", "warning")
            return redirect(url_for("admin_users"))
        user.is_admin = not user.is_admin
        db.session.commit()
        flash(f"Updated role for {user.username} -> {'Admin' if user.is_admin else 'User'}.", "success")
        return redirect(url_for("admin_users"))

    @app.route("/admin/users/<int:user_id>/toggle-active", methods=["POST"])
    @admin_required
    def admin_toggle_user_active(user_id: int):
        current = get_current_user()
        user = db.session.get(User, user_id)
        if not user:
            abort(404)
        if current and user.id == current.id:
            flash("You cannot deactivate your own account.", "warning")
            return redirect(url_for("admin_users"))
        user.is_active = not user.is_active
        db.session.commit()
        flash(f"{'Enabled' if user.is_active else 'Disabled'} account {user.username}.", "success")
        return redirect(url_for("admin_users"))

    @app.route("/admin/nutrition")
    @admin_required
    def admin_nutrition():
        q = (request.args.get("q") or "").strip()
        query = NutritionItem.query
        if q:
            like = f"%{q}%"
            query = query.filter(
                (NutritionItem.display_name.ilike(like))
                | (NutritionItem.food_key.ilike(like))
                | (NutritionItem.category.ilike(like))
            )
        foods = query.order_by(NutritionItem.display_name.asc()).all()
        return render_template(
            "admin/nutrition.html",
            active_tab="nutrition",
            foods=foods,
            q=q,
        )

    @app.route("/admin/nutrition/save", methods=["POST"])
    @admin_required
    def admin_save_nutrition():
        raw_key = (request.form.get("food_key") or "").strip().lower().replace(" ", "_")
        display_name = (request.form.get("display_name") or "").strip()
        category = (request.form.get("category") or "Other").strip()
        serving_unit = (request.form.get("serving_unit") or "1 serving").strip()

        if not raw_key or not display_name:
            flash("Food key and display name are required.", "danger")
            return redirect(url_for("admin_nutrition"))

        try:
            calories_per_100g = _safe_float(request.form.get("calories_per_100g", 0), -1.0, 0.0, 2000.0)
            protein_g = _safe_float(request.form.get("protein_g", 0), -1.0, 0.0, 200.0)
            carbs_g = _safe_float(request.form.get("carbs_g", 0), -1.0, 0.0, 200.0)
            fat_g = _safe_float(request.form.get("fat_g", 0), -1.0, 0.0, 200.0)
            fiber_g = _safe_float(request.form.get("fiber_g", 0), -1.0, 0.0, 200.0)
            serving_g = _safe_float(request.form.get("serving_g", 150), -1.0, 5.0, 2000.0)
            if min(calories_per_100g, protein_g, carbs_g, fat_g, fiber_g, serving_g) < 0:
                raise ValueError("Invalid nutrition values")
        except ValueError:
            flash("Please provide valid numeric nutrition values.", "danger")
            return redirect(url_for("admin_nutrition"))

        item = NutritionItem.query.filter_by(food_key=raw_key).first()
        if item:
            item.display_name = display_name
            item.category = category
            item.calories_per_100g = calories_per_100g
            item.protein_g = protein_g
            item.carbs_g = carbs_g
            item.fat_g = fat_g
            item.fiber_g = fiber_g
            item.serving_g = serving_g
            item.serving_unit = serving_unit
            msg = f"Updated nutrition entry for {display_name}."
        else:
            item = NutritionItem(
                food_key=raw_key,
                display_name=display_name,
                category=category,
                calories_per_100g=calories_per_100g,
                protein_g=protein_g,
                carbs_g=carbs_g,
                fat_g=fat_g,
                fiber_g=fiber_g,
                serving_g=serving_g,
                serving_unit=serving_unit,
            )
            db.session.add(item)
            msg = f"Added new nutrition entry: {display_name}."

        db.session.commit()
        meal_analyzer.nutrition.refresh_from_database(NutritionItem)
        flash(msg, "success")
        return redirect(url_for("admin_nutrition"))

    # ==========================================
    # AUTH ROUTES
    # ==========================================

    @app.route("/auth/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            email = (request.form.get("email") or "").strip().lower()
            password = request.form.get("password") or ""
            goal_raw = request.form.get("daily_calorie_goal") or "2000"

            if not username or not email or len(password) < 6:
                flash("Username, valid email, and password (6+ chars) are required.", "danger")
                return render_template("register.html")

            if User.query.filter((User.username == username) | (User.email == email)).first():
                flash("Username or email already exists.", "danger")
                return render_template("register.html")

            try:
                goal = max(1000, min(6000, int(goal_raw)))
            except ValueError:
                goal = 2000

            user = User(username=username, email=email, daily_calorie_goal=goal)
            user.set_password(password)
            db.session.add(user)
            db.session.commit()

            session.permanent = bool(request.form.get("remember"))
            session["user_id"] = user.id
            flash(f"Welcome to NutriVision, {user.username}!", "success")
            return redirect(url_for("home"))

        return render_template("register.html")

    @app.route("/auth/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            identifier = (request.form.get("email") or "").strip().lower()
            password = request.form.get("password") or ""
            next_url = request.args.get("next") or request.form.get("next") or ""

            user = User.query.filter(
                (func.lower(User.email) == identifier) | (func.lower(User.username) == identifier)
            ).first()
            if not user or not user.check_password(password):
                flash("Invalid credentials. Please try again.", "danger")
                return render_template("login.html", next_url=next_url)
            if not user.is_active:
                flash("This account has been deactivated by an administrator.", "danger")
                return render_template("login.html", next_url=next_url)

            session.permanent = bool(request.form.get("remember"))
            session["user_id"] = user.id
            flash(f"Signed in as {user.username}.", "success")
            if _is_safe_next_url(next_url):
                return redirect(next_url)
            return redirect(url_for("admin_dashboard" if user.is_admin else "history"))

        return render_template("login.html", next_url=request.args.get("next") or "")

    @app.route("/auth/logout")
    def logout():
        session.pop("user_id", None)
        flash("You have been signed out.", "info")
        return redirect(url_for("home"))

    @app.route("/uploads/<filename>")
    def uploaded_file(filename: str):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

    @app.errorhandler(403)
    def forbidden(_err):
        return render_template("error.html", code=403, message="Admin access is required to view this page."), 403

    @app.errorhandler(404)
    def not_found(_err):
        return render_template("error.html", code=404, message="The requested page or meal was not found."), 404

    return app


if __name__ == "__main__":
    app = create_app()
    debug_flag = os.environ.get("FLASK_DEBUG", "1") == "1"
    if not debug_flag and app.config["SECRET_KEY"].startswith("dev-only"):
        app.logger.warning("SECRET_KEY is using the development fallback. Set SECRET_KEY in .env for production.")
    app.run(debug=debug_flag, use_reloader=False)
