import json
from datetime import datetime, timezone

from werkzeug.security import check_password_hash, generate_password_hash

from extensions import db


def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    daily_calorie_goal = db.Column(db.Integer, default=2000, nullable=False)

    # Body & fitness profile (optional, for BMR/TDEE calculator)
    age = db.Column(db.Integer, nullable=True)
    gender = db.Column(db.String(16), nullable=True)
    height_cm = db.Column(db.Float, nullable=True)
    weight_kg = db.Column(db.Float, nullable=True)
    activity_level = db.Column(db.String(24), default="moderate", nullable=False)
    fitness_goal = db.Column(db.String(24), default="maintain", nullable=False)

    # Macro targets
    macro_preset = db.Column(db.String(24), default="balanced", nullable=False)
    protein_goal_g = db.Column(db.Integer, default=120, nullable=False)
    carbs_goal_g = db.Column(db.Integer, default=225, nullable=False)
    fat_goal_g = db.Column(db.Integer, default=65, nullable=False)

    # Dietary & allergen preferences
    diet_preference = db.Column(db.String(24), default="anything", nullable=False)
    allergens_json = db.Column(db.Text, default="[]", nullable=False)

    # Default analysis & UI preferences
    default_conf_threshold = db.Column(db.Float, default=0.25, nullable=False)
    default_portion_scale = db.Column(db.Float, default=1.0, nullable=False)
    preferred_unit_mode = db.Column(db.String(16), default="grams", nullable=False)

    is_admin = db.Column(db.Boolean, default=False, nullable=False)
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=utc_now, nullable=False)

    analyses = db.relationship("FoodAnalysis", backref="user", lazy=True)

    def set_password(self, raw_password: str):
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    @property
    def allergens(self) -> list[str]:
        try:
            data = json.loads(self.allergens_json or "[]")
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    @allergens.setter
    def allergens(self, values: list[str]):
        cleaned = sorted({str(v).strip().lower() for v in (values or []) if str(v).strip()})
        self.allergens_json = json.dumps(cleaned)


class NutritionItem(db.Model):
    """Editable reference nutrition table seeded from indian_food_nutrition.json."""

    id = db.Column(db.Integer, primary_key=True)
    food_key = db.Column(db.String(120), unique=True, nullable=False, index=True)
    display_name = db.Column(db.String(120), nullable=False)
    category = db.Column(db.String(80), default="Other", nullable=False)
    calories_per_100g = db.Column(db.Float, nullable=False)
    protein_g = db.Column(db.Float, nullable=False)
    carbs_g = db.Column(db.Float, nullable=False)
    fat_g = db.Column(db.Float, nullable=False)
    fiber_g = db.Column(db.Float, default=0.0, nullable=False)
    serving_g = db.Column(db.Float, default=150.0, nullable=False)
    serving_unit = db.Column(db.String(80), default="1 serving", nullable=False)
    diet_type = db.Column(db.String(16), default="veg", nullable=False)
    allergens_json = db.Column(db.Text, default="[]", nullable=False)
    updated_at = db.Column(db.DateTime, default=utc_now, onupdate=utc_now, nullable=False)

    @property
    def allergens(self) -> list[str]:
        try:
            data = json.loads(self.allergens_json or "[]")
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    def to_dict(self) -> dict:
        return {
            "display_name": self.display_name,
            "category": self.category,
            "calories_per_100g": self.calories_per_100g,
            "protein_g": self.protein_g,
            "carbs_g": self.carbs_g,
            "fat_g": self.fat_g,
            "fiber_g": self.fiber_g,
            "serving_g": self.serving_g,
            "serving_unit": self.serving_unit,
            "diet_type": self.diet_type,
            "allergens": self.allergens,
        }


class FoodAnalysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=True)
    image_filename = db.Column(db.String(255), nullable=False)
    annotated_filename = db.Column(db.String(255), nullable=True)
    detection_mode = db.Column(db.String(32), default="two_stage", nullable=False)
    meal_type = db.Column(db.String(24), default="Meal", nullable=False)
    predicted_food = db.Column(db.String(120))
    confidence = db.Column(db.Float, nullable=True)
    estimated_weight_g = db.Column(db.Float, default=0.0)
    calories_kcal = db.Column(db.Float, default=0.0)
    protein_g = db.Column(db.Float, default=0.0)
    carbs_g = db.Column(db.Float, default=0.0)
    fat_g = db.Column(db.Float, default=0.0)
    fiber_g = db.Column(db.Float, default=0.0)
    created_at = db.Column(db.DateTime, default=utc_now, nullable=False)

    items = db.relationship(
        "MealItem",
        backref="analysis",
        lazy=True,
        cascade="all, delete-orphan",
        order_by="MealItem.item_index",
    )

    def recalculate_totals(self):
        self.estimated_weight_g = round(sum(i.estimated_weight_g or 0.0 for i in self.items), 1)
        self.calories_kcal = round(sum(i.calories_kcal or 0.0 for i in self.items), 1)
        self.protein_g = round(sum(i.protein_g or 0.0 for i in self.items), 1)
        self.carbs_g = round(sum(i.carbs_g or 0.0 for i in self.items), 1)
        self.fat_g = round(sum(i.fat_g or 0.0 for i in self.items), 1)
        self.fiber_g = round(sum(i.fiber_g or 0.0 for i in self.items), 1)
        if self.items:
            if len(self.items) == 1:
                self.predicted_food = self.items[0].display_name
            else:
                self.predicted_food = f"{self.items[0].display_name} + {len(self.items) - 1} more"
            self.confidence = self.items[0].confidence


class MealItem(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey("food_analysis.id"), nullable=False)
    item_index = db.Column(db.Integer, default=1, nullable=False)
    color_hex = db.Column(db.String(16), default="#168a5c", nullable=False)
    food_key = db.Column(db.String(120), nullable=False)
    display_name = db.Column(db.String(120), nullable=False)
    category = db.Column(db.String(80), default="Other", nullable=False)
    confidence = db.Column(db.Float, default=0.0, nullable=False)
    detection_confidence = db.Column(db.Float, nullable=True)
    top_predictions_json = db.Column(db.Text, nullable=True)
    bbox_json = db.Column(db.Text, nullable=True)
    serving_unit = db.Column(db.String(80), default="1 serving", nullable=False)
    default_serving_g = db.Column(db.Float, default=150.0, nullable=False)
    estimated_weight_g = db.Column(db.Float, default=150.0, nullable=False)
    calories_per_100g = db.Column(db.Float, default=0.0, nullable=False)
    calories_kcal = db.Column(db.Float, default=0.0, nullable=False)
    protein_g = db.Column(db.Float, default=0.0, nullable=False)
    carbs_g = db.Column(db.Float, default=0.0, nullable=False)
    fat_g = db.Column(db.Float, default=0.0, nullable=False)
    fiber_g = db.Column(db.Float, default=0.0, nullable=False)
