import json
from pathlib import Path

from services.dietary_service import get_food_tags
from services.portion_estimator import PortionEstimator


BASE_DIR = Path(__file__).resolve().parent.parent
NUTRITION_PATH = BASE_DIR / "datasets" / "nutrition" / "indian_food_nutrition.json"


DEFAULT_NUTRITION = {
    "display_name": "Unknown Food",
    "category": "Other",
    "calories_per_100g": 175,
    "protein_g": 5.0,
    "carbs_g": 22.0,
    "fat_g": 7.0,
    "fiber_g": 2.0,
    "serving_g": 150,
    "serving_unit": "1 serving",
}

FOOD_ALIASES = {
    "paani_puri": "pani_puri",
    "aloo matar": "aloo_mutter",
    "aloo_matar": "aloo_mutter",
    "gajar halwa": "gajar_ka_halwa",
    "gajar_halwa": "gajar_ka_halwa",
    "gujia": "gujhia",
    "navrattan korma": "navratan_korma",
    "navrattan_korma": "navratan_korma",
    "paneer butter masala": "paneer_masala",
    "paneer_butter_masala": "paneer_masala",
    "appe": "paniyaram",
    "naan": "butter_naan",
    "daal": "dal_makhani",
}


class NutritionService:
    """Provides reference nutrition facts backed by SQLite (seeded from JSON)."""

    def __init__(self, data_path=None, portion_estimator=None):
        self.data_path = Path(data_path) if data_path else NUTRITION_PATH
        if not self.data_path.exists():
            raise FileNotFoundError(f"Nutrition database not found: {self.data_path}")

        with open(self.data_path, "r", encoding="utf-8") as file:
            payload = json.load(file)

        self.metadata = payload.get("metadata", {})
        self.foods = payload.get("foods", {})
        self.portion_estimator = portion_estimator or PortionEstimator()

    def seed_database(self, db_session, nutrition_model):
        """Seed missing nutrition entries from JSON and backfill dietary/allergen tags."""
        existing_rows = {row.food_key: row for row in nutrition_model.query.all()}
        changed = False
        for key, info in self.foods.items():
            diet_type, allergens = get_food_tags(key)
            if key in existing_rows:
                row = existing_rows[key]
                if row.diet_type == "veg" and diet_type != "veg":
                    row.diet_type = diet_type
                    changed = True
                if row.allergens_json in (None, "", "[]") and allergens:
                    row.allergens_json = json.dumps(allergens)
                    changed = True
                continue

            db_session.add(nutrition_model(
                food_key=key,
                display_name=info["display_name"],
                category=info["category"],
                calories_per_100g=float(info["calories_per_100g"]),
                protein_g=float(info["protein_g"]),
                carbs_g=float(info["carbs_g"]),
                fat_g=float(info["fat_g"]),
                fiber_g=float(info.get("fiber_g", 0.0)),
                serving_g=float(info["serving_g"]),
                serving_unit=info["serving_unit"],
                diet_type=diet_type,
                allergens_json=json.dumps(allergens),
            ))
            changed = True
        if changed:
            db_session.commit()
        self.refresh_from_database(nutrition_model)
        return changed

    def refresh_from_database(self, nutrition_model):
        """Reload the in-memory lookup cache from live SQLite NutritionItem rows."""
        rows = nutrition_model.query.all()
        if rows:
            self.foods = {row.food_key: row.to_dict() for row in rows}

    @property
    def num_foods(self) -> int:
        return len(self.foods)

    def canonical_key(self, food_key: str) -> str:
        key = (food_key or "").strip().lower().replace("-", " ")
        if key in FOOD_ALIASES:
            return FOOD_ALIASES[key]
        underscored = "_".join(key.split())
        return FOOD_ALIASES.get(underscored, underscored)

    def get_food_info(self, food_key: str) -> dict:
        key = self.canonical_key(food_key)
        if key in self.foods:
            return self.foods[key]
        fallback = DEFAULT_NUTRITION.copy()
        fallback["display_name"] = key.replace("_", " ").title() or "Unknown Food"
        return fallback

    def list_food_choices(self) -> list:
        """Return sorted choices for manual correction dropdowns."""
        seen = set()
        unique_choices = []
        for key, info in sorted(self.foods.items(), key=lambda kv: kv[1]["display_name"]):
            if key in FOOD_ALIASES or info["display_name"] in seen:
                continue
            seen.add(info["display_name"])
            unique_choices.append({
                "key": key,
                "display_name": info["display_name"],
                "category": info["category"],
                "serving_g": info["serving_g"],
                "serving_unit": info["serving_unit"],
            })
        return unique_choices

    def estimate_portion_weight(
        self,
        food_key: str,
        box_area_ratio: float | None = None,
        mode: str = "detected",
    ) -> float:
        info = self.get_food_info(food_key)
        result = self.portion_estimator.estimate(
            default_serving_g=float(info["serving_g"]),
            box_area_ratio=box_area_ratio,
            mode=mode,
        )
        return result["estimated_weight_g"]

    def calculate_nutrition(self, food_key: str, weight_g: float) -> dict:
        """Scale per-100g nutrition metrics to the requested gram weight."""
        canon_key = self.canonical_key(food_key)
        info = self.get_food_info(canon_key)
        safe_weight = max(1.0, float(weight_g))
        factor = safe_weight / 100.0
        inferred_diet, inferred_allergens = get_food_tags(canon_key)

        return {
            "food_key": canon_key,
            "display_name": info["display_name"],
            "category": info["category"],
            "serving_unit": info["serving_unit"],
            "default_serving_g": float(info["serving_g"]),
            "estimated_weight_g": round(safe_weight, 1),
            "calories_per_100g": float(info["calories_per_100g"]),
            "calories_kcal": round(info["calories_per_100g"] * factor, 1),
            "protein_g": round(info["protein_g"] * factor, 1),
            "carbs_g": round(info["carbs_g"] * factor, 1),
            "fat_g": round(info["fat_g"] * factor, 1),
            "fiber_g": round(info["fiber_g"] * factor, 1),
            "diet_type": info.get("diet_type", inferred_diet),
            "allergens": info.get("allergens", inferred_allergens),
        }

    @staticmethod
    def aggregate_totals(items: list) -> dict:
        return {
            "total_calories_kcal": round(sum(float(i.get("calories_kcal", 0)) for i in items), 1),
            "total_weight_g": round(sum(float(i.get("estimated_weight_g", 0)) for i in items), 1),
            "total_protein_g": round(sum(float(i.get("protein_g", 0)) for i in items), 1),
            "total_carbs_g": round(sum(float(i.get("carbs_g", 0)) for i in items), 1),
            "total_fat_g": round(sum(float(i.get("fat_g", 0)) for i in items), 1),
            "total_fiber_g": round(sum(float(i.get("fiber_g", 0)) for i in items), 1),
        }
