"""Dietary classification & allergen conflict detection for NutriVision's 104 Indian foods."""

NON_VEG_KEYS = {
    "biryani", "chicken_curry", "chicken_pizza", "chicken_wings",
    "fish_curry", "kebab", "mutton_curry", "pepperoni_pizza", "seekh_kebab",
}

EGG_KEYS = {"anda_curry"}

DAIRY_KEYS = {
    "butter_naan", "chaas", "chai", "chicken_pizza", "dal_makhani",
    "falooda", "gajar_ka_halwa", "garlic_bread", "garlic_naan", "ghevar",
    "grilled_sandwich", "gujhia", "gulab_jamun", "kadai_paneer", "kheer",
    "kulfi", "lassi", "margherita_pizza", "moong_dal_halwa", "mysore_pak",
    "navratan_korma", "palak_paneer", "paneer_masala", "paneer_pizza",
    "pepperoni_pizza", "phirni", "pizza", "ras_malai", "rasgulla",
    "shahi_paneer", "kalakand",
}

NUT_KEYS = {
    "besan_laddu", "boondi_laddu", "chikki", "gajar_ka_halwa",
    "kaju_katli", "kheer", "kulfi", "moong_dal_halwa", "navratan_korma",
    "phirni", "shahi_paneer",
}

GLUTEN_KEYS = {
    "aloo_paratha", "amritsari_kulcha", "balushahi", "bhatura", "burger",
    "butter_naan", "chapati", "chicken_pizza", "chole_bhature", "dabeli",
    "garlic_bread", "garlic_naan", "ghevar", "grilled_sandwich", "gujhia",
    "gulab_jamun", "jalebi", "kaathi_rolls", "margherita_pizza", "momos",
    "paneer_pizza", "paani_puri", "pani_puri", "papdi_chaat",
    "pepperoni_pizza", "pizza", "puri_bhaji", "samosa", "sev_puri",
    "steamed_momo", "thukpa", "vada_pav",
}


def get_food_tags(food_key: str) -> tuple[str, list[str]]:
    key = (food_key or "").strip().lower()
    if key in NON_VEG_KEYS:
        diet_type = "non_veg"
    elif key in EGG_KEYS:
        diet_type = "egg"
    else:
        diet_type = "veg"

    allergens = []
    if key in DAIRY_KEYS:
        allergens.append("dairy")
    if key in NUT_KEYS:
        allergens.append("nuts")
    if key in GLUTEN_KEYS:
        allergens.append("gluten")
    if key in EGG_KEYS:
        allergens.append("egg")
    return diet_type, allergens


def check_item_warnings(
    food_key: str,
    diet_preference: str = "anything",
    user_allergens: list[str] | None = None,
    item_diet_type: str | None = None,
    item_allergens: list[str] | None = None,
) -> list[str]:
    """Return human-readable conflict warnings for a detected food item."""
    inferred_diet, inferred_allergens = get_food_tags(food_key)
    diet_type = item_diet_type or inferred_diet
    food_allergens = set(item_allergens if item_allergens is not None else inferred_allergens)
    warnings = []

    pref = (diet_preference or "anything").lower()
    if pref == "vegetarian" and diet_type in {"non_veg", "egg"}:
        warnings.append(f"Contains {'egg' if diet_type == 'egg' else 'meat/fish'} (Vegetarian profile)")
    elif pref == "eggetarian" and diet_type == "non_veg":
        warnings.append("Contains meat/fish (Eggetarian profile)")
    elif pref == "vegan" and (diet_type in {"non_veg", "egg"} or "dairy" in food_allergens):
        warnings.append("Not vegan (contains animal/dairy ingredients)")

    for allergen in (user_allergens or []):
        if allergen.lower() in food_allergens:
            warnings.append(f"Allergen alert: {allergen.title()}")

    return warnings
