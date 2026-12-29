"""Honest, modular portion-size estimation helpers for NutriVision.

A single 2D RGB image lacks absolute scale and depth, so bounding-box area
cannot be treated as actual food weight. This module combines a food-specific
reference serving weight with optional bounding-box area cues (strictly bounded)
and clearly labels every result as an estimate that users can adjust live.
"""


class PortionEstimator:
    """Estimates approximate serving weight in grams with explicit method metadata."""

    DEFAULT_WEIGHT_G = 150.0
    MIN_SCALE = 0.65
    MAX_SCALE = 1.45

    def estimate(
        self,
        default_serving_g: float,
        box_area_ratio: float | None = None,
        mode: str = "detected",
    ) -> dict:
        base = float(default_serving_g or self.DEFAULT_WEIGHT_G)

        if mode != "detected" or box_area_ratio is None:
            weight = round(base / 5.0) * 5.0
            return {
                "estimated_weight_g": float(max(20.0, weight)),
                "method": "reference_serving",
                "note": "Default reference serving weight (adjust slider to match your plate).",
            }

        # Gentle relative-size adjustment only — NOT a physical volume measurement.
        clamped_ratio = min(max(float(box_area_ratio), 0.03), 0.60)
        scale = 0.78 + clamped_ratio * 1.15
        scale = max(self.MIN_SCALE, min(self.MAX_SCALE, scale))
        weight = round((base * scale) / 5.0) * 5.0

        return {
            "estimated_weight_g": float(max(20.0, weight)),
            "method": "reference_plus_relative_area",
            "note": (
                "Approximate estimate anchored to a standard serving and gently adjusted "
                "for relative visible area; confirm grams using the slider."
            ),
        }
