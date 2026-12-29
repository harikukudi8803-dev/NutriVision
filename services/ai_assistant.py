"""Google AI Studio (Gemini) nutrition assistant for NutriVision."""

import os

import requests

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None


SYSTEM_PROMPT = """You are NutriVision AI, a helpful Indian nutrition and meal-planning assistant.
Rules:
1. Give practical, clear, culturally relevant advice for Indian foods (home-cooked & restaurant dishes).
2. Use the provided user profile (diet preference, allergens, daily calorie/macro goals) and meal context when available.
3. Never invent laboratory accuracy: remind users briefly when appropriate that photo calorie counts are estimates.
4. Do not diagnose or prescribe medical treatment; suggest consulting a doctor or registered dietitian for medical conditions.
5. Keep answers concise, structured with bullet points, and actionable."""


class GeminiNutritionAssistant:
    """Handles user nutrition queries via Google AI Studio (Gemini)."""

    def __init__(self):
        pass

    @property
    def default_model(self) -> str:
        return (os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash").strip()

    @property
    def api_key(self) -> str:
        return (os.environ.get("GEMINI_API_KEY") or "").strip()

    @property
    def is_configured(self) -> bool:
        key = self.api_key
        return bool(key and key != "your-google-ai-studio-api-key")

    @staticmethod
    def build_context_block(user=None, meal_data: dict | None = None, today_summary: dict | None = None) -> str:
        parts = []
        if user:
            allergens = ", ".join(user.allergens) if user.allergens else "None"
            parts.append(
                "User Profile:\n"
                f"- Diet preference: {user.diet_preference}\n"
                f"- Allergens: {allergens}\n"
                f"- Daily targets: {user.daily_calorie_goal} kcal | "
                f"Protein {user.protein_goal_g}g | Carbs {user.carbs_goal_g}g | Fat {user.fat_goal_g}g\n"
                f"- Fitness goal: {user.fitness_goal} ({user.activity_level} activity)"
            )
        if today_summary:
            parts.append(
                "Today's Logged Intake So Far:\n"
                f"- Calories: {today_summary.get('calories', 0)} kcal | "
                f"Protein: {today_summary.get('protein', 0)}g | "
                f"Carbs: {today_summary.get('carbs', 0)}g | "
                f"Fat: {today_summary.get('fat', 0)}g"
            )
        if meal_data:
            items_lines = "\n".join(
                f"  * {i['display_name']}: {i['estimated_weight_g']}g "
                f"({i['calories_kcal']} kcal, P {i['protein_g']}g, C {i['carbs_g']}g, F {i['fat_g']}g)"
                for i in meal_data.get("items", [])
            )
            totals = meal_data.get("totals", {})
            parts.append(
                "Analyzed Meal Context:\n"
                f"- Total: {totals.get('total_calories_kcal', 0)} kcal, "
                f"Weight {totals.get('total_weight_g', 0)}g, "
                f"P {totals.get('total_protein_g', 0)}g / "
                f"C {totals.get('total_carbs_g', 0)}g / "
                f"F {totals.get('total_fat_g', 0)}g\n"
                f"- Items:\n{items_lines}"
            )
        return "\n\n".join(parts)

    def ask(self, question: str, user=None, meal_data: dict | None = None, today_summary: dict | None = None) -> dict:
        clean_q = (question or "").strip()
        if not clean_q:
            return {"ok": False, "error": "Please enter a question."}
        if len(clean_q) > 1000:
            return {"ok": False, "error": "Question is too long (max 1000 characters)."}
        if not self.is_configured:
            return {
                "ok": False,
                "not_configured": True,
                "error": (
                    "Google AI Studio API key is not configured yet. "
                    "Add GEMINI_API_KEY=your-key to your .env file and restart the server."
                ),
            }

        context_block = self.build_context_block(user=user, meal_data=meal_data, today_summary=today_summary)
        full_prompt = f"{context_block}\n\nUser Question: {clean_q}" if context_block else clean_q

        # Try official google-genai SDK first, fall back to REST API
        if genai is not None:
            try:
                client = genai.Client(api_key=self.api_key)
                response = client.models.generate_content(
                    model=self.default_model,
                    contents=full_prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.4,
                        max_output_tokens=600,
                    ),
                )
                text = (response.text or "").strip()
                if text:
                    return {"ok": True, "answer": text, "model": self.default_model}
            except Exception as exc:
                return {"ok": False, "error": f"Gemini API error: {exc}"}

        # REST fallback via requests
        try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.default_model}:generateContent?key={self.api_key}"
            )
            payload = {
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": full_prompt}]}],
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 600},
            }
            resp = requests.post(url, json=payload, timeout=25)
            data = resp.json()
            if resp.status_code != 200:
                msg = data.get("error", {}).get("message", f"HTTP {resp.status_code}")
                return {"ok": False, "error": f"Gemini API error: {msg}"}
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                answer = "".join(p.get("text", "") for p in parts).strip()
                if answer:
                    return {"ok": True, "answer": answer, "model": self.default_model}
            return {"ok": False, "error": "Empty response from Gemini."}
        except Exception as exc:
            return {"ok": False, "error": f"Failed to reach Gemini API: {exc}"}
