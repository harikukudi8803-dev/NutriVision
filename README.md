# NutriVision

AI-assisted multi-item Indian food recognition, interactive nutrition estimation, and Google Gemini diet assistant.

## Architecture (Two-Stage Pipeline + AI Assistant)

```text
Meal Photo Upload / Camera Capture
      │
      ▼
1. YOLOv8n Food Region Detector (model_assets/best.pt, 1 class: "food")
      │  └─ Fallback: whole image if no distinct bounding boxes are found
      ▼
2. EfficientNet-B0 Classifier (model_assets/nutrivision_efficientnet_b0.pth, 104 classes)
      │  └─ Top-3 predictions + confidence + optional Grad-CAM XAI heatmap
      ▼
3. Nutrition & Dietary Engine (datasets/nutrition/indian_food_nutrition.json + SQLite)
      │  └─ Per-100g macros scaled by portion weight + diet/allergen alerts
      ▼
4. Google AI Studio (Gemini) Nutrition Assistant + SQLite Dashboard + Admin Console
```

## Measured Model Metrics

| Component | Model | Dataset / Classes | Key Metrics |
|---|---|---|---|
| **Detector (Active)** | YOLOv8n (`best.pt`) | 1-class `food` | Val Precision `83.21%`, Recall `78.43%`, **mAP@50 `85.73%`**, mAP@50–95 `64.55%` |
| **Detector (Active — Specialist)** | YOLOv8n (`nutrivision_yolov8n_best.pt`) | 81 Indian food classes | Checkpoint Val mAP@50 `56.07%` / Reported Test mAP@50 `62.89%` |
| **Classifier (Active)** | EfficientNet-B0 (`nutrivision_efficientnet_b0.pth`) | 144,737 clean images, 104 classes | **Test Acc `90.15%`**, **Macro F1 `85.59%`** (best epoch 9) |

## Run Locally (Windows PowerShell)

1. Activate the virtual environment:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and add your secrets:

   ```env
   SECRET_KEY=replace-with-a-long-random-secret
   GEMINI_API_KEY=your-google-ai-studio-api-key
   GEMINI_MODEL=gemini-2.5-flash
   ```

4. *(Optional)* Create an admin account for `/admin`:

   ```powershell
   python create_admin.py --username admin --email admin@nutrivision.local
   ```

5. Start the app:

   ```powershell
   python app.py
   ```

   Open http://127.0.0.1:5000

## Deployment (Render / Railway / VPS)

- Included `Procfile`: `web: gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 "app:create_app()"`
- Required environment variables in your host: `SECRET_KEY`, `FLASK_DEBUG=0`, `GEMINI_API_KEY` (and `DATABASE_URL` if using managed Postgres/persistent disk).
- To access `/admin` on a fresh cloud deployment (even without SSH), also set `ADMIN_USERNAME`, `ADMIN_EMAIL`, and `ADMIN_PASSWORD` in your host's environment variables—NutriVision automatically creates/promotes that admin user on startup.
- `.gitignore` excludes the 12 GB raw training `datasets/` while **keeping** `datasets/nutrition/indian_food_nutrition.json` and all 3 active model weights (`best.pt`, `nutrivision_yolov8n_best.pt`, `nutrivision_efficientnet_b0.pth`, ~28 MB total) so cloud deployments boot cleanly.

## Limitations & Honesty Notes

- Single 2D photos cannot measure exact depth, density, or hidden oil/ghee/sugar. Portion weights start from reference serving sizes gently scaled by box area and can be adjusted interactively.
- Nutrition values are approximate reference averages derived from USDA FoodData Central and ICMR-NIN Indian Food Composition Tables (IFCT 2017).
