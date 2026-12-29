function getCsrfToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    return meta ? meta.getAttribute("content") : "";
}

document.addEventListener("DOMContentLoaded", () => {
    initUploadForm();
    initCameraCapture();
    initImageToggle();
    initInteractiveItemEditors();
    initDashboardCharts();
    initAdminCharts();
    initAdminNutritionEditor();
    initSettingsCalculator();
    initAssistantChat();
    initMealQuickQA();
    init3DTiltCards();
});

function initUploadForm() {
    const fileInput = document.getElementById("food_image");
    const dropZone = document.getElementById("drop-zone");
    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const previewFilename = document.getElementById("preview-filename");
    const uploadForm = document.getElementById("upload-form");
    const analyzeBtn = document.getElementById("analyze-btn");
    const analyzeSpinner = document.getElementById("analyze-spinner");
    const analyzeText = document.getElementById("analyze-btn-text");
    const clearBtn = document.getElementById("clear-preview-btn");
    const clientError = document.getElementById("upload-client-error");
    const promptEl = document.getElementById("drop-zone-prompt");
    const analyzeIcon = document.getElementById("analyze-icon");

    if (!fileInput || !dropZone) return;
    const validTypes = ["image/jpeg", "image/png", "image/webp"];
    let lastPreviewUrl = null;

    function setClientError(msg) {
        if (!clientError) return;
        if (msg) {
            clientError.textContent = msg;
            clientError.classList.remove("d-none");
        } else {
            clientError.classList.add("d-none");
        }
    }

    function clearPreview() {
        fileInput.value = "";
        previewContainer.style.display = "none";
        if (promptEl) promptEl.style.display = "block";
        if (lastPreviewUrl) {
            URL.revokeObjectURL(lastPreviewUrl);
            lastPreviewUrl = null;
        }
    }

    function showPreview(file) {
        setClientError("");
        if (!file) {
            clearPreview();
            return;
        }
        if (!validTypes.includes(file.type)) {
            setClientError("Please select a JPG, PNG, or WEBP image.");
            clearPreview();
            return;
        }
        if (file.size > 10 * 1024 * 1024) {
            setClientError("Image size must be below 10 MB.");
            clearPreview();
            return;
        }
        if (lastPreviewUrl) URL.revokeObjectURL(lastPreviewUrl);
        lastPreviewUrl = URL.createObjectURL(file);
        imagePreview.src = lastPreviewUrl;
        previewFilename.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
        previewContainer.style.display = "block";
        if (promptEl) promptEl.style.display = "none";
    }

    dropZone.addEventListener("click", (e) => {
        if (e.target && e.target.id === "clear-preview-btn") return;
        fileInput.click();
    });
    if (clearBtn) {
        clearBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            clearPreview();
        });
    }
    fileInput.addEventListener("change", () => showPreview(fileInput.files[0]));

    ["dragenter", "dragover"].forEach((evtName) => {
        dropZone.addEventListener(evtName, (e) => {
            e.preventDefault();
            dropZone.classList.add("drag-active");
        });
    });

    ["dragleave", "drop"].forEach((evtName) => {
        dropZone.addEventListener(evtName, (e) => {
            e.preventDefault();
            dropZone.classList.remove("drag-active");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        const files = e.dataTransfer.files;
        if (files && files.length > 0) {
            fileInput.files = files;
            showPreview(files[0]);
        }
    });

    if (uploadForm && analyzeBtn) {
        uploadForm.addEventListener("submit", (e) => {
            if (!fileInput.files || fileInput.files.length === 0) {
                e.preventDefault();
                setClientError("Please choose or capture a meal photo before clicking Analyze Meal.");
                return;
            }
            setClientError("");
            analyzeBtn.disabled = true;
            if (analyzeSpinner) analyzeSpinner.classList.remove("d-none");
            if (analyzeIcon) analyzeIcon.classList.add("d-none");
            if (analyzeText) analyzeText.textContent = "Analyzing...";
        });
    }
}

function initImageToggle() {
    const img = document.getElementById("result-meal-image");
    const buttons = document.querySelectorAll("[data-img-toggle]");
    if (!img || buttons.length === 0) return;

    buttons.forEach((btn) => {
        btn.addEventListener("click", () => {
            const mode = btn.getAttribute("data-img-toggle");
            if (mode === "original") {
                img.src = img.dataset.originalSrc;
            } else if (mode === "gradcam" && img.dataset.gradcamSrc) {
                img.src = img.dataset.gradcamSrc;
            } else {
                img.src = img.dataset.annotatedSrc;
            }
            buttons.forEach((b) => {
                const active = b === btn;
                b.classList.toggle("btn-success", active);
                b.classList.toggle("active", active);
                b.classList.toggle("btn-outline-success", !active);
            });
        });
    });
}

function initInteractiveItemEditors() {
    const resultsSection = document.getElementById("results-section");
    if (!resultsSection) return;
    const mealId = resultsSection.dataset.mealId;
    if (!mealId) return;

    function updateTotalsUI(totals) {
        if (!totals) return;
        const setText = (id, text) => {
            const el = document.getElementById(id);
            if (el) el.textContent = text;
        };
        setText("total-calories", Math.round(totals.total_calories_kcal));
        setText("total-weight", `${Math.round(totals.total_weight_g)} g`);
        setText("total-protein", `${totals.total_protein_g} g`);
        setText("total-carbs", `${totals.total_carbs_g} g`);
        setText("total-fat", `${totals.total_fat_g} g`);
        setText("total-fiber", `${totals.total_fiber_g} g`);

        const pCal = (totals.total_protein_g || 0) * 4;
        const cCal = (totals.total_carbs_g || 0) * 4;
        const fCal = (totals.total_fat_g || 0) * 9;
        const sum = pCal + cCal + fCal;
        if (sum > 0) {
            const pPct = Math.round((pCal / sum) * 100);
            const cPct = Math.round((cCal / sum) * 100);
            const fPct = Math.max(0, 100 - pPct - cPct);
            const bp = document.getElementById("bar-protein");
            const bc = document.getElementById("bar-carbs");
            const bf = document.getElementById("bar-fat");
            const txt = document.getElementById("macro-share-text");
            if (bp) bp.style.width = `${pPct}%`;
            if (bc) bc.style.width = `${cPct}%`;
            if (bf) bf.style.width = `${fPct}%`;
            if (txt) txt.textContent = `Protein ${pPct}% · Carbs ${cPct}% · Fat ${fPct}%`;
        }
    }

    function updateCardUI(card, updatedItem) {
        card.querySelector(".item-title").textContent = updatedItem.display_name;
        card.querySelector(".item-category").textContent = updatedItem.category;
        card.querySelector(".item-unit").textContent = updatedItem.serving_unit;
        card.querySelector(".item-calories").textContent = `${Math.round(updatedItem.calories_kcal)} kcal`;
        card.querySelector(".item-protein").textContent = updatedItem.protein_g;
        card.querySelector(".item-carbs").textContent = updatedItem.carbs_g;
        card.querySelector(".item-fat").textContent = updatedItem.fat_g;
        card.querySelector(".item-weight-label").textContent = Math.round(updatedItem.estimated_weight_g);

        const slider = card.querySelector(".item-weight-slider");
        if (slider && updatedItem.default_serving_g) {
            slider.dataset.defaultServing = updatedItem.default_serving_g;
        }

        const select = card.querySelector(".item-food-select");
        if (select) select.value = updatedItem.food_key;

        card.querySelectorAll(".quick-pick-btn").forEach((btn) => {
            const isActive = btn.dataset.foodKey === updatedItem.food_key;
            btn.classList.toggle("btn-success", isActive);
            btn.classList.toggle("btn-outline-secondary", !isActive);
        });
    }

    async function persistItemUpdate(card, foodKey, weightG) {
        const itemId = card.dataset.itemId;
        const statusEl = card.querySelector(".item-save-status");
        if (statusEl) statusEl.textContent = "Saving...";

        try {
            const response = await fetch(`/meal/${mealId}/item/${itemId}/update`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "X-CSRFToken": getCsrfToken(),
                },
                body: JSON.stringify({ food_key: foodKey, estimated_weight_g: weightG }),
            });
            if (!response.ok) throw new Error("Failed to save update");

            const data = await response.json();
            updateTotalsUI(data.totals);
            const updatedItem = data.items.find((i) => String(i.id) === String(itemId));
            if (updatedItem) updateCardUI(card, updatedItem);
            if (statusEl) {
                statusEl.textContent = "Saved to meal log";
                setTimeout(() => { statusEl.textContent = ""; }, 1800);
            }
        } catch (err) {
            if (statusEl) statusEl.textContent = "Could not save change — try again.";
        }
    }

    document.querySelectorAll(".item-card").forEach((card) => {
        const select = card.querySelector(".item-food-select");
        const slider = card.querySelector(".item-weight-slider");
        const weightLabel = card.querySelector(".item-weight-label");
        let debounceTimer = null;

        if (slider) {
            slider.addEventListener("input", () => {
                if (weightLabel) weightLabel.textContent = slider.value;
                clearTimeout(debounceTimer);
                debounceTimer = setTimeout(() => {
                    persistItemUpdate(card, select.value, Number(slider.value));
                }, 250);
            });
        }

        if (select) {
            select.addEventListener("change", () => {
                persistItemUpdate(card, select.value, Number(slider.value));
            });
        }

        card.querySelectorAll(".quick-pick-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                persistItemUpdate(card, btn.dataset.foodKey, Number(slider.value));
            });
        });

        card.querySelectorAll(".portion-preset-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
                const scale = Number(btn.dataset.scale || 1);
                const base = Number(slider.dataset.defaultServing || 150);
                const targetWeight = Math.min(600, Math.max(20, Math.round((base * scale) / 5) * 5));
                slider.value = targetWeight;
                if (weightLabel) weightLabel.textContent = targetWeight;
                persistItemUpdate(card, select.value, targetWeight);
            });
        });
    });
}

function initCameraCapture() {
    const openBtn = document.getElementById("open-camera-btn");
    const closeBtn = document.getElementById("close-camera-btn");
    const captureBtn = document.getElementById("capture-photo-btn");
    const panel = document.getElementById("camera-panel");
    const video = document.getElementById("camera-video");
    const canvas = document.getElementById("camera-canvas");
    const fileInput = document.getElementById("food_image");
    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const previewFilename = document.getElementById("preview-filename");
    const promptEl = document.getElementById("drop-zone-prompt");

    if (!openBtn || !panel || !video || !canvas || !fileInput) return;
    let activeStream = null;

    function stopStream() {
        if (activeStream) {
            activeStream.getTracks().forEach((t) => t.stop());
            activeStream = null;
        }
        video.srcObject = null;
        panel.classList.add("d-none");
    }

    openBtn.addEventListener("click", async () => {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            alert("Camera access is not supported in this browser. Please upload an image file instead.");
            return;
        }
        try {
            activeStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "environment" },
                audio: false,
            });
            video.srcObject = activeStream;
            panel.classList.remove("d-none");
        } catch (err) {
            alert("Unable to access camera. Check browser permissions or upload a file instead.");
        }
    });

    if (closeBtn) closeBtn.addEventListener("click", stopStream);

    if (captureBtn) {
        captureBtn.addEventListener("click", () => {
            if (!video.videoWidth || !video.videoHeight) return;
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            canvas.getContext("2d").drawImage(video, 0, 0);
            canvas.toBlob((blob) => {
                if (!blob) return;
                const file = new File([blob], `camera_meal_${Date.now()}.jpg`, { type: "image/jpeg" });
                const dt = new DataTransfer();
                dt.items.add(file);
                fileInput.files = dt.files;
                if (imagePreview && previewContainer && previewFilename) {
                    if (imagePreview.dataset.camUrl) {
                        URL.revokeObjectURL(imagePreview.dataset.camUrl);
                    }
                    const camUrl = URL.createObjectURL(file);
                    imagePreview.dataset.camUrl = camUrl;
                    imagePreview.src = camUrl;
                    previewFilename.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
                    previewContainer.style.display = "block";
                    if (promptEl) promptEl.style.display = "none";
                }
                stopStream();
            }, "image/jpeg", 0.92);
        });
    }
}

function initDashboardCharts() {
    const data = window.NUTRIVISION_CHART_DATA;
    if (!data || typeof Chart === "undefined") return;

    const calCtx = document.getElementById("caloriesChart");
    if (calCtx) {
        new Chart(calCtx, {
            type: "bar",
            data: {
                labels: data.labels,
                datasets: [
                    {
                        label: "Calories (kcal)",
                        data: data.calories,
                        backgroundColor: "rgba(25, 135, 84, 0.78)",
                        borderRadius: 8,
                    },
                    {
                        label: "Daily Goal",
                        data: data.labels.map(() => data.goal),
                        type: "line",
                        borderColor: "#dc3545",
                        borderDash: [6, 4],
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false,
                    },
                ],
            },
            options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true } } },
        });
    }

    const macroCtx = document.getElementById("macrosChart");
    if (macroCtx) {
        const macros = data.macros;
        const hasValues = macros.protein + macros.carbs + macros.fat > 0;
        new Chart(macroCtx, {
            type: "doughnut",
            data: {
                labels: hasValues ? ["Protein (g)", "Carbs (g)", "Fat (g)"] : ["No data yet"],
                datasets: [{
                    data: hasValues ? [macros.protein, macros.carbs, macros.fat] : [1],
                    backgroundColor: hasValues ? ["#0d6efd", "#f0ad4e", "#dc3545"] : ["#dce4df"],
                    borderWidth: 0,
                }],
            },
            options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } },
        });
    }
}

function initAdminCharts() {
    const data = window.NUTRIVISION_ADMIN_CHARTS;
    if (!data || typeof Chart === "undefined") return;

    const trendCtx = document.getElementById("adminTrendChart");
    if (trendCtx) {
        new Chart(trendCtx, {
            type: "line",
            data: {
                labels: data.trend_labels,
                datasets: [{
                    label: "Analyses",
                    data: data.trend_counts,
                    borderColor: "#198754",
                    backgroundColor: "rgba(25, 135, 84, 0.14)",
                    fill: true,
                    tension: 0.3,
                }],
            },
            options: { responsive: true, maintainAspectRatio: false, scales: { y: { beginAtZero: true, ticks: { precision: 0 } } } },
        });
    }

    const topCtx = document.getElementById("adminTopFoodsChart");
    if (topCtx) {
        const hasData = data.top_food_labels && data.top_food_labels.length > 0;
        new Chart(topCtx, {
            type: "bar",
            data: {
                labels: hasData ? data.top_food_labels : ["No items yet"],
                datasets: [{
                    label: "Detections",
                    data: hasData ? data.top_food_counts : [0],
                    backgroundColor: "rgba(21, 93, 66, 0.82)",
                    borderRadius: 6,
                }],
            },
            options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, scales: { x: { beginAtZero: true, ticks: { precision: 0 } } } },
        });
    }
}

function initAdminNutritionEditor() {
    const buttons = document.querySelectorAll(".edit-nutrition-btn");
    if (!buttons.length) return;
    buttons.forEach((btn) => {
        btn.addEventListener("click", () => {
            document.getElementById("nutr-key").value = btn.dataset.key || "";
            document.getElementById("nutr-name").value = btn.dataset.name || "";
            document.getElementById("nutr-cat").value = btn.dataset.cat || "";
            document.getElementById("nutr-unit").value = btn.dataset.unit || "";
            document.getElementById("nutr-kcal").value = btn.dataset.kcal || 0;
            document.getElementById("nutr-pro").value = btn.dataset.pro || 0;
            document.getElementById("nutr-carb").value = btn.dataset.carb || 0;
            document.getElementById("nutr-fat").value = btn.dataset.fat || 0;
            document.getElementById("nutr-fib").value = btn.dataset.fib || 0;
            document.getElementById("nutr-serv").value = btn.dataset.serv || 150;
            document.getElementById("nutrition-form").scrollIntoView({ behavior: "smooth", block: "center" });
        });
    });
}

function initSettingsCalculator() {
    const calcBtn = document.getElementById("calc-tdee-btn");
    const presetSelect = document.getElementById("macro-preset");
    const calInput = document.getElementById("target-calories");
    const pInput = document.getElementById("target-protein");
    const cInput = document.getElementById("target-carbs");
    const fInput = document.getElementById("target-fat");
    const noteEl = document.getElementById("tdee-calc-note");

    if (!calInput || !pInput || !cInput || !fInput) return;

    function applyMacroPreset(calories) {
        const preset = presetSelect ? presetSelect.value : "balanced";
        const ratios = {
            balanced: [0.25, 0.50, 0.25],
            high_protein: [0.35, 0.40, 0.25],
            low_carb: [0.30, 0.25, 0.45],
        };
        if (!ratios[preset]) return;
        const [pr, cr, fr] = ratios[preset];
        pInput.value = Math.round((calories * pr) / 4);
        cInput.value = Math.round((calories * cr) / 4);
        fInput.value = Math.round((calories * fr) / 9);
    }

    if (presetSelect) {
        presetSelect.addEventListener("change", () => applyMacroPreset(Number(calInput.value) || 2000));
    }

    if (calcBtn) {
        calcBtn.addEventListener("click", () => {
            const age = Number(document.getElementById("bmr-age").value);
            const gender = document.getElementById("bmr-gender").value;
            const height = Number(document.getElementById("bmr-height").value);
            const weight = Number(document.getElementById("bmr-weight").value);
            const activity = document.getElementById("bmr-activity").value;
            const goal = document.getElementById("bmr-goal").value;

            if (!age || !height || !weight) {
                if (noteEl) noteEl.textContent = "Enter age, height, and weight first.";
                return;
            }

            let bmr = 10 * weight + 6.25 * height - 5 * age;
            bmr += gender === "female" ? -161 : 5;

            const factors = { sedentary: 1.2, light: 1.375, moderate: 1.55, active: 1.725 };
            let tdee = bmr * (factors[activity] || 1.55);
            if (goal === "lose") tdee -= 400;
            if (goal === "gain") tdee += 300;

            const finalCal = Math.min(6000, Math.max(1200, Math.round(tdee / 10) * 10));
            calInput.value = finalCal;
            applyMacroPreset(finalCal);
            if (noteEl) noteEl.textContent = `Calculated ~${finalCal} kcal/day`;
        });
    }
}

async function askAssistantAPI(question, mealId = null) {
    const resp = await fetch("/api/assistant/ask", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            "X-CSRFToken": getCsrfToken(),
        },
        body: JSON.stringify({ question, meal_id: mealId }),
    });
    return resp.json();
}

function appendChatMessage(container, role, text) {
    const empty = document.getElementById("ai-empty-state");
    if (empty) empty.remove();

    const wrapper = document.createElement("div");
    wrapper.className = `mb-2 d-flex ${role === "user" ? "justify-content-end" : "justify-content-start"}`;
    const bubble = document.createElement("div");
    bubble.className = `p-3 rounded-4 small ${role === "user" ? "bg-success text-white" : "bg-white border"}`;
    bubble.style.maxWidth = "85%";
    bubble.style.whiteSpace = "pre-wrap";
    bubble.textContent = text;
    wrapper.appendChild(bubble);
    container.appendChild(wrapper);
    container.scrollTop = container.scrollHeight;
}

function initAssistantChat() {
    const form = document.getElementById("ai-assistant-form");
    const input = document.getElementById("ai-question-input");
    const log = document.getElementById("ai-chat-log");
    const spinner = document.getElementById("ai-spinner");
    const sendBtn = document.getElementById("ai-send-btn");
    if (!form || !input || !log) return;

    document.querySelectorAll(".ai-prompt-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            input.value = chip.dataset.prompt || "";
            form.dispatchEvent(new Event("submit"));
        });
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const q = input.value.trim();
        if (!q) return;

        appendChatMessage(log, "user", q);
        input.value = "";
        sendBtn.disabled = true;
        if (spinner) spinner.classList.remove("d-none");

        try {
            const data = await askAssistantAPI(q, null);
            appendChatMessage(log, "assistant", data.ok ? data.answer : (data.error || "Unable to respond."));
        } catch (err) {
            appendChatMessage(log, "assistant", "Network error while contacting NutriVision AI.");
        } finally {
            sendBtn.disabled = false;
            if (spinner) spinner.classList.add("d-none");
        }
    });
}

function initMealQuickQA() {
    const form = document.getElementById("meal-ai-form");
    const input = document.getElementById("meal-ai-input");
    const answerBox = document.getElementById("meal-ai-answer");
    const spinner = document.getElementById("meal-ai-spinner");
    const resultsSection = document.getElementById("results-section");
    if (!form || !input || !answerBox || !resultsSection) return;

    const mealId = Number(resultsSection.dataset.mealId);

    document.querySelectorAll(".meal-ai-chip").forEach((chip) => {
        chip.addEventListener("click", () => {
            input.value = chip.dataset.prompt || "";
            form.dispatchEvent(new Event("submit"));
        });
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const q = input.value.trim();
        if (!q) return;

        if (spinner) spinner.classList.remove("d-none");
        answerBox.classList.remove("d-none");
        answerBox.textContent = "Thinking...";

        try {
            const data = await askAssistantAPI(q, mealId);
            answerBox.textContent = data.ok ? data.answer : (data.error || "Unable to answer right now.");
        } catch (err) {
            answerBox.textContent = "Network error while contacting NutriVision AI.";
        } finally {
            if (spinner) spinner.classList.add("d-none");
        }
    });
}

function init3DTiltCards() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (window.matchMedia("(pointer: coarse)").matches) return;

    const cards = document.querySelectorAll(".benchmark-card, .kpi-card");
    cards.forEach((card) => {
        card.addEventListener("mousemove", (e) => {
            const rect = card.getBoundingClientRect();
            const x = (e.clientX - rect.left) / rect.width - 0.5;
            const y = (e.clientY - rect.top) / rect.height - 0.5;
            const rx = (-y * 4).toFixed(2);
            const ry = (x * 4).toFixed(2);
            card.style.transform = `perspective(850px) translateY(-3px) rotateX(${rx}deg) rotateY(${ry}deg)`;
        });
        card.addEventListener("mouseleave", () => {
            card.style.transform = "";
        });
    });
}
