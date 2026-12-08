document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const browseBtn = document.getElementById("browseBtn");
    const dropzonePrompt = document.getElementById("dropzonePrompt");
    const previewArea = document.getElementById("previewArea");
    const imagePreview = document.getElementById("imagePreview");
    const previewFilename = document.getElementById("previewFilename");
    const previewMeta = document.getElementById("previewMeta");
    const clearImageBtn = document.getElementById("clearImageBtn");
    const loadSampleBtn = document.getElementById("loadSampleBtn");
    const consentCheckbox = document.getElementById("consentCheckbox");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const btnSpinner = document.getElementById("btnSpinner");
    const errorAlert = document.getElementById("errorAlert");

    const emptyState = document.getElementById("emptyState");
    const resultsContent = document.getElementById("resultsContent");
    const predictionCard = document.getElementById("predictionCard");
    const statusBadge = document.getElementById("statusBadge");
    const predictedClass = document.getElementById("predictedClass");
    const confidenceVal = document.getElementById("confidenceVal");
    const confidenceBar = document.getElementById("confidenceBar");
    const probabilitiesList = document.getElementById("probabilitiesList");
    const shapContainer = document.getElementById("shapContainer");
    const shapMetaTag = document.getElementById("shapMetaTag");
    const downloadPdfBtn = document.getElementById("downloadPdfBtn");
    const downloadJsonBtn = document.getElementById("downloadJsonBtn");
    const newScanTopBtn = document.getElementById("newScanTopBtn");
    const newScanBottomBtn = document.getElementById("newScanBottomBtn");
    const deviceBadge = document.getElementById("deviceBadge");

    let currentFile = null;
    let latestPredictionData = null;

    // Check backend health and device
    async function checkHealth() {
        try {
            const res = await fetch("/api/health");
            if (res.ok) {
                const data = await res.json();
                deviceBadge.textContent = `Online • ${data.device.toUpperCase()} • ${data.classes_count} Classes`;
                deviceBadge.classList.remove("badge-outline");
                deviceBadge.classList.add("badge-pulse");
            } else {
                deviceBadge.textContent = "Engine Offline";
            }
        } catch (err) {
            deviceBadge.textContent = "Engine Offline";
        }
    }
    checkHealth();

    // File selection triggers
    browseBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Drag & Drop
    ["dragenter", "dragover"].forEach((event) => {
        dropzone.addEventListener(event, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("dragover");
        });
    });

    ["dragleave", "drop"].forEach((event) => {
        dropzone.addEventListener(event, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("dragover");
        });
    });

    dropzone.addEventListener("drop", (e) => {
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    // File Preview Handler
    function handleFileSelect(file) {
        if (!file.type.startsWith("image/")) {
            showError("Please select a valid image file (JPEG, PNG, WEBP, BMP).");
            return;
        }

        currentFile = file;
        hideError();

        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            previewFilename.textContent = file.name;

            const img = new Image();
            img.onload = () => {
                const sizeKb = (file.size / 1024).toFixed(1);
                const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
                const displaySize = file.size > 1024 * 1024 ? `${sizeMb} MB` : `${sizeKb} KB`;
                previewMeta.textContent = `${img.naturalWidth} × ${img.naturalHeight} px • ${displaySize}`;
            };
            img.src = e.target.result;

            dropzonePrompt.style.display = "none";
            previewArea.style.display = "flex";
            analyzeBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    // Clear image
    clearImageBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        resetImageSelection();
    });

    function resetImageSelection() {
        currentFile = null;
        fileInput.value = "";
        imagePreview.src = "";
        dropzonePrompt.style.display = "block";
        previewArea.style.display = "none";
        analyzeBtn.disabled = true;
        hideError();
    }

    // Start New Scan / Reset full interface
    function startNewScan() {
        resetImageSelection();
        latestPredictionData = null;
        resultsContent.style.display = "none";
        emptyState.style.display = "flex";
        if (newScanTopBtn) newScanTopBtn.style.display = "none";
        dropzone.scrollIntoView({ behavior: "smooth", block: "center" });
    }

    if (newScanTopBtn) {
        newScanTopBtn.addEventListener("click", startNewScan);
    }
    if (newScanBottomBtn) {
        newScanBottomBtn.addEventListener("click", startNewScan);
    }

    // Load Benchmark Sample
    loadSampleBtn.addEventListener("click", async () => {
        try {
            loadSampleBtn.textContent = "Loading...";
            loadSampleBtn.disabled = true;
            const res = await fetch("/api/sample");
            if (!res.ok) throw new Error("Could not load sample fundus image");
            const blob = await res.blob();
            const file = new File([blob], "sample_fundus.jpeg", { type: "image/jpeg" });
            handleFileSelect(file);
        } catch (err) {
            showError("Failed to load sample image: " + err.message);
        } finally {
            loadSampleBtn.textContent = "Load Benchmark Sample";
            loadSampleBtn.disabled = false;
        }
    });

    // Run Analysis
    analyzeBtn.addEventListener("click", async () => {
        if (!currentFile) return;

        hideError();
        setLoading(true);

        const formData = new FormData();
        formData.append("image", currentFile);
        formData.append("consent", consentCheckbox.checked ? "true" : "false");

        try {
            const res = await fetch("/api/predict", {
                method: "POST",
                body: formData,
            });

            const data = await res.json();
            if (!res.ok) {
                throw new Error(data.error || data.details || "Inference failed");
            }

            latestPredictionData = data;
            renderResults(data);

        } catch (err) {
            showError(`Prediction error: ${err.message}`);
        } finally {
            setLoading(false);
        }
    });

    // Render Prediction Results
    function renderResults(data) {
        emptyState.style.display = "none";
        resultsContent.style.display = "flex";
        if (newScanTopBtn) newScanTopBtn.style.display = "inline-flex";

        // Prediction Card styling
        const isHealthy = data.is_healthy;
        predictionCard.className = `prediction-card ${isHealthy ? "healthy" : "unhealthy"}`;
        statusBadge.textContent = isHealthy ? "HEALTHY" : "NON-HEALTHY (PATHOLOGY DETECTED)";
        predictedClass.textContent = data.predicted_class;
        confidenceVal.textContent = `${data.confidence_percentage}%`;
        confidenceBar.style.width = `${Math.min(100, data.confidence_percentage)}%`;

        // 10 Class Probability List
        probabilitiesList.innerHTML = "";
        data.probabilities.forEach((item, index) => {
            const isTop = index === 0;
            const itemDiv = document.createElement("div");
            itemDiv.className = `prob-item ${isTop ? "is-top" : ""}`;

            const tagClass = item.is_healthy ? "healthy" : "pathological";
            const tagText = item.is_healthy ? "Healthy" : "Pathological";

            itemDiv.innerHTML = `
                <div class="prob-row-header">
                    <span class="prob-name">
                        ${isTop ? "★ " : ""}${item.class_name}
                        <span class="prob-tag ${tagClass}">${tagText}</span>
                    </span>
                    <span class="prob-val">${item.percentage.toFixed(2)}%</span>
                </div>
                <div class="prob-bar-track">
                    <div class="prob-bar-indicator" style="width: ${item.percentage}%;"></div>
                </div>
            `;
            probabilitiesList.appendChild(itemDiv);
        });

        // SHAP Section
        renderShap(data.shap_explanation);
    }

    function renderShap(shap) {
        if (!shap || !shap.available) {
            shapMetaTag.textContent = "Unavailable";
            shapContainer.innerHTML = `
                <div class="shap-unavailable">
                    <strong>Explanation unavailable:</strong> ${shap ? (shap.message || shap.error) : "SHAP is not available."}
                    <div style="font-size: 0.75rem; margin-top: 0.25rem; color: #94a3b8;">
                        ${shap && shap.error ? `Technical note: ${shap.error}` : "Features cannot be attributed."}
                    </div>
                </div>
            `;
            return;
        }

        shapMetaTag.textContent = shap.method || "TreeExplainer";
        let html = `
            <div style="font-size: 0.8rem; margin-bottom: 0.65rem; color: var(--text-secondary);">
                Mean Absolute SHAP: <strong>${shap.mean_abs_shap}</strong> | Max Absolute SHAP: <strong>${shap.max_abs_shap}</strong>
            </div>
            <div class="shap-features-grid">
                <div class="shap-column positive">
                    <div class="shap-column-title"><span>▲</span> Top Positive Features</div>
        `;

        (shap.top_positive_features || []).forEach((f) => {
            html += `
                <div class="shap-item">
                    <span>${f.feature_name}</span>
                    <span class="val">+${f.shap_value.toFixed(4)}</span>
                </div>
            `;
        });

        html += `
                </div>
                <div class="shap-column negative">
                    <div class="shap-column-title"><span>▼</span> Top Suppressive Features</div>
        `;

        (shap.top_negative_features || []).forEach((f) => {
            html += `
                <div class="shap-item">
                    <span>${f.feature_name}</span>
                    <span class="val">${f.shap_value.toFixed(4)}</span>
                </div>
            `;
        });

        html += `
                </div>
            </div>
        `;

        shapContainer.innerHTML = html;
    }

    // Report Downloads
    downloadPdfBtn.addEventListener("click", async () => {
        if (!latestPredictionData) return;
        try {
            downloadPdfBtn.disabled = true;
            downloadPdfBtn.textContent = "Generating PDF...";

            const res = await fetch("/api/report/pdf", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(latestPredictionData),
            });

            if (!res.ok) throw new Error("PDF generation failed on server");

            const blob = await res.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `RetinalResNetMA_Report_${new Date().toISOString().slice(0, 10)}.pdf`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            window.URL.revokeObjectURL(url);
        } catch (err) {
            alert(`Error downloading PDF: ${err.message}`);
        } finally {
            downloadPdfBtn.disabled = false;
            downloadPdfBtn.innerHTML = '<span class="btn-icon">📄</span> Download PDF Report';
        }
    });

    downloadJsonBtn.addEventListener("click", async () => {
        if (!latestPredictionData) return;
        try {
            downloadJsonBtn.disabled = true;
            downloadJsonBtn.textContent = "Exporting JSON...";

            const res = await fetch("/api/report/json", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(latestPredictionData),
            });

            if (!res.ok) throw new Error("JSON export failed on server");

            const blob = await res.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `RetinalResNetMA_Report_${new Date().toISOString().slice(0, 10)}.json`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            window.URL.revokeObjectURL(url);
        } catch (err) {
            alert(`Error downloading JSON: ${err.message}`);
        } finally {
            downloadJsonBtn.disabled = false;
            downloadJsonBtn.innerHTML = '<span class="btn-icon">💾</span> Download JSON Data';
        }
    });

    function setLoading(isLoading) {
        analyzeBtn.disabled = isLoading;
        if (isLoading) {
            btnSpinner.style.display = "inline-block";
            analyzeBtn.querySelector(".btn-text").textContent = "Extracting Features & Classifying...";
        } else {
            btnSpinner.style.display = "none";
            analyzeBtn.querySelector(".btn-text").textContent = "Run E1 + XGBoost Analysis";
        }
    }

    function showError(msg) {
        errorAlert.textContent = msg;
        errorAlert.style.display = "block";
    }

    function hideError() {
        errorAlert.style.display = "none";
        errorAlert.textContent = "";
    }
});
