# RetinalResNet-MA Retinal Fundus Classification Application

A clean, responsive web application for automated retinal fundus image classification using the trained **E1 deep-learning backbone (RetinalResNet-MA)** for 512-dimensional feature extraction and a trained **XGBoost 10-class gradient-boosted decision tree** classifier.

> **RESEARCH PROTOTYPE DISCLAIMER**  
> This software is an academic research prototype intended solely for algorithmic benchmarking and scientific evaluation. It is **NOT** a clinically validated medical device, has not been cleared by regulatory health agencies, and **MUST NOT** be used for medical diagnosis, clinical triage, or patient treatment decisions.

---

## Key Features

1. **Exact Preprocessing Preserved**:
   - RGB conversion
   - Contrast Limited Adaptive Histogram Equalization (**CLAHE**) in LAB color space (`clipLimit=2.0`, `tileGridSize=(8, 8)`)
   - Resize to 224×224 pixels
   - PyTorch `ToTensor()` normalization
   - ImageNet distribution normalization: $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$

2. **10-Class Fundus Classification & Health Status**:
   - Primary predicted class and confidence level
   - Clear binary health classification:
     - **Healthy Retinal Fundus** (when predicted class is `Healthy`)
     - **Non-Healthy (Pathology Detected)** (for the 9 pathological conditions)
   - Full distribution across all 10 retinal categories:
     1. Central Serous Chorioretinopathy_Color Fundus
     2. Diabetic Retinopathy
     3. Disc Edema
     4. Glaucoma
     5. Healthy
     6. Macular Scar
     7. Myopia
     8. Pterygium
     9. Retinal Detachment
     10. Retinitis Pigmentosa

3. **Singleton Model Architecture & Feature Extraction**:
   - Models are validated and loaded once into memory on server startup (not reloaded per request).
   - Trained `RetinalResNetMA` extracts the 512-dimensional latent feature vector.
   - 512-d feature vector is passed directly to the trained XGBoost model (`xgboost_e1.json`).

4. **Real SHAP Feature Attribution**:
   - Utilizes `shap.TreeExplainer` on the trained XGBoost model.
   - Explains latent feature dimensions with positive and suppressive contributions towards the predicted condition.
   - **No fabricated values**: If SHAP fails or is technically incompatible, a clear *"Explanation unavailable"* message is surfaced and technical error logs are preserved.

5. **Downloadable Prediction Reports**:
   - **PDF Report**: High-resolution, multi-section research summary generated via ReportLab including image details, prediction, health status, 10-class table, SHAP summary, model specifications, and research disclaimers.
   - **JSON Export**: Complete structured JSON output for academic records or downstream pipeline integration.

6. **Informed Research Consent Flow**:
   - Optional, explicit opt-in checkbox to contribute anonymized scans for academic research.
   - **Privacy First**: If consent is not provided (default), the image is processed purely in memory and immediately discarded. Never saved to persistent storage without consent.

---

## Directory Structure

```text
p:\RectinalResNetMa_App\
├── app\
│   ├── __init__.py           # Flask app factory and singleton initialization
│   ├── config.py             # Environment configuration (.env support)
│   ├── models.py             # RetinalResNetMA PyTorch architecture
│   ├── preprocessing.py      # Exact E1 LAB CLAHE (2.0, 8x8) and 224x224 pipeline
│   ├── inference.py          # Singleton inference engine & SHAP TreeExplainer
│   ├── reporting.py          # ReportLab PDF & JSON report generators
│   ├── routes.py             # Web views & REST API endpoints
│   ├── static\
│   │   ├── css\style.css     # Responsive medical-tech stylesheet
│   │   └── js\app.js         # Interactive upload, preview, inference, & export
│   └── templates\
│       └── index.html        # Responsive web application interface
├── checkpoints\
│   ├── E1\best_model.pt      # Trained E1 PyTorch model checkpoint
│   └── XGBoost_E1\xgboost_e1.json  # Trained XGBoost classifier
├── samples\
│   └── sample_fundus.jpeg    # Sample benchmark image for demo testing
├── research_data\            # Anonymized images (saved ONLY with explicit consent)
├── tests\                    # Comprehensive test suite (27 tests)
│   ├── test_preprocessing.py
│   ├── test_models_inference.py
│   ├── test_shap.py
│   ├── test_reports.py
│   └── test_api.py
├── .env.example              # Environment variables template
├── .env                      # Local configuration
├── requirements.txt          # Python dependencies
├── run.py                    # Application launch script
└── README.md
```

---

## Windows Setup & Execution Guide

### 1. Requirements
- Python 3.10+ (tested on Python 3.12.4 64-bit on Windows)
- PowerShell or Windows Command Prompt

### 2. Install Dependencies
In your PowerShell terminal:
```powershell
cd P:\RectinalResNetMa_App
python -m pip install -r requirements.txt
```

### 3. Verify Checkpoints & Environment
The application looks for the model checkpoints at `checkpoints/E1/best_model.pt` and `checkpoints/XGBoost_E1/xgboost_e1.json`. Alternatively, specify custom paths in `.env`:

```env
E1_CHECKPOINT_PATH=P:\Mini project\retinal_e1_inference_bundle\checkpoints\E1\best_model.pt
XGBOOST_MODEL_PATH=P:\Mini project\retinal_e1_inference_bundle\checkpoints\XGBoost_E1\xgboost_e1.json
FLASK_HOST=127.0.0.1
FLASK_PORT=5000
FLASK_DEBUG=False
```

### 4. Run the Test Suite
Ensure all 27 unit and integration tests pass:
```powershell
python -m pytest tests/ -v
```

### 5. Launch the Web Application
Start the Flask server:
```powershell
python run.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## Using the Application

1. **Upload or Benchmark**:
   - Drag and drop a retinal fundus image or click **browse local file**.
   - Or click **Load Benchmark Sample** to immediately load the bundled fundus image.
2. **Review Preview**:
   - Check the client-side preview, filename, and image resolution.
3. **Research Consent**:
   - Check the box if you consent to archiving an anonymized copy for research validation. Leave unchecked for private, memory-only inference.
4. **Run Analysis**:
   - Click **Run E1 + XGBoost Analysis**.
   - View Primary Predicted Condition, Healthy vs Non-Healthy indicator, and the sorted 10-class probability breakdown.
   - Inspect SHAP latent feature attributions.
5. **Download Reports**:
   - Click **Download PDF Report** for a complete clinical research summary document.
   - Click **Download JSON Data** for raw machine-readable output.
6. **Start a New Scan**:
   - Click the top **🔄 Start New Scan** button in the analysis header or the bottom **➕ Start New Retinal Scan** button to instantly clear previous predictions, reset the upload dropzone, and smoothly scroll back to analyze another image.
