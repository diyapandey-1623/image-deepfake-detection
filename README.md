# FakeLens: Image Deepfake Detection System

An end-to-end deepfake detection application with a fine-tuned Vision Transformer backbone, MTCNN facial localization, Grad-CAM explainability with 5-region anatomical analysis, Error Level Analysis (ELA), EXIF metadata inspection, an automated SQLite audit log, downloadable PDF forensic reports, and a React + Tailwind CSS web interface.

---

## Features

- **Vision Transformer (ViT) Classification** -- Fine-tuned image classifier auto-downloaded from Hugging Face Hub on first startup, with optional local checkpoint or custom PyTorch CNN fallback (EfficientNet-B0, ResNet-18).
- **MTCNN Facial Localization** -- Detects and crops faces with a +20% boundary margin using `facenet-pytorch`. Applies EXIF orientation correction and normalizes oversized uploads (>1024px).
- **Grad-CAM Explainability** -- Projects attention heatmaps over facial geometry targeting the manipulation class on ViT (14x14 token grid) or CNN layers.
- **5-Region Anatomical Breakdown** -- Evaluates mean activation across Forehead & Hairline, Eyes, Nose, Mouth, and Cheeks & Jawline with Red/Yellow/Blue influence tiers.
- **Error Level Analysis (ELA)** -- Detects localized JPEG re-quantization inconsistencies on the original image bytes.
- **EXIF Metadata Audit** -- Scans image headers for editing software or AI generator markers.
- **Audit Log & PDF Reports** -- Persists scan history in SQLite and generates downloadable forensic PDF reports via ReportLab.
- **Model-Agnostic Backend** -- Switch between Hugging Face ViT and custom PyTorch CNN backends via environment variables.
- **One-Click Launch** -- `start.bat` opens both backend and frontend in separate terminal windows on Windows.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **ML Framework** | PyTorch, Hugging Face Transformers, facenet-pytorch, pytorch-grad-cam |
| **Backend** | FastAPI, Uvicorn, Pydantic, SQLite, ReportLab |
| **Frontend** | React 18, Vite, Tailwind CSS, Lucide Icons |
| **Testing** | pytest, httpx |
| **Deployment** | Docker, Docker Compose |

---

## Directory Structure

```text
image-deepfake-detection/
├── backend/                      # FastAPI REST API
│   ├── main.py                   # API endpoints, lifespan caching, EXIF/MTCNN pipeline
│   ├── config.py                 # Centralized configuration & environment overrides
│   ├── database.py               # SQLite persistence (data/scans.db)
│   ├── pdf_report.py             # Forensic PDF report generator (ReportLab)
│   ├── schemas.py                # Pydantic response models
│   └── model/
│       ├── inference.py          # HuggingFaceModel & CustomPyTorchModel + Grad-CAM
│       ├── checks.py             # MTCNN face cropping, ELA, EXIF metadata audit
│       └── samples.py            # Synthetic sample portrait generator
├── frontend/                     # React + Vite + Tailwind CSS web app
│   ├── src/
│   │   ├── components/           # UI components (Uploader, VerdictCard, ImageCompare, etc.)
│   │   ├── pages/                # App pages (Overview, Home/Detect, Result, History, AboutUs)
│   │   └── lib/                  # API client, verdict formatting, class config
│   ├── package.json
│   └── vite.config.js
├── src/                          # ML training, evaluation & CLI scripts
│   ├── class_config.py           # Shared class mappings, binary threshold, rationale builder
│   ├── vit_transforms.py         # Shared 224x224 ViT preprocessing transforms
│   ├── vit_utils.py              # Dataset, model resolution, confusion matrix utilities
│   ├── seed.py                   # Deterministic seeding (seed=42)
│   ├── train.py                  # ViT fine-tuning script
│   ├── train_balanced.py         # Balanced ViT fine-tuning with JPEG augmentation
│   ├── evaluate.py               # Batch test-set evaluation script
│   ├── predict.py                # Single-image CLI prediction tool
│   ├── test_sample_1000.py       # Dedicated evaluation on data/sample_1000
│   ├── preprocessing/            # Face detection, MTCNN cropping, frequency transforms
│   ├── features/                 # Spatial, frequency, and handcrafted forensic encoders
│   ├── models/                   # Fusion architecture & baseline models
│   ├── training/                 # Dataset loader, training loop, evaluation metrics
│   ├── inference/                # Standalone predictor module
│   └── visualization/            # Visualization utilities
├── tests/                        # Unit, integration, and benchmark tests
│   ├── test_preprocessing.py
│   ├── test_handcrafted_baseline.py
│   ├── test_encoders_caching.py
│   ├── test_api_predictor.py
│   ├── test_backend_integration.py
│   ├── benchmark_web_images.py   # Web portrait benchmark (real & deepfake)
│   ├── web_benchmark/            # 10 real + 10 fake benchmark images
│   └── web_eval_200/             # 200-image web evaluation set
├── scripts/                      # Utility scripts
│   ├── download_model.py         # Manual model download from Hugging Face
│   ├── make_sample.py            # Build balanced train/valid/test sample from Kaggle data
│   ├── verify_data.py            # SHA256 verification against manifest
│   ├── reproduce_check.py        # Automated reproducibility verification
│   └── generate_reference_results.py
├── demo_images/                  # 10 real + 10 fake sample images with expected predictions
├── reference_results/            # Reference predictions & manifest for reproducibility
├── configs/                      # YAML hyperparameter configurations
│   └── default.yaml
├── notebooks/                    # Exploratory research notebooks
│   └── train_colab.ipynb
├── docs/                         # Guides & ethical data collection protocol
│   └── collect_own_data.md
├── experiments/                  # Evaluation experiments and analysis scripts
│   └── phone_eval/
├── models/                       # Model weights directory (gitignored)
├── data/                         # Datasets directory (gitignored)
├── .env.example                  # Environment variables template
├── requirements.txt              # Python dependencies (pinned versions)
├── Dockerfile                    # Backend Docker image
├── docker-compose.yml            # Full-stack Docker Compose config
├── start.bat                     # Windows one-click launcher
├── setup.bat / setup.sh          # Automated environment setup scripts
├── run.bat / run.sh              # Automated run scripts
├── REPRODUCE.md                  # Step-by-step reproducibility guide
└── .gitignore
```

---

## Prerequisites

| Requirement | Version |
|---|---|
| **Python** | 3.10, 3.11, 3.12, or 3.13 |
| **Node.js** | 18+ |
| **npm** | Included with Node.js |
| **Git** | Any recent version |
| **Disk Space** | ~5 GB free (more for the full Kaggle dataset) |
| **RAM** | 8 GB minimum |
| **GPU** | Not required (CPU is sufficient for inference; GPU useful for training) |

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/diyapandey-1623/image-deepfake-detection1.git
cd image-deepfake-detection1
```

### 2. Create Virtual Environment & Install Python Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 4. Configure Environment Variables

```powershell
# Windows
Copy-Item .env.example .env
```
```bash
# macOS / Linux
cp .env.example .env
```

The default configuration automatically downloads and caches the ViT model from Hugging Face Hub on first startup. Edit `.env` to customize the model backend, device, or upload limits.

---

## Running the Application

### Option A: One-Click Launch (Windows)

Double-click `start.bat` or run it from PowerShell. It opens two separate terminal windows for live backend and frontend logs.

### Option B: Run Manually in Two Terminals

**Terminal 1 -- FastAPI Backend:**
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 -- React Frontend:**
```powershell
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

### Access Points

| Service | URL |
|---|---|
| **Web Interface** | [http://127.0.0.1:5173](http://127.0.0.1:5173) |
| **API Swagger Docs** | [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) |
| **Health Check** | [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health) |

---

## Model Evaluation & CLI Tools

### Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Web Benchmark (Real & Deepfake Portraits)

```powershell
.\.venv\Scripts\python.exe tests\benchmark_web_images.py
```

### Single-Image CLI Prediction

```powershell
.\.venv\Scripts\python.exe src\predict.py path\to\face_photo.jpg
```

### Evaluate on Test Set

```powershell
.\.venv\Scripts\python.exe src\evaluate.py --test_dir data\small\test --output_dir outputs
```

### Fine-Tune on Your Own Dataset

Download the [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) dataset into `data/real_vs_fake/`, then run:

```powershell
.\.venv\Scripts\python.exe src\train.py --data_dir data\real_vs_fake --output_dir models\best_model_vit --epochs 5 --batch_size 16 --lr 2e-5
```

---

## Model-Agnostic Swapping

Switch the active backend model using environment variables:

**Hugging Face Vision Transformer (default):**
```powershell
$env:MODEL_BACKEND="huggingface"
$env:MODEL_ID="dima806/deepfake_vs_real_image_detection"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
```

**Custom PyTorch CNN (EfficientNet-B0):**
```powershell
$env:MODEL_BACKEND="custom_pytorch"
$env:CUSTOM_ARCHITECTURE="efficientnet_b0"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
```

---

## Docker Deployment

Run the full stack without installing Python or Node.js:

```bash
docker compose up
```

This starts the FastAPI backend on port 8000 and the React frontend on port 5173.

---

## Reproducibility

See [REPRODUCE.md](REPRODUCE.md) for a complete step-by-step guide to reproduce evaluation results, including:

- Deterministic seeding (seed=42)
- Pinned package versions
- Dataset verification via SHA256 manifests
- Automated reproducibility check script

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/analyze` | Upload an image for deepfake analysis |
| `GET` | `/api/health` | Backend health check and model status |
| `GET` | `/api/history` | Retrieve scan history |
| `GET` | `/api/report/{id}/pdf` | Download forensic PDF report |
| `GET` | `/api/sample/{kind}` | Get a sample real or fake image |

---

## Limitations

1. **Probabilistic Output** -- All predictions are probability estimates (P_fake between 0.0 and 1.0). They should be interpreted alongside ELA and metadata checks, not used as sole evidence.
2. **Social Media Compression** -- Heavy re-compression softens high-frequency forensic artifacts and can reduce detection accuracy.
3. **Unseen Generators** -- Models trained on older GANs or early diffusion architectures may show degraded confidence on images from newer generators.
4. **Face-Centric** -- The detector is optimized for face images. Non-face images (landscapes, objects) are not supported.

---

## Author

**Diya Pandey** -- [github.com/diyapandey-1623](https://github.com/diyapandey-1623)
