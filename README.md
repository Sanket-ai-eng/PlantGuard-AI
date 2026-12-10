# PlantGuard AI — Plant Disease and Stress Detection

## Overview

PlantGuard AI is a machine learning and deep learning project designed to identify plant leaf diseases and assess plant stress conditions. It combines image-based disease classification with structured plant and environmental inputs to provide useful results and plant-care recommendations.

The project aims to support early identification of potential plant health problems and help users make informed plant-care decisions.

**Note:** Predictions are estimates for educational and research purposes. They should not be treated as guaranteed diagnoses.

## Features

- **Plant Disease Detection:** Upload a leaf image to predict its disease class.
- **Deep Learning Model:** Uses an EfficientNet-B0-based image classification model.
- **Plant Stress Analysis:** Evaluates structured plant and environmental parameters using a trained machine learning model.
- **Severity Assessment:** Estimates the severity of plant stress.
- **Impact Analysis:** Provides an indication of the potential impact of stress.
- **Quality Score:** Displays a model-generated plant stress quality score.
- **Duration Estimation:** Estimates an optimal stress duration based on the trained model.
- **Questionnaire-Based Prediction:** Allows users to submit guided inputs without uploading an image.
- **Plant Care Recommendations:** Provides practical suggestions for watering, lighting, leaf inspection, and fertilizer management.
- **Professional Web Interface:** Uses React and Vite for the frontend.
- **REST API:** Uses FastAPI to connect the frontend with the prediction models.

## Technology Stack

### Frontend

- React
- Vite
- JavaScript
- HTML
- CSS

### Backend

- Python
- FastAPI
- Uvicorn

### Machine Learning and Deep Learning

- TensorFlow / Keras
- EfficientNet-B0
- Multilayer Perceptron (MLP)
- Scikit-learn
- NumPy
- Pandas
- Joblib

## Project Structure

```text
plant_stress_project/
│
├── backend/
│   ├── main.py
│   ├── model.py
│   ├── feature_mapper.py
│   ├── questionnaire_routes.py
│   └── weather.py
│
├── data/
│   └── plant stress dataset files
│
├── models/
│   ├── plant_disease_model.keras
│   ├── stress_model.keras
│   ├── disease_labels.txt
│   └── scaler files
│
├── training/
│   ├── train.py
│   ├── train_disease.py
│   └── generate_synthetic_data.py
│
├── frontend
│   ├── package.json
│   ├── vite.config.js
│   ├── index.html
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       └── styles.css
│
├── requirements.txt
├── .gitignore
├── .env.example
├── Dockerfile
└── README.md
```

*Note: The exact model and dataset filenames may vary depending on your local configuration. Keep the filenames expected by your backend.*

## Installation and Setup

### Prerequisites

Install the following software before running the project:

- Python compatible with the dependencies in `requirements.txt`
- Node.js LTS and npm
- Visual Studio Code (recommended)

### Step 1: Start the Backend

Open PowerShell and navigate to the project directory:

```powershell
cd D:\Users\Sanket\SDownload\PlantGuard_AI_Project\plant_stress_project
```

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Start the FastAPI server:

```powershell
uvicorn backend.main:app --reload
```

The backend should run at:

`http://127.0.0.1:8000`

To access the interactive API documentation, open:

`http://127.0.0.1:8000/docs`

Keep this terminal open while using the application.

### Step 2: Start the Frontend

Open a second PowerShell terminal and navigate to the frontend directory:

```powershell
cd D:\Users\Sanket\SDownload\PlantGuard_AI_Project\plant_stress_project\frontend
```

Install the frontend dependencies:

```powershell
npm install
```

Start the React development server:

```powershell
npm run dev
```

Vite will display a local URL, usually:

`http://localhost:5173/`

Open that URL in your web browser to use PlantGuard AI.

**Important:** Keep both the backend and frontend terminals running while using the application.

## API Endpoints

The application uses the following backend endpoints:

| Method | Endpoint                 | Purpose                                        |
| ------ | ------------------------ | ---------------------------------------------- |
| GET    | `/health`                | Checks backend availability                    |
| POST   | `/predict`               | Predicts plant disease from an uploaded image  |
| POST   | `/questionnaire-predict` | Performs questionnaire-based stress assessment |

Open `http://127.0.0.1:8000/docs` to inspect the API schemas and test the endpoints.

## Model Architecture

### 1. Disease Detection

The disease detection module uses an EfficientNet-B0-based deep learning model to classify plant leaf images into the classes represented in its training data.

The model processes the uploaded image and generates a predicted disease class. Depending on the backend response, the application can also display a confidence score.

### 2. Plant Stress Analysis

The stress analysis module uses a Multilayer Perceptron (MLP) to process structured plant and environmental features.

Depending on the trained model and available outputs, the system can estimate:

- Stress severity
- Stress impact
- Quality score
- Optimal stress duration

The model's feature preprocessing and scaler must match the configuration used during training.

## Dataset

The project uses plant leaf images and structured plant-stress data for model training and evaluation.

The dataset and its labels influence the quality of predictions. Reliable evaluation should use separate training, validation, and test datasets where appropriate.

## Troubleshooting

### Frontend Does Not Open

- Confirm that Node.js and npm are installed.
- Run `npm install` inside `frontend_web`.
- Run `npm run dev`.
- Open the local URL displayed by Vite.

### Backend Is Not Responding

- Activate the Python virtual environment.
- Run `uvicorn backend.main:app --reload`.
- Check the terminal for Python errors.
- Open `http://127.0.0.1:8000/docs`.

### Model or Scaler Is Missing

- Check the `models/` directory.
- Confirm that the filenames match those expected by the backend.
- Ensure that the required model and scaler files were generated during training.

### npm Is Not Recognized

Install Node.js LTS with npm, restart PowerShell, and verify the installation:

```powershell
node -v
npm -v
```

## Future Enhancements

- Improve disease classification accuracy using additional verified training images.
- Evaluate models with suitable classification and regression metrics.
- Improve support for additional plant species and stress conditions.
- Validate care recommendations with agricultural experts.
- Deploy the application to a suitable hosting platform.

## Author

**Sanket Yadav, Asmita Barman, Dikshita Nakade, Dhawal Khelkar**

**Project Name:** PlantGuard AI — Plant Disease and Stress Detection

**Purpose:** Machine learning and deep learning-based plant health assessment.
