
  PROJECT: EEG-BASED ALZHEIMER'S DISEASE DETECTION USING DEEP LEARNING
  PROJECT NUMBER: CSD067
  COURSE: In-House Project


OVERVIEW

This project detects Alzheimer's Disease (AD) from resting-state EEG signals
using Mel Spectrogram images and four deep learning models. The full pipeline
includes EEG preprocessing on Kaggle (GPU), a Flask backend serving trained
PyTorch models, and a React frontend web application.

  - Dataset     : OpenNeuro ds004504 (88 subjects: AD + Cognitively Normal)
  - Preprocessing: MNE (Bandpass + Notch filter + ICA + Re-reference + Z-score)
  - Features    : Mel Spectrogram images (224x224 PNG)
  - Models      : Custom CNN | EfficientNet-B0 | CNN+LSTM | CNN+ResNet50 Hybrid
  - Split       : Subject-level 70:20:10 (no data leakage)
  - Aggregation : Majority voting per subject

FOLDER STRUCTURE (Desktop > CSD067)

CSD067/
|
|-- alzheimer-eeg-detection/          <- Main project folder
|   |
|   |-- backend/
|   |   |-- app.py                    <- Flask API (all 4 model endpoints)
|   |   |-- requirements.txt          <- Python dependencies
|   |   |-- venv/                     <- Python virtual environment (created locally)
|   |   |-- models/                   <- Place .pth files here (downloaded from Kaggle)
|   |       |-- CNNResNetHybrid_best.pth
|   |       |-- CustomCNN_best.pth
|   |       |-- EfficientNetB0_best.pth
|   |       |-- ResNet50_best.pth
|   |
|   |-- frontend/
|   |   |-- package.json
|   |   |-- public/
|   |   |   |-- index.html
|   |   |-- src/
|   |       |-- App.js
|   |       |-- App.css
|   |       |-- index.js
|   |       |-- pages/
|   |           |-- DatasetPage.js      <- Dataset info page
|   |           |-- PredictPage.js      <- Upload & predict page (MAIN)
|   |           |-- MetricsPage.js      <- Confusion matrix + ROC curves
|   |           |-- ComparisonPage.js   <- Bar / Pie / Radar charts
|   |           |-- PipelinePage.js    <- EEG preprocessing pipeline
|   |           |-- ResearchPage.js    <- Research background page
|   |
|   |-- kaggle output/
|   |   |-- spectrograms_all (1)/      <- 3250 generated spectrogram PNG images
|   |   |-- inhouseprojectfinal.ipynb  <- Main Kaggle training notebook
|   |   |-- model_comparison.csv       <- Model metrics comparison
|   |   |-- model_evaluation.png       <- Evaluation chart
|   |   |-- training_history.png       <- Loss/accuracy training curves
|   |   |-- dataset_cache.pkl          <- Cached preprocessed data
|   |
|   |-- kaggle_notebooks/
|   |   |-- 01_generate_spectrograms.py
|   |   |-- 02_train_export_weights.py
|   |
|   |-- docs/                          <- Documentation files
|   |-- .gitignore
|   
|
|-- *.ova                              <- VM image file

MODEL PERFORMANCE RESULTS (from Kaggle GPU training)

  Model                  | Test Accuracy | Precision | Recall  | F1 Score | AUC-ROC
  -----------------------|---------------|-----------|---------|----------|--------
  CNN + ResNet50 Hybrid  |   90.00%      |  93.19%   |  89.00% |  91.05%  | 0.9665
  Custom CNN             |   88.29%      |  98.77%   |  80.50% |  88.71%  | 0.9791
  ResNet50               |   86.00%      |  98.09%   |  77.00% |  86.27%  | 0.9743
  EfficientNet-B0        |   85.14%      |  97.44%   |  76.00% |  85.39%  | 0.9670

  Best model: CNN + ResNet50 Hybrid (90% accuracy, 0.9665 AUC)
  Training: Kaggle T4 GPU | ~45 minutes total
  Dataset : 65 subjects x 50 images = 3,250 spectrogram images



PREREQUISITES - INSTALL BEFORE STARTING

1. Python 3.10 or higher
   Download: https://www.python.org/downloads/
   During install: CHECK "Add Python to PATH"

2. Node.js 18 or higher
   Download: https://nodejs.org/en/download
   Install the LTS version

3. Git (optional, for GitHub upload)
   Download: https://git-scm.com/downloads

4. The 4 trained model .pth files
   These must be downloaded from Kaggle (see STEP 2 below):
     - CNNResNetHybrid_best.pth
     - CustomCNN_best.pth
     - EfficientNetB0_best.pth
     - ResNet50_best.pth


STEP 1: KAGGLE - TRAINING 

NOTE: Training has already been completed on Kaggle using T4 GPU.
The trained model weights are available in the Kaggle notebook output.
You only need to DOWNLOAD the .pth files from Kaggle (see Step 2).

For reference, the Kaggle notebook used:
  - File    : inhouseprojectfinal.ipynb
  - Dataset : thngdngvn/openneuro-ds004504
  - GPU     : NVIDIA Tesla T4(CUDA)
  - Time    : ~45 minutes
  - Output  : 4 x .pth model weight files + 3250 spectrogram images

Pipeline used in the notebook:
  1. Load .set EEG files using MNE
  2. Apply bandpass filter (0.5-45 Hz)
  3. Apply notch filter (50 Hz)
  4. ICA artifact removal
  5. Re-reference to average
  6. Z-score normalization
  7. Segment into 4-second epochs with 50% overlap
  8. Convert each epoch to 224x224 Mel Spectrogram PNG
  9. Train all 4 models with subject-level split
  10. Save best weights using early stopping

STEP 2: DOWNLOAD MODEL WEIGHTS FROM KAGGLE

1. Go to: https://www.kaggle.com
2. Log in to your Kaggle account
3. Navigate to your notebook: inhouseprojectfinal
4. Click the "Output" tab on the right side
5. Download these 4 files:
     - CNNResNetHybrid_best.pth
     - CustomCNN_best.pth
     - EfficientNetB0_best.pth
     - ResNet50_best.pth
6. Also download: spectrograms_all.zip (for test images)
7. Place the 4 .pth files into:
     Desktop\CSD067\alzheimer-eeg-detection\backend\models\

STEP 3: SET UP THE BACKEND (Flask API)

  Open Command Prompt (cmd) and run the following commands one by one:
  cd Desktop\CSD067\alzheimer-eeg-detection\backend
  python -m venv venv
  venv\Scripts\activate
  pip install -r requirements.txt
After install is complete, start the Flask server:
  python app.py

You should see output like:
  Using device: cpu
   * Running on http://0.0.0.0:5000

STEP 4: SET UP THE FRONTEND 

  Open a NEW Command Prompt window (keep the backend one open) and run:
  cd Desktop\CSD067\alzheimer-eeg-detection\frontend
  npm install
  npm start
 The React app will automatically open in your browser at:
         http://localhost:3000
If it does not open automatically, open your browser manually and go to:
         http://localhost:3000

NOTE: Both the backend (port 5000) AND frontend (port 3000) must be running
simultaneously for the app to work.

STEP 5: USING THE WEB APPLICATION

The web app has 6 pages accessible from the navigation bar:

PAGE 1 - DATASET
  - Overview of the OpenNeuro ds004504 dataset
  - 65 subjects: 29 Cognitively Normal (CN) + 36 Alzheimer's Disease (AD)
  - Shows class distribution chart
  - Data source and citation information

PAGE 2 - PIPELINE
  - Visual walkthrough of the EEG preprocessing pipeline
  - Steps: Load EEG > Bandpass Filter > Notch Filter > ICA > Re-reference >
           Normalize > Segment > Mel Spectrogram > Train Model

PAGE 3 - PREDICT (MAIN FEATURE)
  HOW TO USE:
  1. Select prediction mode:
       - "Single Model"          : choose one of the 4 models
       - "All 4 Models + Vote"  : all models predict, majority vote wins
  2. If single model: pick from dropdown
       (CustomCNN / EfficientNetB0 / ResNet50 / CNNResNetHybrid)
  3. Upload a spectrogram PNG image:
       - Drag and drop, OR click to browse
       - Use images from: spectrograms_all.zip (downloaded from Kaggle)
       - Image must be a 224x224 Mel Spectrogram PNG
  4. Click "Run Prediction"
  5. See result: AD (Alzheimer's Disease) or CN (Cognitively Normal)
     with confidence percentage for each class

  HOW MAJORITY VOTE WORKS:
  - All 4 models each make a prediction (AD or CN)
  - Whichever class receives 2 or more votes is the final prediction
  - This mirrors the subject-level aggregation used in the Kaggle notebook

PAGE 4 - METRICS
  - Confusion matrix for each of the 4 models
  - ROC curves overlaid for all models
  - Per-model table: Accuracy, Precision, Recall, F1, AUC-ROC

PAGE 5 - COMPARISON
  - Bar chart comparing all metrics across models
  - Pie chart of AUC-ROC scores
  - Radar/spider chart (multi-metric comparison)
  - Efficiency trade-offs: accuracy vs parameters vs inference time

PAGE 6 - RESEARCH
  - Background on Alzheimer's Disease and EEG biomarkers
  - Why EEG + Deep Learning for AD detection
  - References and related work

STEP 6: STOPPING THE APPLICATION

To stop the frontend:
  In the frontend terminal window, press CTRL + C
To stop the backend:
  In the backend terminal window, press CTRL + C

QUICK REFERENCE - START THE PROJECT

  Terminal 1 (Backend):
    cd Desktop\CSD067\alzheimer-eeg-detection\backend
    venv\Scripts\activate
    python app.py

  Terminal 2 (Frontend):
    cd Desktop\CSD067\alzheimer-eeg-detection\frontend
    npm start

  Browser: http://localhost:3000

--------------------------------------------------------------------------------
REFERENCES
--------------------------------------------------------------------------------

  Dataset   : OpenNeuro ds004504
              https://openneuro.org/datasets/ds004504

  MNE       : Gramfort et al., MEG and EEG data analysis with MNE-Python
              https://mne.tools/

  PyTorch   : Paszke et al., PyTorch: An Imperative Style Deep Learning Library
              https://pytorch.org/

  EfficientNet: Tan & Le, EfficientNet: Rethinking Model Scaling (2019)
              https://arxiv.org/abs/1905.11946

  ResNet    : He et al., Deep Residual Learning for Image Recognition (2016)
              https://arxiv.org/abs/1512.03385

  timm      : Ross Wightman, PyTorch Image Models
              https://github.com/rwightman/pytorch-image-models

--------------------------------------------------------------------------------
  PROJECT  : CSD067 - EEG-Based Alzheimer's Detection
  PLATFORM : Windows 10 VM
  KAGGLE   : T4 GPU (nvidia Tesla T4) - Training & Spectrogram Generation
  STACK    : Python 3.10 | PyTorch | Flask | React.js | MNE
================================================================================
  AUTHORS: Twinkle Vasudev
	   Vanshika Bhardwaj
	   Vaini Porwal
	   Vaishnavi Singh
	   Shalu Yadav