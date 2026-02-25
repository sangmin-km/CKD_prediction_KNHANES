# CKD Prediction System

Machine Learning-based web application for Chronic Kidney Disease (CKD) prediction.

## Quick Start

### 1. Navigate to Flask Directory
cd flask

### 2. Create Virtual Environment
python3 -m venv ckd_env

### 3. Activate Virtual Environment
source ckd_env/bin/activate 

### 4. Install Dependencies
pip install -r requirements.txt

### 5. Run Application
python app.py                # Development mode
nohup python app.py &        # Background mode

### 6. Access Web App
```
[http://localhost:5000](http://168.131.30.67:8089/)
```

## Models

- **Nutrition Model**: Predicts CKD risk from nutritional intake data
- **Lab Test Model**: Predicts CKD risk from clinical lab test data

## Deactivate Environment
deactivate


## Stop Background Process
ps aux | grep app.py
kill <PID>

