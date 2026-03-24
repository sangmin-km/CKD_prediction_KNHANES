# CKD Prediction System
Machine Learning-based web application for Chronic Kidney Disease (CKD) risk prediction using XGBoost and SHAP explainability.

## Quick Start

### 1. Clone Repository
```bash
git clone https://github.com/bmil-jnu/CKD_prediction_KNHANES.git
cd CKD_prediction_KNHANES
```

### 2. Navigate to Flask Directory
```bash
cd flask
```

### 3. Create Virtual Environment
```bash
python3 -m venv ckd_env
```

### 4. Activate Virtual Environment
```bash
source ckd_env/bin/activate
```

### 5. Install Dependencies
```bash
pip install -r requirements.txt
```

### 6. Run Application
```bash
python app.py                # Development mode
nohup python app.py &        # Background mode
```

### 7. Access Web App
[[http://168.131.30.67:8089/](http://168.131.30.57:8089/)](http://168.131.30.67:8089)

## Models
- **Nutrition Model**: Predicts CKD risk from nutritional intake data
- **Lab Test Model**: Predicts CKD risk from clinical laboratory test results

## Deactivate Environment
```bash
deactivate
```

## Stop Background Process
```bash
ps aux | grep app.py
kill <PID>
```
