from flask import Flask, request, render_template, jsonify, send_file
import os
import logging
import json
from datetime import datetime
from utils.model_utils import validate_ckd_input
import numpy as np
import pandas as pd
import shap
from xgboost import Booster, DMatrix
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)

# Global variables for models
nutrition_model = None
lab_model = None
nutrition_schema = None
lab_schema = None
nutrition_bg = None
lab_bg = None
nutrition_scores = None
lab_scores = None
lab_feature_percentiles = None


def load_booster(path_json: str) -> Booster:
    bst = Booster()
    bst.load_model(path_json)
    return bst

def load_schema(path_json: str):
    with open(path_json, "r", encoding="utf-8") as f:
        return json.load(f)

def load_background(artifacts_dir: str, cols: list, is_lab=False) -> pd.DataFrame:
    prefix = "shap_background_lab" if is_lab else "shap_background"
    pq = os.path.join(artifacts_dir, f"{prefix}.parquet")
    pk = os.path.join(artifacts_dir, f"{prefix}.pkl")
    if os.path.isfile(pq):
        bg = pd.read_parquet(pq).astype(float)
    elif os.path.isfile(pk):
        bg = pd.read_pickle(pk).astype(float)
    else:
        raise FileNotFoundError(f"No SHAP background found in {artifacts_dir}")
    return bg.reindex(columns=cols, fill_value=0)

def load_train_scores(artifacts_dir: str, is_lab=False):
    prefix = "train_scores_sorted_lab" if is_lab else "train_scores_sorted"
    npy = os.path.join(artifacts_dir, f"{prefix}.npy")
    return np.load(npy) if os.path.isfile(npy) else None

def get_age_group(age):
    if age < 30:
        return "under_30"
    elif 30 <= age < 40:
        return "30-39"
    elif 40 <= age < 50:
        return "40-49"
    elif 50 <= age < 60:
        return "50-59"
    elif 60 <= age < 70:
        return "60-69"
    else:
        return "70_plus"

def get_age_group_display_name(age_group):
    mapping = {
        "under_30": "their twenties ",
        "30-39": "their thirties",
        "40-49": "their forties",
        "50-59": "their fifties",
        "60-69": "their sixties",
        "70_plus": "their seventies"
    }
    return mapping.get(age_group, age_group)

def compute_top_percent_and_decile_by_age(scores_sorted: np.ndarray, p: float, age: float, artifacts_dir: str, is_lab=False):
    n = len(scores_sorted)
    if n == 0:
        return None, None, None, None
    
    idx = np.searchsorted(scores_sorted, p, side="right")
    top_percent_overall = 100.0 * (n - idx) / n
    
    age_group = get_age_group(age)
    prefix = "train_scores_lab" if is_lab else "train_scores"
    age_group_file = os.path.join(artifacts_dir, f"{prefix}_{age_group}.npy")
    
    top_percent_age_group = None
    age_group_name = None
    
    if os.path.exists(age_group_file):
        age_scores = np.load(age_group_file)
        n_age = len(age_scores)
        if n_age > 0:
            idx_age = np.searchsorted(age_scores, p, side="right")
            top_percent_age_group = 100.0 * (n_age - idx_age) / n_age
            age_group_name = get_age_group_display_name(age_group)

    q = np.quantile(scores_sorted, np.linspace(0.1, 0.9, 9))
    num_less = int((p > q).sum())
    decile_from_low = num_less + 1
    decile_high = 11 - decile_from_low
    
    return float(top_percent_overall), int(decile_high), float(top_percent_age_group) if top_percent_age_group else None, age_group_name

def load_feature_percentiles_by_age(artifacts_dir: str, is_lab=False):
    if is_lab:
        path = os.path.join(artifacts_dir, 'feature_percentiles_by_age.json')
    else:
        return None
    
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

def calculate_feature_percentile(feature_name, value, age, feature_percentiles):
    if not feature_percentiles or feature_name not in feature_percentiles:
        return None
    
    age_group = get_age_group(age)
    feature_data = feature_percentiles[feature_name]
    
    if age_group not in feature_data:
        return None
    
    scores = np.array(feature_data[age_group])
    if len(scores) == 0:
        return None
    
    idx = np.searchsorted(scores, value, side="right")
    percentile = 100.0 * (len(scores) - idx) / len(scores)
    
    return {
        'percentile': float(percentile),
        'age_group_display': get_age_group_display_name(age_group)
    }

def compute_top_percent_and_decile(scores_sorted: np.ndarray, p: float):
    n = len(scores_sorted)
    if n == 0: return None, None
    idx = np.searchsorted(scores_sorted, p, side="right")
    top_percent = 100.0 * (n - idx) / n
    q = np.quantile(scores_sorted, np.linspace(0.1, 0.9, 9))
    num_less = int((p > q).sum())
    decile_from_low = num_less + 1
    decile_high = 11 - decile_from_low
    return float(top_percent), int(decile_high)

def plot_instance_shap_bar(bst: Booster, X1: pd.DataFrame, bg: pd.DataFrame, out_png: str, topk=10):
    expl = shap.TreeExplainer(bst, data=bg, feature_perturbation="interventional", model_output="probability")
    sv = expl(X1)
    vals = np.abs(sv.values[0])
    idx = np.argsort(vals)[::-1][:topk]
    names = np.array(X1.columns)[idx]
    contrib = sv.values[0][idx]

    plt.figure(figsize=(8,5))
    colors = ["#d62728" if v>0 else "#1f77b4" for v in contrib]
    plt.barh(range(len(contrib)), contrib[::-1], color=colors[::-1])
    plt.yticks(range(len(contrib)), names[::-1], fontsize=9)
    plt.xlabel("SHAP value (impact on probability)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

    with open(out_png.replace(".png",".txt"), "w", encoding="utf-8") as f:
        f.write("rank\tfeature\tshap_value\n")
        for r,(n,v) in enumerate(zip(names, contrib), start=1):
            f.write(f"{r}\t{n}\t{v:.6f}\n")

def plot_corr_heatmap(bg: pd.DataFrame, features: list, out_png: str):
    use = [c for c in features if c in bg.columns]
    if len(use) == 0:
        plt.figure(figsize=(4,3))
        plt.text(0.5, 0.5, "No common columns in Top-10 features.", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
        return
    M = np.corrcoef(bg[use].values.T)
    plt.figure(figsize=(6,5))
    vmin, vmax = np.nanmin(M), np.nanmax(M)
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    im = plt.imshow(M, cmap="coolwarm", norm=norm)
    plt.xticks(range(len(use)), use, rotation=90, fontsize=8)
    plt.yticks(range(len(use)), use, fontsize=8)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title("Correlation heatmap (Top-10 SHAP features)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()

def load_all_models():
    global nutrition_model, lab_model, nutrition_schema, lab_schema
    global nutrition_bg, lab_bg, nutrition_scores, lab_scores
    global lab_feature_percentiles
    
    try:
        # Nutrition model
        nutrition_model = load_booster('artifacts/xgb_model.json')
        nutrition_schema = load_schema('artifacts/feature_schema.json')
        cols_nutrition = nutrition_schema["columns_final_after_ohe"]
        nutrition_bg = load_background('artifacts', cols_nutrition, is_lab=False)
        nutrition_scores = load_train_scores('artifacts', is_lab=False)
        
        # Lab model
        lab_model = load_booster('artifacts_lab/xgb_model_lab.json')
        lab_schema = load_schema('artifacts_lab/feature_schema_lab.json')
        cols_lab = lab_schema["columns_final_after_ohe"]
        lab_bg = load_background('artifacts_lab', cols_lab, is_lab=True)
        lab_scores = load_train_scores('artifacts_lab', is_lab=True)
        lab_feature_percentiles = load_feature_percentiles_by_age('artifacts_lab', is_lab=True)
        
        app.logger.info("? All models loaded successfully into memory")
    except Exception as e:
        app.logger.error(f"? Model loading error: {str(e)}")
        raise

# Load models on startup
load_all_models()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/nutrition')
def nutrition_model_page():
    return render_template('nutrition_model.html')

@app.route('/lab')
def lab_model_page():
    return render_template('lab_model.html')

@app.route('/predict/nutrition', methods=['POST'])
def predict_nutrition():
    try:
        data = request.get_json() if request.content_type == 'application/json' else request.form.to_dict()
        
        is_valid, error_msg = validate_ckd_input(data)
        if not is_valid:
            return jsonify({'error': error_msg, 'success': False}), 400
        
        # Prepare dataframe
        cols = nutrition_schema["columns_final_after_ohe"]
        df = pd.DataFrame([data]).reindex(columns=cols, fill_value=0)
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        
        # Predict
        dm = DMatrix(df, feature_names=list(df.columns))
        p = float(nutrition_model.predict(dm)[0])
        thr = float(nutrition_schema.get("threshold", 0.5))
        label = int(p >= thr)
        
        patient_age = float(data.get('Age', 50))  
        
        # Percentile/decile 
        top_percent_overall = decile_high = top_percent_age_group = age_group_name = None
        if nutrition_scores is not None:
            top_percent_overall, decile_high, top_percent_age_group, age_group_name = \
                compute_top_percent_and_decile_by_age(nutrition_scores, p, patient_age, 'artifacts', is_lab=False)
        
        # Save prediction
        os.makedirs('outputs', exist_ok=True)
        with open('outputs/prediction.json', 'w') as f:
            json.dump({
                "prob_ckd": p,
                "label": label,
                "threshold": thr,
                "top_percent_train": top_percent_overall,
                "decile_train_high_risk": decile_high,
                "top_percent_age_group": top_percent_age_group,
                "age_group": age_group_name
            }, f, indent=2)
        
        # SHAP plots 
        plot_instance_shap_bar(nutrition_model, df, nutrition_bg, 'outputs/shap_instance_bar.png', topk=10)
        
        expl = shap.TreeExplainer(nutrition_model, data=nutrition_bg, feature_perturbation="interventional", model_output="probability")
        sv = expl(df)
        idx = np.argsort(np.abs(sv.values[0]))[::-1][:10]
        top_names = np.array(cols)[idx].tolist()
        plot_corr_heatmap(nutrition_bg, top_names, 'outputs/top10_corr_heatmap.png')
        
        # Read SHAP text
        shap_text = ""
        if os.path.exists('outputs/shap_instance_bar.txt'):
            with open('outputs/shap_instance_bar.txt', 'r') as f:
                shap_text = f.read()
        
        # Images
        available_images = {}
        for key, path in {'shap_bar': 'outputs/shap_instance_bar.png', 'correlation_heatmap': 'outputs/top10_corr_heatmap.png'}.items():
            if os.path.exists(path):
                available_images[key] = f'/outputs/nutrition/{os.path.basename(path)}'
        
        return jsonify({
            'success': True,
            'prediction': {
                'ckd_probability': p,
                'non_ckd_probability': 1 - p,
                'prediction_label': label,
                'threshold': thr,
                'top_percent_train': top_percent_overall,
                'decile_train_high_risk': decile_high,
                'top_percent_age_group': top_percent_age_group,
                'age_group': age_group_name
            },
            'shap_explanation': shap_text,
            'images': available_images,
            'input_data': data
        })
        
    except Exception as e:
        app.logger.error(f"Nutrition prediction error: {str(e)}")
        return jsonify({'error': f'Prediction error: {str(e)}', 'success': False}), 400

@app.route('/predict/lab', methods=['POST'])
def predict_lab():
    try:
        data = request.get_json() if request.content_type == 'application/json' else request.form.to_dict()
        
        # Prepare dataframe
        cols = lab_schema["columns_final_after_ohe"]
        df = pd.DataFrame([data]).reindex(columns=cols, fill_value=0)
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        
        # Predict
        dm = DMatrix(df, feature_names=list(df.columns))
        p = float(lab_model.predict(dm)[0])
        thr = float(lab_schema.get("threshold", 0.5))
        label = int(p >= thr)
        
        patient_age = float(data.get('Age', 50))
        
        top_percent_overall = decile_high = top_percent_age_group = age_group_name = None
        if lab_scores is not None:
            top_percent_overall, decile_high, top_percent_age_group, age_group_name = \
                compute_top_percent_and_decile_by_age(lab_scores, p, patient_age, 'artifacts_lab', is_lab=True)

        feature_percentiles_result = {}
        if lab_feature_percentiles:
            for feature_name, feature_value in data.items():
                if feature_name in lab_feature_percentiles:
                    try:
                        val = float(feature_value)
                        perc_info = calculate_feature_percentile(
                            feature_name, val, patient_age, lab_feature_percentiles
                        )
                        if perc_info:
                            feature_percentiles_result[feature_name] = perc_info
                    except (ValueError, TypeError):
                        continue
        
        # Save prediction
        os.makedirs('outputs_lab', exist_ok=True)
        with open('outputs_lab/prediction.json', 'w') as f:
            json.dump({
                "prob_ckd": p,
                "label": label,
                "threshold": thr,
                "top_percent_train": top_percent_overall,
                "decile_train_high_risk": decile_high,
                "top_percent_age_group": top_percent_age_group,
                "age_group": age_group_name
            }, f, indent=2)
        
        # SHAP plots
        plot_instance_shap_bar(lab_model, df, lab_bg, 'outputs_lab/shap_instance_bar.png', topk=10)
        
        expl = shap.TreeExplainer(lab_model, data=lab_bg, feature_perturbation="interventional", model_output="probability")
        sv = expl(df)
        idx = np.argsort(np.abs(sv.values[0]))[::-1][:10]
        top_names = np.array(cols)[idx].tolist()
        plot_corr_heatmap(lab_bg, top_names, 'outputs_lab/top10_corr_heatmap.png')
        
        # Read SHAP text
        shap_text = ""
        if os.path.exists('outputs_lab/shap_instance_bar.txt'):
            with open('outputs_lab/shap_instance_bar.txt', 'r') as f:
                shap_text = f.read()
        
        # Images
        available_images = {}
        for key, path in {'shap_bar': 'outputs_lab/shap_instance_bar.png', 'correlation_heatmap': 'outputs_lab/top10_corr_heatmap.png'}.items():
            if os.path.exists(path):
                available_images[key] = f'/outputs/lab/{os.path.basename(path)}'
        
        return jsonify({
            'success': True,
            'prediction': {
                'ckd_probability': p,
                'non_ckd_probability': 1 - p,
                'prediction_label': label,
                'threshold': thr,
                'top_percent_train': top_percent_overall,
                'decile_train_high_risk': decile_high,
                'top_percent_age_group': top_percent_age_group,
                'age_group': age_group_name
            },
            'shap_explanation': shap_text,
            'images': available_images,
            'input_data': data,
            'feature_percentiles': feature_percentiles_result
        })
        
    except Exception as e:
        app.logger.error(f"Lab prediction error: {str(e)}")
        return jsonify({'error': f'Lab prediction error: {str(e)}', 'success': False}), 400

@app.route('/outputs/nutrition/<filename>')
def serve_nutrition_output(filename):
    try:
        return send_file(f'outputs/{filename}')
    except:
        return "File not found", 404

@app.route('/outputs/lab/<filename>')
def serve_lab_output(filename):
    try:
        return send_file(f'outputs_lab/{filename}')
    except:
        return "File not found", 404

@app.route('/quartiles')
def get_quartiles():
    """Return quartile values for nutrition fields"""
    try:
        quartiles_path = 'artifacts/CKD_SMART_quartile_file.json'
        if os.path.exists(quartiles_path):
            with open(quartiles_path, 'r', encoding='utf-8') as f:
                return jsonify(json.load(f))
        
        return jsonify({})
    
    except Exception as e:
        app.logger.error(f"Quartiles error: {str(e)}")
        return jsonify({})
        
        if nutrition_bg is not None:
            quartiles = {}
            for col in nutrition_bg.columns:
                q1 = float(nutrition_bg[col].quantile(0.25))
                q2 = float(nutrition_bg[col].quantile(0.50))
                q3 = float(nutrition_bg[col].quantile(0.75))
                quartiles[col] = {"Q1": q1, "Q2": q2, "Q3": q3}
            return jsonify(quartiles)
        
        return jsonify({})
    except Exception as e:
        app.logger.error(f"Quartiles error: {str(e)}")
        return jsonify({})

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'healthy',
        'nutrition_model': nutrition_model is not None,
        'lab_model': lab_model is not None,
        'version': '3.0.0 - In-Memory Models'
    })

if __name__ == '__main__':
    import os
    host = os.getenv('FLASK_HOST', '0.0.0.0')
    port = int(os.getenv('FLASK_PORT', 8089))
    debug = True
    app.run(debug=debug, host=host, port=port)