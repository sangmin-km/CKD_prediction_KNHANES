# -*- coding: utf-8 -*-

import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

import shap
from xgboost import Booster, DMatrix

OUT_DIR = "outputs_lab"

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def load_booster(path_json: str) -> Booster:
    bst = Booster()
    bst.load_model(path_json)
    return bst

def load_schema(path_json: str):
    with open(path_json, "r", encoding="utf-8") as f:
        return json.load(f)

def to_dataframe_from_input(input_json_path: str, cols: list) -> pd.DataFrame:
    raw = json.load(open(input_json_path, "r", encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("input JSON must be a dict of {feature_name: value}")
    df = pd.DataFrame([raw])
    df = df.reindex(columns=cols, fill_value=0)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df

def predict_proba_booster(bst: Booster, X_df: pd.DataFrame) -> float:
    dm = DMatrix(X_df, feature_names=list(X_df.columns))
    p = float(bst.predict(dm)[0])
    return p

def load_background(artifacts_dir: str, cols: list) -> pd.DataFrame:
    pq = os.path.join(artifacts_dir, "shap_background_lab.parquet")
    pk = os.path.join(artifacts_dir, "shap_background_lab.pkl")
    if os.path.isfile(pq):
        bg = pd.read_parquet(pq).astype(float)
    elif os.path.isfile(pk):
        bg = pd.read_pickle(pk).astype(float)
    else:
        raise FileNotFoundError("No SHAP background found (expected shap_background.parquet or .pkl).")
    return bg.reindex(columns=cols, fill_value=0)

# ---------- Percentile/decile utilities ----------
def load_train_scores(artifacts_dir: str):
    npy = os.path.join(artifacts_dir, "train_scores_sorted_lab.npy")
    return np.load(npy) if os.path.isfile(npy) else None

def compute_top_percent_and_decile(scores_sorted: np.ndarray, p: float):
    n = len(scores_sorted)
    if n == 0: return None, None
    idx = np.searchsorted(scores_sorted, p, side="right")  # count of <= p
    top_percent = 100.0 * (n - idx) / n
    # decile edges
    q = np.quantile(scores_sorted, np.linspace(0.1, 0.9, 9))
    # number of quantiles strictly less than p
    num_less = int((p > q).sum())
    decile_from_low = num_less + 1  # 1..10 (1 lowest)
    decile_high = 11 - decile_from_low
    return float(top_percent), int(decile_high)

def plot_train_score_distribution(scores_sorted: np.ndarray, p: float, out_png: str):
    plt.figure(figsize=(8,5))
    plt.hist(scores_sorted, bins=50)
    q = np.quantile(scores_sorted, np.linspace(0.1, 0.9, 9))
    for v in q:
        plt.axvline(v, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
    plt.axvline(p, color="red", linewidth=2, label=f"Patient p={p:.3f}")
    plt.xlabel("Predicted probability")
    plt.ylabel("Count")
    plt.title("Train score distribution with decile cuts")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150); plt.close()
    print(f"[+] Saved PNG: {out_png}")

# ---------- Plots ----------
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
    plt.savefig(out_png, dpi=150); plt.close()
    print(f"[+] Saved PNG: {out_png}")

    # Save Top-10 text too
    with open(out_png.replace(".png",".txt"), "w", encoding="utf-8") as f:
        f.write("rank\tfeature\tshap_value\n")
        for r,(n,v) in enumerate(zip(names, contrib), start=1):
            f.write(f"{r}\t{n}\t{v:.6f}\n")

def plot_pfi_bar(bst: Booster, X: pd.DataFrame, y: pd.Series, out_png: str, repeats=10):
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score

    class _Wrap:
        def __init__(self, booster): self.bst = booster
        def predict_proba(self, X_):
            dm = DMatrix(X_, feature_names=X_.columns)
            p = self.bst.predict(dm)
            return np.vstack([1-p, p]).T

    def ap_scorer(est, X_, y_):
        proba = est.predict_proba(X_)[:,1]
        return average_precision_score(y_, proba)

    wrap = _Wrap(bst)
    pi = permutation_importance(wrap, X, y, scoring=ap_scorer, n_repeats=repeats, random_state=42)
    idx = np.argsort(pi.importances_mean)[::-1][:20]

    plt.figure(figsize=(8,6))
    plt.barh(range(len(idx)), pi.importances_mean[idx][::-1])
    plt.yticks(range(len(idx)), np.array(X.columns)[idx][::-1], fontsize=9)
    plt.xlabel("Permutation Importance (AP drop)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150); plt.close()
    print(f"[+] Saved PNG: {out_png}")

def plot_corr_heatmap(bg: pd.DataFrame, features: list, out_png: str):
    use = [c for c in features if c in bg.columns]
    if len(use) == 0:
        plt.figure(figsize=(4,3))
        plt.text(0.5, 0.5, "No common columns in Top-10 features.", ha="center", va="center")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_png, dpi=150); plt.close()
        print(f"[+] Saved PNG: {out_png}")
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
    plt.savefig(out_png, dpi=150); plt.close()
    print(f"[+] Saved PNG: {out_png}")

def main(args):
    ensure_dir(OUT_DIR)
    # 1) Load artifacts
    bst = load_booster(os.path.join(args.artifacts, "xgb_model_lab.json"))
    schema = load_schema(os.path.join(args.artifacts, "feature_schema_lab.json"))
    cols = schema["columns_final_after_ohe"]
    thr = float(schema.get("threshold", 0.5))

    # Background
    bg = load_background(args.artifacts, cols)

    # 2) Input ?†’ Prediction
    X1 = to_dataframe_from_input(args.input_json, cols)
    p = predict_proba_booster(bst, X1)
    label = int(p >= thr)

    # 2-1) Percentile/decile vs train
    scores_sorted = load_train_scores(args.artifacts)
    top_percent = decile_high = None
    if scores_sorted is not None:
        top_percent, decile_high = compute_top_percent_and_decile(scores_sorted, p)
        # Train distribution PNG
        plot_train_score_distribution(scores_sorted, p, os.path.join(OUT_DIR, "train_score_distribution.png"))
    else:
        print("[!] train_scores_sorted.npy not found; skipping percentile/decile.")

    # Save prediction.json (augmented)
    with open(os.path.join(OUT_DIR, "prediction.json"), "w", encoding="utf-8") as f:
        json.dump({
            "prob_ckd": p,
            "label": label,
            "threshold": thr,
            "top_percent_train": top_percent,
            "decile_train_high_risk": decile_high
        }, f, ensure_ascii=False, indent=2)
    print("[+] Saved JSON: outputs_lab/prediction.json")
    print(f"prob_ckd={p:.4f}, label={label} (thr={thr})")

    # 3) SHAP + Top-10 correlation heatmap
    plot_instance_shap_bar(bst, X1, bg, os.path.join(OUT_DIR, "shap_instance_bar.png"), topk=args.topk)

    expl = shap.TreeExplainer(bst, data=bg, feature_perturbation="interventional", model_output="probability")
    sv = expl(X1)
    idx = np.argsort(np.abs(sv.values[0]))[::-1][:args.topk]
    top_names = np.array(cols)[idx].tolist()
    plot_corr_heatmap(bg, top_names, os.path.join(OUT_DIR, "top10_corr_heatmap.png"))

    # 4) Optional PFI
    if args.val_csv:
        import data_preprocessing as dp
        drop_cols = getattr(dp, "DROP_COLS_DEFAULT", None)
        ohe_cols  = getattr(dp, "OHE_COLS_DEFAULT", None)
        X_tr_raw, X_va_raw, y_tr, y_va = dp.load_knhanes(args.val_csv, target_col=args.target, drop_cols=drop_cols, ohe_cols=ohe_cols)
        if "WT_TOT" in X_va_raw.columns:
            X_va_raw = X_va_raw.drop(columns=["WT_TOT"])
        X_val = X_va_raw.astype(float).reindex(columns=cols, fill_value=0)
        plot_pfi_bar(bst, X_val, y_va, os.path.join(OUT_DIR, "pfi_bar.png"), repeats=10)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts_lab", help="Folder created by train_and_save.py")
    ap.add_argument("--input-json", required=True, help="Single input JSON for prediction (final OHE columns)")
    ap.add_argument("--val-csv", default=None, help="CSV for PFI calculation (optional; KNHANES full CSV path)")
    ap.add_argument("--target", default="CKD_PATIENT")
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()
    main(args)
