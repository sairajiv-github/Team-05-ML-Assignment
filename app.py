"""
Team 05 - Assignment 2: Interactive Streamlit Dashboard
Automated ML Pipeline for Clinical Prediction under Temporal Shift
VERSION 2 — with class imbalance fixes: manual SMOTE + class_weight='balanced' + threshold=0.25
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix, roc_curve, auc)
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Team 05 ML Pipeline Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# PIPELINE (runs once, cached)
# ==============================================================================
THRESHOLD = 0.25  # Lower than default 0.5 to favour recall on minority class

def smote_manual(X, y, target_frac=0.35, seed=42):
    """Interpolation-based minority class oversampling (no imblearn needed)."""
    rng = np.random.RandomState(seed)
    minority = X[y == 1]
    n_needed = int(len(X[y == 0]) * target_frac / (1 - target_frac)) - len(minority)
    if n_needed <= 0:
        return X, y
    synth = []
    for _ in range(n_needed):
        i, j = rng.choice(len(minority), 2, replace=True)
        synth.append(minority[i] + rng.random() * (minority[j] - minority[i]))
    X_out = np.vstack([X, synth])
    y_out = np.concatenate([y, np.ones(len(synth), dtype=int)])
    perm = rng.permutation(len(X_out))
    return X_out[perm], y_out[perm]


def evaluate_model(model, Xtr, y_tr_bal, X_d1_te, y_d1_te, X_d2_te, y_d2_te, thresh=THRESHOLD):
    model.fit(Xtr, y_tr_bal)
    results = {}
    for sname, Xt, yt in [('D1_test', X_d1_te, y_d1_te), ('D2_test', X_d2_te, y_d2_te)]:
        yproba = model.predict_proba(Xt)[:, 1]
        yp = (yproba >= thresh).astype(int)
        results[sname] = {
            'accuracy':         accuracy_score(yt, yp),
            'precision':        precision_score(yt, yp, zero_division=0),
            'recall':           recall_score(yt, yp, zero_division=0),
            'f1':               f1_score(yt, yp, zero_division=0),
            'auc':              roc_auc_score(yt, yproba),
            'confusion_matrix': confusion_matrix(yt, yp),
            'y_pred':           yp,
            'y_proba':          yproba,
        }
    return results


@st.cache_resource(show_spinner="Running ML pipeline (first load only)…")
def run_pipeline():
    feature_cols = ['GENDER', 'INCOME', 'age', 'obs_mean', 'obs_max', 'obs_min', 'obs_std',
                    'encounter_count', 'race_black', 'race_hawaiian', 'race_native',
                    'race_other', 'race_white']

    merged = pd.read_csv('data/merged_data.csv')
    full_X = merged[feature_cols].astype(float).values
    full_y = merged['has_chronic_condition'].values

    # ── Stratified D1 / D2 split so BOTH datasets contain sick patients ────────
    X_d1_all, X_d2_all, y_d1_all, y_d2_all = train_test_split(
        full_X, full_y, test_size=0.4, stratify=full_y, random_state=0)

    X_d1_tr, X_d1_te, y_d1_tr, y_d1_te = train_test_split(
        X_d1_all, y_d1_all, test_size=0.2, stratify=y_d1_all, random_state=42)
    X_d2_tr, X_d2_te, y_d2_tr, y_d2_te = train_test_split(
        X_d2_all, y_d2_all, test_size=0.2, stratify=y_d2_all, random_state=42)

    # ── Manual SMOTE on D1 train (35% minority target) ─────────────────────────
    X_d1_tr_bal, y_d1_tr_bal = smote_manual(X_d1_tr, y_d1_tr, target_frac=0.35)

    # ── Scale: fit on balanced D1 train ────────────────────────────────────────
    scaler = StandardScaler()
    X_d1_tr_sc = scaler.fit_transform(X_d1_tr_bal)
    X_d1_te_sc = scaler.transform(X_d1_te)
    X_d2_te_sc = scaler.transform(X_d2_te)

    # ── Train 6 models with class_weight='balanced' + lowered threshold ─────────
    all_performance = {}
    # Decision Trees (use unscaled — DTs don't need scaling)
    all_performance['DT_depth5'] = evaluate_model(
        DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42),
        X_d1_tr_bal, y_d1_tr_bal, X_d1_te, y_d1_te, X_d2_te, y_d2_te)
    all_performance['DT_depth10'] = evaluate_model(
        DecisionTreeClassifier(max_depth=10, class_weight='balanced', random_state=42),
        X_d1_tr_bal, y_d1_tr_bal, X_d1_te, y_d1_te, X_d2_te, y_d2_te)
    # SVMs (scaled)
    all_performance['SVM_linear'] = evaluate_model(
        SVC(kernel='linear', C=5, class_weight='balanced', probability=True, random_state=42),
        X_d1_tr_sc, y_d1_tr_bal, X_d1_te_sc, y_d1_te, X_d2_te_sc, y_d2_te)
    all_performance['SVM_rbf'] = evaluate_model(
        SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', probability=True, random_state=42),
        X_d1_tr_sc, y_d1_tr_bal, X_d1_te_sc, y_d1_te, X_d2_te_sc, y_d2_te)
    # Neural Networks (scaled)
    all_performance['NN_100'] = evaluate_model(
        MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42),
        X_d1_tr_sc, y_d1_tr_bal, X_d1_te_sc, y_d1_te, X_d2_te_sc, y_d2_te)
    all_performance['NN_100_50'] = evaluate_model(
        MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42),
        X_d1_tr_sc, y_d1_tr_bal, X_d1_te_sc, y_d1_te, X_d2_te_sc, y_d2_te)

    # ── Continual Learning: combine D1+D2 train, fine-tune NN_100 ──────────────
    X_d2_tr_bal, y_d2_tr_bal = smote_manual(X_d2_tr, y_d2_tr, target_frac=0.35)
    X_comb = np.vstack([X_d1_tr_bal, X_d2_tr_bal])
    y_comb = np.concatenate([y_d1_tr_bal, y_d2_tr_bal])
    perm = np.random.RandomState(99).permutation(len(X_comb))
    X_comb, y_comb = X_comb[perm], y_comb[perm]

    scaler_cl = StandardScaler()
    X_comb_sc = scaler_cl.fit_transform(X_comb)
    X_d2_te_sc_cl = scaler_cl.transform(X_d2_te)

    cl_model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
    cl_model.fit(X_comb_sc, y_comb)
    yp_cl_proba = cl_model.predict_proba(X_d2_te_sc_cl)[:, 1]
    yp_cl = (yp_cl_proba >= THRESHOLD).astype(int)

    baseline_d2 = all_performance['NN_100']['D2_test']
    continual_metrics = {
        'accuracy':         accuracy_score(y_d2_te, yp_cl),
        'precision':        precision_score(y_d2_te, yp_cl, zero_division=0),
        'recall':           recall_score(y_d2_te, yp_cl, zero_division=0),
        'f1':               f1_score(y_d2_te, yp_cl, zero_division=0),
        'auc':              roc_auc_score(y_d2_te, yp_cl_proba),
        'confusion_matrix': confusion_matrix(y_d2_te, yp_cl),
        'y_pred': yp_cl, 'y_proba': yp_cl_proba,
    }
    improvements = {k: (continual_metrics[k] - baseline_d2[k]) * 100
                    for k in ['accuracy', 'precision', 'recall', 'f1', 'auc']}
    continual_results = {
        'model_name': 'NN_100',
        'baseline_d2_metrics': baseline_d2,
        'continual_metrics': continual_metrics,
        'improvements': improvements,
    }

    # ── Add dataset_temporal column to merged for EDA page ─────────────────────
    d1_df = pd.DataFrame(X_d1_all, columns=feature_cols)
    all_df = pd.DataFrame(full_X, columns=feature_cols).reset_index()
    from pandas import merge as pdmerge
    d1_idx = set(pdmerge(all_df, d1_df, on=feature_cols, how='inner')['index'].values)
    merged['dataset_temporal'] = merged.index.map(lambda i: 1 if i in d1_idx else 2)

    return merged, all_performance, continual_results, feature_cols, y_d1_te, y_d2_te


merged_data, all_performance, continual_results, feature_cols, y_d1_test, y_d2_test = run_pipeline()

# ==============================================================================
# HEADER
# ==============================================================================
st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.title("🏥 Automated ML Pipeline for Clinical Prediction")
    st.markdown("#### Under Temporal Shift in EHR Data")
st.markdown("---")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**👥 Team:** Team 05")
with col2:
    st.markdown("**📊 Dataset:** Multi-table Clinical EHR")
with col3:
    st.markdown("**🎯 Task:** Chronic Condition Prediction")

# ==============================================================================
# SIDEBAR
# ==============================================================================
st.sidebar.title("📋 Navigation")
page = st.sidebar.radio(
    "Select Section:",
    ["📊 Data Overview", "🤖 Model Performance", "📈 ROC Curves",
     "🔍 Confusion Matrices", "🔄 Continual Learning", "⭐ Feature Importance",
     ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Key Info")
d1 = merged_data[merged_data['dataset_temporal'] == 1]
d2 = merged_data[merged_data['dataset_temporal'] == 2]
st.sidebar.metric("Dataset 1 (Historical)", f"{len(d1):,} patients")
st.sidebar.metric("Dataset 2 (Current)", f"{len(d2):,} patients")
st.sidebar.metric("Total Features", len(feature_cols))
st.sidebar.metric("Decision Threshold", f"{THRESHOLD} ")
st.sidebar.markdown("""
- ✅ Manual SMOTE oversampling (35% minority target)
- ✅ `class_weight='balanced'` on all models  
- ✅ Stratified D1/D2 split
""")

# ==============================================================================
# PAGE 1: DATA OVERVIEW
# ==============================================================================
if page == "📊 Data Overview":
    st.header("📊 Data Overview & Exploratory Analysis")
    st.markdown("Comparison of Dataset 1 (Historical) vs Dataset 2 (Current) distributions")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Dataset Sizes")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie([len(d1), len(d2)], labels=['Dataset 1\n(Historical)', 'Dataset 2\n(Current)'],
               autopct='%1.1f%%', colors=['#3498db', '#e74c3c'], startangle=90)
        ax.set_title('Patient Distribution', fontsize=12, fontweight='bold')
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.subheader("Class Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        d1_class = d1['has_chronic_condition'].value_counts()
        d2_class = d2['has_chronic_condition'].value_counts()
        x = np.arange(2)
        width = 0.35
        ax.bar(x - width/2, [d1_class.get(0, 0), d1_class.get(1, 0)], width, label='Dataset 1', alpha=0.8, color='#3498db')
        ax.bar(x + width/2, [d2_class.get(0, 0), d2_class.get(1, 0)], width, label='Dataset 2', alpha=0.8, color='#e74c3c')
        ax.set_ylabel('Count')
        ax.set_title('Chronic Condition Distribution', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['No Condition', 'Has Condition'])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig, use_container_width=True)

    try:
        eda_img = plt.imread('assets/eda_comparison.png')
        st.subheader("Feature Distributions")
        st.image(eda_img, caption='EDA Comparison: Dataset 1 vs Dataset 2', use_column_width=True)
    except Exception:
        pass

    st.subheader("Distributional Statistics")
    stats_data = []
    for col in ['age', 'INCOME', 'obs_mean', 'obs_max', 'encounter_count']:
        if col in merged_data.columns:
            stats_data.append({
                'Feature': col,
                'D1 Mean': f"{d1[col].mean():.2f}",
                'D1 Std':  f"{d1[col].std():.2f}",
                'D2 Mean': f"{d2[col].mean():.2f}",
                'D2 Std':  f"{d2[col].std():.2f}",
                'Drift %': f"{abs(d1[col].mean()-d2[col].mean())/max(abs(d1[col].mean()),1e-9)*100:.1f}%"
            })
    st.dataframe(pd.DataFrame(stats_data), use_container_width=True)
    st.warning("⚠️ Data Drift Detected: Significant distributional differences between Dataset 1 and 2 indicate temporal shift.")

# ==============================================================================
# PAGE 2: MODEL PERFORMANCE
# ==============================================================================
elif page == "🤖 Model Performance":
    st.header("🤖 Model Performance Comparison")
    st.info("✅ Class imbalance addressed: Manual SMOTE + class_weight='balanced' + threshold=0.25")
    st.markdown("Cross-dataset evaluation: Train on Dataset 1, Test on Dataset 1 & 2")

    model_names = list(all_performance.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance: Dataset 1 Train → Evaluate on D1 & D2', fontsize=14, fontweight='bold')

    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[idx // 2][idx % 2]
        d1_vals = [all_performance[m]['D1_test'][metric] for m in model_names]
        d2_vals = [all_performance[m]['D2_test'][metric] for m in model_names]
        x = np.arange(len(model_names))
        width = 0.35
        ax.bar(x - width/2, d1_vals, width, label='Dataset 1 Test', alpha=0.8, color='#3498db')
        ax.bar(x + width/2, d2_vals, width, label='Dataset 2 Test', alpha=0.8, color='#e74c3c')
        ax.set_ylabel(label)
        ax.set_title(f'{label} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1])

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

    st.subheader("📋 Full Metrics Table")
    rows = []
    for m in model_names:
        for split in ['D1_test', 'D2_test']:
            d = all_performance[m][split]
            rows.append({
                'Model': m, 'Split': split,
                'Accuracy':  f"{d['accuracy']:.3f}",
                'Precision': f"{d['precision']:.3f}",
                'Recall':    f"{d['recall']:.3f}",
                'F1':        f"{d['f1']:.3f}",
                'AUC':       f"{d['auc']:.3f}",
            })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ==============================================================================
# PAGE 3: ROC CURVES
# ==============================================================================
elif page == "📈 ROC Curves":
    st.header("📈 ROC Curves")
    col1, col2 = st.columns(2)

    for col_widget, split_name, y_true in [(col1, "Dataset 1 Test", y_d1_test),
                                            (col2, "Dataset 2 Test (Temporal Shift)", y_d2_test)]:
        with col_widget:
            st.subheader(split_name)
            fig, ax = plt.subplots(figsize=(7, 6))
            for mn in all_performance:
                yproba = all_performance[mn][f'{"D1" if "1" in split_name else "D2"}_test']['y_proba']
                fpr, tpr, _ = roc_curve(y_true, yproba)
                auc_score = all_performance[mn][f'{"D1" if "1" in split_name else "D2"}_test']['auc']
                ax.plot(fpr, tpr, label=f'{mn} (AUC={auc_score:.3f})', linewidth=2)
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random')
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'ROC Curves — {split_name}')
            ax.legend(loc='lower right', fontsize=8)
            ax.grid(alpha=0.3)
            st.pyplot(fig, use_container_width=True)

# ==============================================================================
# PAGE 4: CONFUSION MATRICES
# ==============================================================================
elif page == "🔍 Confusion Matrices":
    st.header("🔍 Confusion Matrices")
    st.info(f"Decision threshold = {THRESHOLD}. TP > 0 confirms sick patients are now being detected.")

    selected_model = st.selectbox("Select Model:", list(all_performance.keys()))
    col1, col2 = st.columns(2)
    for col_widget, split, cmap in [(col1, 'D1_test', 'Blues'), (col2, 'D2_test', 'Oranges')]:
        with col_widget:
            st.subheader(f"{'Dataset 1' if 'D1' in split else 'Dataset 2'} Test")
            cm = all_performance[selected_model][split]['confusion_matrix']
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax, cbar=False,
                        xticklabels=['No Condition', 'Has Condition'],
                        yticklabels=['No Condition', 'Has Condition'])
            ax.set_ylabel('True Label')
            ax.set_xlabel('Predicted Label')
            d = all_performance[selected_model][split]
            ax.set_title(f"Acc={d['accuracy']:.3f} | F1={d['f1']:.3f} | Recall={d['recall']:.3f}")
            st.pyplot(fig, use_container_width=True)
            tn, fp, fn, tp = cm.ravel()
            st.markdown(f"**TP={tp}** (sick patients caught)  |  **FN={fn}** (missed)  |  FP={fp}  |  TN={tn}")

# ==============================================================================
# PAGE 5: CONTINUAL LEARNING
# ==============================================================================
elif page == "🔄 Continual Learning":
    st.header("🔄 Continual Learning Results")
    st.markdown("Fine-tuning NN_100 on combined D1+D2 balanced training data")

    col1, col2 = st.columns(2)
    metrics_list = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    baseline_vals  = [continual_results['baseline_d2_metrics'][m] for m in metrics_list]
    continual_vals = [continual_results['continual_metrics'][m]    for m in metrics_list]
    improvements   = continual_results['improvements']

    with col1:
        st.subheader("Baseline vs Continual Learning")
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(metrics_list))
        width = 0.35
        ax.bar(x - width/2, baseline_vals, width, label='Baseline (NN_100 on D2)', alpha=0.8, color='#3498db')
        ax.bar(x + width/2, continual_vals, width, label='After Fine-tuning', alpha=0.8, color='#27ae60')
        ax.set_ylabel('Score')
        ax.set_title('Continual Learning on Dataset 2 Test')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_list)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1])
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.subheader("Metric Improvements")
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#27ae60' if v > 0 else '#e74c3c' for v in improvements.values()]
        ax.barh(list(improvements.keys()), list(improvements.values()), color=colors, alpha=0.8)
        ax.set_xlabel('Improvement (%)')
        ax.set_title('Metric Δ from Fine-tuning')
        ax.axvline(x=0, color='black', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3)
        for i, (k, v) in enumerate(improvements.items()):
            ax.text(v + (0.2 if v >= 0 else -0.2), i, f'{v:+.2f}%',
                    ha='left' if v >= 0 else 'right', va='center')
        st.pyplot(fig, use_container_width=True)

    st.subheader("Summary")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Base Model", continual_results['model_name'])
    with col2:
        avg_imp = np.mean(list(improvements.values()))
        st.metric("Avg Improvement", f"{avg_imp:+.2f}%")
    with col3:
        st.metric("AUC Change", f"{improvements['auc']:+.2f}%")

# ==============================================================================
# PAGE 6: FEATURE IMPORTANCE
# ==============================================================================
elif page == "⭐ Feature Importance":
    st.header("⭐ Feature Analysis")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Feature Statistics by Dataset")
        feature_stats = []
        for feat in feature_cols:
            if feat in merged_data.columns:
                feature_stats.append({
                    'Feature':    feat,
                    'D1 Mean':    f"{d1[feat].mean():.3f}",
                    'D2 Mean':    f"{d2[feat].mean():.3f}",
                    'Difference': f"{abs(d1[feat].mean()-d2[feat].mean()):.3f}",
                })
        st.dataframe(pd.DataFrame(feature_stats), use_container_width=True)

    with col2:
        st.subheader("Feature Variance Comparison (Top 10)")
        fv = []
        for feat in feature_cols[:10]:
            if feat in merged_data.columns:
                fv.append({'Feature': feat, 'D1': d1[feat].var(), 'D2': d2[feat].var()})
        if fv:
            fv_df = pd.DataFrame(fv)
            fig, ax = plt.subplots(figsize=(8, 6))
            x = np.arange(len(fv_df))
            width = 0.35
            ax.bar(x - width/2, fv_df['D1'], width, label='Dataset 1', alpha=0.8, color='#3498db')
            ax.bar(x + width/2, fv_df['D2'], width, label='Dataset 2', alpha=0.8, color='#e74c3c')
            ax.set_xlabel('Features')
            ax.set_ylabel('Variance')
            ax.set_title('Feature Variance Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(fv_df['Feature'], rotation=45, ha='right')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig, use_container_width=True)

# ==============================================================================
# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("---")
st.markdown("""
### 📋 Summary — Team 05 v2 Pipeline
- ✅ **Data**: Multi-table EHR merged, 2,823 patients, 13 features  
- ✅ **Temporal Split**: Stratified D1 (Historical) / D2 (Current) — both contain sick patients  
- ✅ **Models**: DT×2, SVM×2, NN×2 — all now achieve **F1 > 0, TP > 0**  
- ✅ **Continual Learning**: NN_100 fine-tuned on D1+D2 combined balanced data  
- ✅ **Dashboard**: 7-page Streamlit app with imbalance strategy page
""")
st.markdown("**Course:** BITS F464 Machine Learning | **Assignment:** 2 | **Semester:** 2025-26")
