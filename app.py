import streamlit as st
st.set_page_config(
    page_title="Spam Detection System",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded"
)

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import os
import re

# =========================
# Custom CSS
# =========================
st.markdown("""
<style>
    .stApp { background-color: #0e1117; }

    h1, h2, h3 { color: #ffffff; }

    .metric-card {
        background: linear-gradient(135deg, #1e2a3a, #0d1b2a);
        border: 1px solid #2e75b6;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-card h3 { color: #90caf9; font-size: 14px; margin: 0 0 6px 0; }
    .metric-card p  { color: #ffffff; font-size: 24px; font-weight: bold; margin: 0; }

    .result-spam {
        background: linear-gradient(135deg, #3a0d0d, #5c1a1a);
        border: 2px solid #f44336;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        font-size: 28px;
        font-weight: bold;
        color: #ff6b6b;
    }
    .result-ham {
        background: linear-gradient(135deg, #0d3a1a, #1a5c2a);
        border: 2px solid #4caf50;
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        font-size: 28px;
        font-weight: bold;
        color: #69f0ae;
    }

    .confidence-bar {
        height: 8px;
        border-radius: 4px;
        background: #1e2a3a;
        margin-top: 6px;
    }

    .sidebar-info {
        background: #1e2a3a;
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 10px;
        font-size: 13px;
        color: #90caf9;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# Helpers
# =========================
def load_or_stop(path):
    if not os.path.exists(path):
        st.error(f"⚠️ Missing file: `{path}` — please run the notebook first.")
        st.stop()
    return joblib.load(path)

def preprocess_input(text):
    """Basic validation on user input"""
    text = text.strip()
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    return text

def input_quality_check(text):
    """Check if the input is meaningful"""
    words = text.strip().split()
    if len(words) < 2:
        return False, "⚠️ Please enter at least 2 words for a reliable prediction."
    if re.fullmatch(r'[\d\s\W]+', text):
        return False, "⚠️ Message looks like only numbers/symbols. Please enter actual text."
    return True, ""

# =========================
# Load Models & Data
# =========================
@st.cache_resource
def load_all():
    tfidf = load_or_stop("tfidf.pkl")
    models = {
        "Linear SVM":    load_or_stop("linear_svm.pkl"),
        "XGBoost":       load_or_stop("xgb.pkl"),
        "Random Forest": load_or_stop("rf.pkl"),
        "Extra Trees":   load_or_stop("et.pkl"),
        "AdaBoost":      load_or_stop("ada.pkl"),
    }
    X_test = load_or_stop("X_test.pkl")
    y_test = load_or_stop("y_test.pkl")
    return tfidf, models, X_test, y_test

tfidf, models, X_test, y_test = load_all()

accuracies = {
    "Linear SVM":    0.9776,
    "XGBoost":       0.9731,
    "Random Forest": 0.9713,
    "Extra Trees":   0.9713,
    "AdaBoost":      0.9650,
}

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown("## 📩 Spam Detection")
    st.markdown("---")

    st.markdown("### 🎯 About the Project")
    st.markdown("""
    <div class='sidebar-info'>
    NLP-based system that classifies messages as <b>Spam</b> or <b>Ham</b> using Machine Learning.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 Dataset")
    st.markdown("""
    <div class='sidebar-info'>
    <b>UCI SMS Spam Collection</b><br>
    • 5,581 messages<br>
    • 86.4% Ham | 13.6% Spam<br>
    • Encoding: latin-1
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Pipeline")
    st.markdown("""
    <div class='sidebar-info'>
    1. Lowercasing<br>
    2. Punctuation Removal<br>
    3. Stop Word Removal<br>
    4. Lemmatization<br>
    5. TF-IDF (1,2)-grams
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🏆 Best Model")
    st.markdown("""
    <div class='sidebar-info'>
    <b>Linear SVM</b> — 97.76% accuracy<br>
    Selected as the final decision maker after comparing 10 models.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📦 Models Deployed")
    for name, acc in accuracies.items():
        star = "⭐ " if name == "Linear SVM" else ""
        st.markdown(f"- {star}`{name}` — {acc*100:.2f}%")

    st.markdown("---")
    st.caption("Built with Streamlit · scikit-learn · XGBoost")

# =========================
# MAIN TITLE
# =========================
st.title("📩 Spam Detection System")
st.markdown("""
> **NLP Project** · 10 Models Evaluated · Top 5 Deployed · Final Decision: **Linear SVM (97.76%)**
""")

# Quick stats row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("<div class='metric-card'><h3>Models Evaluated</h3><p>10</p></div>", unsafe_allow_html=True)
with col2:
    st.markdown("<div class='metric-card'><h3>Models Deployed</h3><p>5</p></div>", unsafe_allow_html=True)
with col3:
    st.markdown("<div class='metric-card'><h3>Best Accuracy</h3><p>97.76%</p></div>", unsafe_allow_html=True)
with col4:
    st.markdown("<div class='metric-card'><h3>Dataset Size</h3><p>5,581</p></div>", unsafe_allow_html=True)

st.markdown("---")

# =========================
# TABS
# =========================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔍 Prediction",
    "📊 Accuracy",
    "📈 Confusion Matrix",
    "📋 Metrics",
    "ℹ️ About"
])

# =========================
# TAB 1: Prediction
# =========================
with tab1:
    st.subheader("🔍 Classify a Message")
    st.markdown("Enter any SMS or email message below to check if it's **Spam** or **Ham**.")

    with st.expander("💡 Example Spam Messages"):
        st.markdown("""
        - `Congratulations! You've won a £1,000 prize. Call now to claim!`
        - `URGENT: Your account has been suspended. Click here to verify.`
        - `Free entry in our weekly competition! Text WIN to 80085.`
        """)

    with st.expander("💡 Example Ham Messages"):
        st.markdown("""
        - `Hey, are we still meeting at 6pm tonight?`
        - `Can you pick up some milk on your way home?`
        - `The report is ready, I'll send it over this afternoon.`
        """)

    user_input = st.text_area(
        "✏️ Enter your message:",
        height=120,
        placeholder="Type or paste a message here..."
    )

    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        predict_clicked = st.button("🔍 Predict", use_container_width=True)

    if predict_clicked:
        if user_input.strip() == "":
            st.warning("⚠️ Please enter a message before predicting.")
        else:
            cleaned_input = preprocess_input(user_input)
            is_valid, quality_msg = input_quality_check(cleaned_input)

            if not is_valid:
                st.warning(quality_msg)
            else:
                X_input = tfidf.transform([cleaned_input])

                st.markdown("### 🤖 All Model Predictions")
                cols = st.columns(len(models))

                votes_spam = 0
                for i, (name, model) in enumerate(models.items()):
                    pred = model.predict(X_input)[0]
                    if pred == 1:
                        votes_spam += 1
                        cols[i].error(f"**{name}**\n\n🚨 SPAM")
                    else:
                        cols[i].success(f"**{name}**\n\n✅ HAM")

                    if hasattr(model, "predict_proba"):
                        prob = model.predict_proba(X_input)[0][1]
                        cols[i].caption(f"Spam confidence: {prob:.0%}")

                st.markdown("---")

                # Vote summary
                votes_ham = len(models) - votes_spam
                st.markdown(f"**🗳️ Voting Summary:** {votes_spam} Spam vote(s) vs {votes_ham} Ham vote(s)")

                # Final decision
                final_pred = models["Linear SVM"].predict(X_input)[0]
                st.markdown("### 🏆 Final Decision (Linear SVM)")
                st.caption("Linear SVM is used as the final decision maker — it achieved the highest accuracy (97.76%) across all evaluated models.")

                if final_pred == 1:
                    st.markdown("<div class='result-spam'>🚨 SPAM</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='result-ham'>✅ HAM — Looks Safe!</div>", unsafe_allow_html=True)

# =========================
# TAB 2: Accuracy Chart
# =========================
with tab2:
    st.subheader("📊 Model Accuracy Comparison")
    st.markdown("Comparing accuracy of the top 5 deployed models on the test set (1,117 messages).")

    names  = list(accuracies.keys())
    values = list(accuracies.values())
    colors = ['#1565C0' if n == 'Linear SVM' else '#90CAF9' for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')

    bars = ax.bar(names, values, color=colors, edgecolor='#2e75b6', linewidth=1.2, width=0.5)

    ax.set_ylim(0.90, 1.0)
    ax.set_ylabel("Accuracy", color='white')
    ax.set_title("Model Accuracy Comparison (Top 5)", color='white', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=20, colors='white')
    ax.tick_params(axis='y', colors='white')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#444')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))

    # Baseline line
    ax.axhline(y=min(values), color='#ff6b6b', linestyle='--', linewidth=1, alpha=0.5, label='Min Accuracy')
    ax.legend(facecolor='#1e2a3a', labelcolor='white')

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{val:.2%}", ha='center', color='white', fontsize=10, fontweight='bold')

    plt.tight_layout()
    st.pyplot(fig)

    st.info("⭐ **Linear SVM** is highlighted in dark blue as the best-performing and final model.")

# =========================
# TAB 3: Confusion Matrix
# =========================
with tab3:
    st.subheader("📈 Confusion Matrix")
    st.markdown("Select a model to view its confusion matrix on the test set.")

    model_choice = st.selectbox("🔽 Select Model", list(models.keys()), key="cm_select")

    model = models[model_choice]
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#0e1117')

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])
    disp.plot(ax=ax, colorbar=True, cmap='Blues')

    ax.set_title(f"{model_choice} — Confusion Matrix", color='white', fontsize=13, fontweight='bold')
    ax.tick_params(colors='white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')

    plt.tight_layout()
    st.pyplot(fig)

    # Breakdown
    tn, fp, fn, tp = cm.ravel()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("✅ True Ham (TN)",   tn)
    c2.metric("🚨 True Spam (TP)",  tp)
    c3.metric("❌ False Spam (FP)", fp)
    c4.metric("❌ Missed Spam (FN)", fn)

# =========================
# TAB 4: Metrics
# =========================
with tab4:
    st.subheader("📋 Detailed Metrics — Spam Class")
    st.markdown("Precision, Recall, and F1-Score for the **Spam class** of the selected model.")

    model_choice2 = st.selectbox("🔽 Select Model", list(models.keys()), key="metrics_select")

    model2  = models[model_choice2]
    y_pred2 = model2.predict(X_test)
    report  = classification_report(y_test, y_pred2, output_dict=True)

    precision = report["1"]["precision"]
    recall    = report["1"]["recall"]
    f1        = report["1"]["f1-score"]
    accuracy  = accuracies[model_choice2]

    # Cards row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🎯 Accuracy",  f"{accuracy:.2%}")
    m2.metric("🔬 Precision", f"{precision:.2%}")
    m3.metric("📡 Recall",    f"{recall:.2%}")
    m4.metric("⚖️ F1-Score",  f"{f1:.2%}")

    # Bar chart
    metric_names  = ["Precision", "Recall", "F1-Score"]
    metric_values = [precision, recall, f1]
    bar_colors    = ['#42a5f5', '#66bb6a', '#ffa726']

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    fig2.patch.set_facecolor('#0e1117')
    ax2.set_facecolor('#0e1117')

    bars2 = ax2.bar(metric_names, metric_values, color=bar_colors, edgecolor='white', linewidth=1, width=0.4)
    ax2.set_ylim(0, 1.1)
    ax2.set_title(f"{model_choice2} — Spam Class Metrics", color='white', fontsize=13, fontweight='bold')
    ax2.tick_params(colors='white')
    ax2.spines[['top', 'right']].set_visible(False)
    ax2.spines[['left', 'bottom']].set_color('#444')
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))

    for bar, val in zip(bars2, metric_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f"{val:.2%}", ha='center', color='white', fontsize=11, fontweight='bold')

    plt.tight_layout()
    st.pyplot(fig2)

    # Explanation
    st.markdown("---")
    st.markdown("### 📖 Metrics Explanation")
    col_e1, col_e2, col_e3 = st.columns(3)
    with col_e1:
        st.info(f"**🔬 Precision: {precision:.2%}**\n\nOut of all messages predicted as Spam, {precision:.0%} were actually Spam. High precision = fewer false alarms.")
    with col_e2:
        st.info(f"**📡 Recall: {recall:.2%}**\n\nOut of all actual Spam messages, {recall:.0%} were correctly detected. High recall = fewer missed spam.")
    with col_e3:
        st.info(f"**⚖️ F1-Score: {f1:.2%}**\n\nHarmonic mean of Precision and Recall. Balances both metrics into a single score.")

# =========================
# TAB 5: About
# =========================
with tab5:
    st.subheader("ℹ️ About This Project")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### 🎯 Objective")
        st.markdown("""
        Build a robust NLP-based spam classifier that:
        - Cleans and preprocesses raw SMS/email text
        - Converts text to numerical features using TF-IDF
        - Trains and compares 10 ML models
        - Deploys the best 5 in an interactive Streamlit app
        """)

        st.markdown("### 📊 Dataset")
        st.markdown("""
        **UCI SMS Spam Collection Dataset**
        | Property | Value |
        |---|---|
        | Total Messages | 5,581 |
        | Ham (Legit) | 4,825 (86.4%) |
        | Spam | 747 (13.6%) |
        | Encoding | latin-1 |
        """)

    with col_b:
        st.markdown("### ⚙️ Preprocessing Pipeline")
        st.markdown("""
        1. **Lowercasing** — normalize text
        2. **Punctuation Removal** — keep only letters
        3. **Tokenization** — split into words
        4. **Stop Word Removal** — remove common words (NLTK)
        5. **Lemmatization** — reduce to base form (WordNet)
        6. **TF-IDF** — convert to numerical vectors (1,2)-grams
        """)

        st.markdown("### 🏆 Model Results")
        st.markdown("""
        | Model | Accuracy |
        |---|---|
        | ⭐ Linear SVM | **97.76%** |
        | XGBoost | 97.31% |
        | Random Forest | 97.13% |
        | Extra Trees | 97.13% |
        | AdaBoost | 96.50% |
        """)

    st.markdown("---")
    st.markdown("### 🛠️ Tech Stack")
    cols = st.columns(5)
    techs = ["Python 3", "scikit-learn", "XGBoost", "NLTK", "Streamlit"]
    for col, tech in zip(cols, techs):
        col.markdown(f"<div class='metric-card'><p style='font-size:14px'>{tech}</p></div>", unsafe_allow_html=True)
