import os
import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib

# Set Page Config
st.set_page_config(
    page_title="Bank Churn Prediction Studio",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Design Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 24px 30px;
        border-radius: 16px;
        color: white;
        margin-bottom: 25px;
        border-left: 6px solid #10b981;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-top: 6px;
    }
    .badge-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-right: 8px;
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        text-align: center;
        transition: transform 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
    }
    .kpi-val {
        font-size: 1.8rem;
        font-weight: 800;
        color: #0f172a;
    }
    .kpi-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }
    .risk-banner {
        padding: 18px 24px;
        border-radius: 12px;
        margin-top: 15px;
        font-weight: 600;
    }
    .risk-low {
        background-color: #ecfdf5;
        border: 1px solid #6ee7b7;
        color: #065f46;
    }
    .risk-medium {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        color: #92400e;
    }
    .risk-high {
        background-color: #fef2f2;
        border: 1px solid #fca5a5;
        color: #991b1b;
    }
    .stButton>button {
        background: #047857 !important;
        color: white !important;
        border: none !important;
        font-weight: 700 !important;
        border-radius: 10px !important;
        height: 48px !important;
        font-size: 1rem !important;
        box-shadow: 0 4px 12px rgba(4, 120, 87, 0.3) !important;
    }
</style>
""", unsafe_allow_html=True)

IMG_DIR = "assets/img"

# Cache Resources (Pipeline & Artifacts)
@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("models/bank_churn_pipeline.joblib")
    explainer = joblib.load("models/shap_explainer.joblib")
    feature_names = joblib.load("models/feature_names.joblib")
    with open("models/metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return pipeline, explainer, feature_names, metrics

try:
    pipeline, explainer, feature_names, metrics = load_artifacts()
except (OSError, ValueError) as e:
    st.error(f"The model files could not be loaded, so no predictions can be made. Run churn_analysis.py to rebuild them. ({e})")
    st.stop()

best_model = next(m for m in metrics["metrics"] if m["Model"] == metrics["best_model"])
cutoff = metrics["cutoff"]["value"]
at_cutoff = metrics["cutoff"]["test"]

# Top Hero Header
st.markdown(f"""
<div class="hero-header">
    <div style="margin-bottom: 8px;">
        <span class="badge-pill">{best_model["Model"]}, test ROC-AUC {best_model["ROC-AUC"]:.3f}</span>
    </div>
    <div class="hero-title">🏦 Bank Customer Churn Studio</div>
    <div class="hero-subtitle">Estimate which customers may leave, see why, and test what a retention campaign could return</div>
</div>
""", unsafe_allow_html=True)

# Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Individual Risk & Explainability (XAI)",
    "💰 Retention Campaign ROI Simulator",
    "📊 Exploratory Data Analytics (EDA)",
    "⚡ Model Results & Fairness"
])

# -------------------------------------------------------------
# TAB 1: INDIVIDUAL RISK & EXPLAINABILITY (XAI)
# -------------------------------------------------------------
with tab1:
    st.subheader("Customer Profile & Churn Risk Prediction")
    st.caption("Enter customer account details below to estimate the chance of leaving and see which details drive it.")
    
    with st.container():
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("##### 👤 Demographics")
            geography = st.selectbox("Country of Residence", ["France", "Germany", "Spain"], index=0)
            gender = st.selectbox("Gender", ["Female", "Male"], index=0)
            age = st.slider("Customer Age (Years)", min_value=18, max_value=92, value=42)
            
        with col2:
            st.markdown("##### 💳 Account Standing")
            credit_score = st.slider("Credit Score (FICO/Bureau)", min_value=350, max_value=850, value=650)
            tenure = st.slider("Relationship Tenure (Years)", min_value=0, max_value=10, value=3)
            balance = st.number_input("Account Balance ($)", min_value=0.0, max_value=300000.0, value=85000.0, step=5000.0)
            
        with col3:
            st.markdown("##### 💼 Product Engagement")
            num_products = st.selectbox("Active Bank Products", [1, 2, 3, 4], index=0, help="Products used (Checking, Savings, Loan, Investment)")
            has_credit_card = st.radio("Holds Bank Credit Card?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No", horizontal=True)
            is_active_member = st.radio("Active Member Status?", [1, 0], index=1, format_func=lambda x: "Active" if x == 1 else "Inactive", horizontal=True)
            estimated_salary = st.number_input("Estimated Annual Salary ($)", min_value=10000.0, max_value=250000.0, value=95000.0, step=5000.0)

    predict_btn = st.button("⚡ Calculate Attrition Probability & Explain Risk", width="stretch")

    if predict_btn:
        customer_df = pd.DataFrame([{
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": has_credit_card,
            "IsActiveMember": is_active_member,
            "EstimatedSalary": estimated_salary
        }])
        
        proba = float(pipeline.predict_proba(customer_df)[0][1])

        st.markdown("---")
        res_col1, res_col2 = st.columns([1, 1.8])
        
        with res_col1:
            st.markdown("### Risk Diagnostic")
            if proba < cutoff:
                status_label = "🟢 Below the contact cut-off"
                css_class = "risk-low"
                advice = "The model would not flag this customer for a retention offer."
            else:
                status_label = "🚨 Flagged: at risk of leaving"
                css_class = "risk-high"
                advice = "The model would put this customer on the retention contact list."
                
            st.metric("Predicted Attrition Risk", f"{proba * 100:.1f}%")
            st.progress(float(proba))
            
            st.markdown(f"""
            <div class="risk-banner {css_class}">
                <div style="font-size: 1.15rem; font-weight: 800;">{status_label}</div>
                <div style="margin-top: 6px; font-size: 0.9rem;">{advice}</div>
            </div>
            """, unsafe_allow_html=True)
            
            st.caption(
                f"Cut-off: {cutoff:.0%}, chosen on training customers held out in 5 folds. On the {at_cutoff['customers']:,} test customers "
                f"it flagged {at_cutoff['flagged']}: {at_cutoff['precision']:.0%} of those really left (precision), "
                f"and it caught {at_cutoff['recall']:.0%} of everyone who left (recall)."
            )
            
            # Prescriptive Action Checklist
            st.markdown("#### 🎯 Prescriptive Retention Playbook")
            prescriptions = []
            if is_active_member == 0:
                prescriptions.append("📞 **Inactivity Intervention:** Trigger concierge check-in call to re-engage digital banking features.")
            if age >= 45:
                prescriptions.append("📈 **Age-Cohort Personalization:** Offer high-yield senior certificate of deposit (CD) or retirement planning.")
            if num_products == 1:
                prescriptions.append("🎁 **Multi-Product Bundle:** Waive fees on secondary savings account or debit cashback bundle.")
            elif num_products >= 3:
                prescriptions.append("⚠️ **Product Friction Review:** Review fees and terms across all of the customer's accounts.")
            if geography == "Germany":
                prescriptions.append("🇩🇪 **German Regional Program:** Match competitor interest rates on savings balances above €50,000.")
            if not prescriptions:
                prescriptions.append("✅ **VIP Retention:** Enroll customer in automated rewards and fee-free premium card perks.")
                
            for p in prescriptions:
                st.markdown(f"- {p}")

        with res_col2:
            st.markdown("### 🔍 Explainable AI: SHAP Factor Attribution")
            st.caption("Force contribution showing how specific customer attributes pushed risk higher (+) or lower (-).")
            
            # Compute local SHAP attribution
            try:
                preprocessor = pipeline.named_steps["preprocessor"]
                transformed_row = preprocessor.transform(customer_df)
                shap_vals = explainer.shap_values(transformed_row)
                
                if isinstance(shap_vals, list):
                    shap_row = shap_vals[1][0]
                elif shap_vals.ndim == 3:
                    shap_row = shap_vals[0, :, 1]
                else:
                    shap_row = shap_vals[0]
                    
                shap_df = pd.DataFrame({
                    "Feature": feature_names,
                    "Impact": shap_row
                }).sort_values(by="Impact", key=abs, ascending=True).tail(8)
                
                fig, ax = plt.subplots(figsize=(7, 4.5))
                colors = ["#ef4444" if x > 0 else "#10b981" for x in shap_df["Impact"]]
                bars = ax.barh(shap_df["Feature"], shap_df["Impact"], color=colors)
                ax.axvline(0, color="black", linestyle="--", alpha=0.6, linewidth=1)
                ax.set_xlabel("SHAP Impact on Churn Log-Odds (+ Risk / - Retain)", fontsize=9, fontweight="bold")
                ax.set_title("Top 8 Drivers for This Prediction", fontsize=11, fontweight="bold")
                for bar in bars:
                    val = bar.get_width()
                    align = 'left' if val >= 0 else 'right'
                    offset = 0.02 if val >= 0 else -0.02
                    ax.text(val + offset, bar.get_y() + bar.get_height()/2, f"{val:+.2f}", 
                            va='center', ha=align, fontsize=8, fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            except Exception as e:
                st.warning(f"Could not render SHAP plot: {str(e)}")

# -------------------------------------------------------------
# TAB 2: EXECUTIVE RETENTION CAMPAIGN ROI SIMULATOR
# -------------------------------------------------------------
with tab2:
    st.subheader("Executive Retention Campaign ROI Simulator")
    st.write("Estimate what a retention campaign could return. Every input on the left is an assumption you can change, not a measured result.")
    
    sim_col1, sim_col2 = st.columns([1, 1.3])
    
    with sim_col1:
        st.markdown("##### ⚙️ Campaign Parameters")
        targeted_cohort = st.slider("Customers Contacted (Flagged by the Model)", min_value=100, max_value=5000, value=1000, step=100)
        avg_clv = st.number_input("Average Customer Lifetime Value (CLV, $)", min_value=500.0, max_value=10000.0, value=2400.0, step=100.0)
        incentive_cost = st.slider("Cost per Outreach Incentive ($)", min_value=10, max_value=300, value=65, step=5, help="Gift card, cashback offer, rate concession, or direct mail cost.")
        save_rate = st.slider("Projected Retention Success Rate (%)", min_value=5, max_value=60, value=28, step=1, help="Of the contacted customers who really were going to leave, the share who accept the offer and stay.")

    # Financial Calculations
    total_campaign_cost = targeted_cohort * incentive_cost
    # Only contacted customers who were really going to leave can be saved.
    real_leavers = targeted_cohort * at_cutoff["precision"]
    retained_customers = int(real_leavers * (save_rate / 100.0))
    gross_revenue_saved = retained_customers * avg_clv
    net_profit_saved = gross_revenue_saved - total_campaign_cost
    roi_percent = (net_profit_saved / total_campaign_cost) * 100.0 if total_campaign_cost > 0 else 0

    with sim_col2:
        st.markdown("##### 💼 Financial Return Metrics")
        kpi1, kpi2, kpi3 = st.columns(3)
        
        with kpi1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val">${total_campaign_cost:,.0f}</div>
                <div class="kpi-label">Campaign Budget</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val">{retained_customers:,}</div>
                <div class="kpi-label">Accounts Saved</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val" style="color: #047857;">{roi_percent:,.0f}%</div>
                <div class="kpi-label">Projected ROI</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        kpi4, kpi5 = st.columns(2)
        with kpi4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val" style="color: #3b82f6;">${gross_revenue_saved:,.0f}</div>
                <div class="kpi-label">Gross Preserved CLV</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi5:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-val" style="color: #047857;">${net_profit_saved:,.0f}</div>
                <div class="kpi-label">Net Profit Preserved</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)
        st.caption(
            f"Of {targeted_cohort:,} customers contacted, about {real_leavers:,.0f} were really going to leave: the model's precision "
            f"on the test set is {at_cutoff['precision']:.1%} at its {cutoff:.0%} cut-off. Only those customers can be counted as saved."
        )

        # Financial Comparison Bar Chart
        fig, ax = plt.subplots(figsize=(6, 2.8))
        categories = ["Campaign Spend", "Gross CLV Saved", "Net Profit"]
        values = [total_campaign_cost, gross_revenue_saved, net_profit_saved]
        colors = ["#ef4444", "#3b82f6", "#10b981"]
        ax.bar(categories, values, color=colors, width=0.5)
        for i, v in enumerate(values):
            ax.text(i, v + (max(values)*0.02), f"${v:,.0f}", ha='center', fontweight='bold', fontsize=9)
        ax.set_ylabel("USD ($)")
        ax.set_title("Retention Campaign Financial Impact", fontsize=11, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# -------------------------------------------------------------
# TAB 3: EXPLORATORY DATA ANALYTICS (EDA)
# -------------------------------------------------------------
with tab3:
    st.subheader("Customer Base Exploratory Analytics")
    st.write("Patterns in the 10,000 customer records. They show what is linked to leaving, not what causes it.")
    
    st.image(f"{IMG_DIR}/eda_demographics.png", caption="Churn rate by country and product count, and age distribution", width="stretch")
    st.markdown("---")
    st.image(f"{IMG_DIR}/correlation_heatmap.png", caption="Correlation between the numerical features", width="stretch")

# -------------------------------------------------------------
# TAB 4: MODEL RESULTS & FAIRNESS
# -------------------------------------------------------------
with tab4:
    st.subheader("Model Results")
    st.write(
        "Five models were trained on 8,000 customers and scored on the same 2,000 held-out test customers (one stratified 80/20 split). "
        "CV ROC-AUC is the average of 5-fold cross-validation on the training customers only. Gradient Boosting and XGBoost are level: "
        "Gradient Boosting was originally picked for its higher test score, so that score may be slightly optimistic. "
        "Accuracy, precision, recall and F1 in this table use the default 50% cut-off."
    )
    
    m_df = pd.DataFrame(metrics["metrics"])
    st.dataframe(
        m_df.style.format({c: "{:.2%}" if c == "Accuracy" else "{:.3f}" for c in m_df.columns.drop("Model")}),
        width="stretch", hide_index=True
    )
    st.caption(f"For comparison, predicting that nobody leaves would already score {1 - at_cutoff['left'] / at_cutoff['customers']:.2%} accuracy.")

    st.markdown("#### Results at the cut-off the app uses")
    valid = metrics["cutoff"]["validation"]
    st.write(
        f"A customer is flagged at {cutoff:.0%} risk or more. That value gave the best balance of precision and recall (F1) "
        "on held-out training folds. The test customers were not used to pick it."
    )
    st.dataframe(pd.DataFrame([
        {"Data": label, "Customers": r["customers"], "Flagged": r["flagged"], "Precision": f"{r['precision']:.3f}", "Recall": f"{r['recall']:.3f}"}
        for label, r in [("Validation (training folds)", valid), ("Test", at_cutoff)]
    ]), width="stretch", hide_index=True)
        
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.image(f"{IMG_DIR}/roc_curves_comparison.png", caption="ROC curves of all five models on the test set", width="stretch")
    with m_col2:
        st.image(f"{IMG_DIR}/confusion_matrix.png", caption=f"Test customers sorted by the app's {cutoff:.0%} cut-off", width="stretch")

    st.markdown("---")
    st.markdown("#### Does it work equally well for everyone?")
    st.write("No. The model uses gender, age and country, and its mistakes are not spread evenly (test customers, same cut-off):")
    st.dataframe(pd.DataFrame([
        {
            "Group": f"{g['attribute']}: {g['group']}", "Customers": g["customers"], "Actually left": f"{g['left'] / g['customers']:.0%}",
            "Precision": f"{g['precision']:.2f}", "Recall": f"{g['recall']:.2f}", "Stayed but flagged": f"{g['wrongly_flagged']:.1%}",
        }
        for g in metrics["groups"]
    ]), width="stretch", hide_index=True)
    st.write(
        "**What this means.** Someone aged 45 to 59 is flagged far more readily than someone under 35: the model catches most leavers in the "
        "older group but also wrongly flags about half of those who stay, while it misses most young leavers. Women are "
        "wrongly flagged nearly twice as often as men, and customers in Germany about 2.5 times as often as those in France or Spain. Part of the gap exists because these groups "
        "really did leave more often in this data, which does not make it fair. Some groups are small, so their scores are rough. "
        "Using gender, age or country to decide who gets an offer may be unlawful in some places. This is a learning project and "
        "should not be used for real decisions about people."
    )

    st.markdown("---")
    st.image(f"{IMG_DIR}/shap_summary.png", caption="SHAP: how much each feature moves the prediction across the test set", width="stretch")
