import streamlit as st
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Keep your existing imports
from core.loader import load_data
from core.metrics import add_engagement_features
from core.insights import generate_insights
from analysis.platform import platform_summary
from analysis.hashtag import top_hashtags
from analysis.region import region_performance
from ml.predictor import train_model

# ==================== CONFIG & STYLING ====================
st.set_page_config(
    page_title="Social Media Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Custom CSS for a cleaner "Dashboard" look
st.markdown("""
    <style>
        /* Card styling for Metrics */
        div[data-testid="stMetric"] {
            background-color: #f9f9f9;
            border: 1px solid #e6e6e6;
            padding: 15px;
            border-radius: 10px;
            box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
        }
        
        /* FORCE TEXT COLOR TO BLACK INSIDE METRICS */
        /* This overrides the default white text of Dark Mode for these specific cards */
        div[data-testid="stMetric"] label {
            color: #31333F !important; /* Label color */
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #000000 !important; /* Value color */
        }
        div[data-testid="stMetric"] p {
             color: #31333F !important; /* Any other text */
        }

        /* distinct headers */
        h1, h2, h3 {
            font-family: 'Helvetica', sans-serif;
            /* Ensure headers stay light if background is dark, or dark if background is light. 
               Leaving this default lets Streamlit handle the main page text. */
        }
        /* Center charts */
        .js-plotly-plot {
            margin: auto;
        }
    </style>
""", unsafe_allow_html=True)

# ==================== UTILS ====================
def calculate_rule_engagement(v, l, s, c):
    if v == 0: return "Low", 0
    engagement_rate = (l + s + c) / v
    if engagement_rate < 0.01:
        return "Low", engagement_rate
    elif engagement_rate < 0.05:
        return "Medium", engagement_rate
    else:
        return "High", engagement_rate

# ==================== MAIN LAYOUT ====================

# 1. Header
c_head_1, c_head_2 = st.columns([3, 1])
with c_head_1:
    st.title("📊 Social Media Intelligence")
    st.markdown("**Hybrid Analytics:** Combining business logic with Machine Learning.")
with c_head_2:
    # Placeholder for a logo or date
    st.caption(f"Last Updated: {pd.Timestamp.now().strftime('%Y-%m-%d')}")

st.divider()

# 2. Data Loading
try:
    df = load_data("data/Viral_Social_Media_Trends.csv")
    df = add_engagement_features(df)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# 3. Sidebar Controls
with st.sidebar:
    st.header("🎛️ Dashboard Controls")
    
    platforms = st.multiselect(
        "Filter by Platform",
        options=df['platform'].unique(),
        default=df['platform'].unique()
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Note:** ML Models are retrained on-the-fly based on current data selection."
    )

# Filter Data
df_filtered = df[df['platform'].isin(platforms)]

if df_filtered.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

# 4. KPI Cards
st.subheader("🚀 Key Performance Indicators")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.metric("Total Posts", f"{len(df_filtered):,}", help="Total number of posts analyzed")
with kpi2:
    st.metric("Avg Likes", f"{int(df_filtered['likes'].mean()):,}")
with kpi3:
    avg_eng = df_filtered['engagement_score'].mean() * 100
    st.metric("Avg Engagement Rate", f"{avg_eng:.2f}%")
with kpi4:
    total_inter = df_filtered[['likes', 'shares', 'comments']].sum().sum()
    st.metric("Total Interactions", f"{total_inter:,}")

# 5. Strategic Insights (Visual Banner)
insights = generate_insights(df_filtered)
with st.container():
    st.markdown("### 🧠 Strategic Insights")
    i1, i2, i3 = st.columns(3)
    i1.success(f"🏆 Best Platform: **{insights['top_platform']}**")
    i2.info(f"🔥 Trending Hashtag: **{insights['top_hashtag']}**")
    i3.warning("📌 Insight: Views ≠ Interactions")

st.markdown("---")

# 6. Tabbed Analysis
tab_overview, tab_audience, tab_ml = st.tabs(
    ["📊 Platform Trends", "🌍 Geography & Demographics", "🤖 AI Predictor"]
)

# ==================== TAB 1: OVERVIEW ====================
with tab_overview:
    c1, c2 = st.columns(2)
    
    with c1:
        st.markdown("#### Total Likes by Platform")
        platform_df = platform_summary(df_filtered)
        fig_bar = px.bar(
            platform_df,
            x="platform", y="likes",
            color="likes",
            color_continuous_scale="Blues",
            template="plotly_white"
        )
        fig_bar.update_layout(xaxis_title=None, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        st.markdown("#### Engagement Efficiency")
        eng_rate_df = df_filtered.groupby("platform")["engagement_score"].mean().reset_index()
        fig_line = px.line(
            eng_rate_df,
            x="platform", y="engagement_score",
            markers=True,
            line_shape="spline",
            template="plotly_white"
        )
        fig_line.update_traces(line_color="#FF4B4B", line_width=3)
        fig_line.update_layout(xaxis_title=None)
        st.plotly_chart(fig_line, use_container_width=True)

    st.markdown("#### 🔥 Top Trending Hashtags")
    # Using Altair or basic Streamlit chart for variety, simplified the visual
    st.bar_chart(top_hashtags(df_filtered), color="#FF4B4B")

    with st.expander("📂 View Raw Data"):
        st.dataframe(df_filtered.head(100), use_container_width=True)

# ==================== TAB 2: AUDIENCE ====================
with tab_audience:
    col_geo, col_dist = st.columns([2, 1])
    
    with col_geo:
        st.markdown("#### Regional Performance")
        region_df = (
            df_filtered.groupby("region")["engagement_score"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        fig_region = px.bar(
            region_df,
            x="region", y="engagement_score",
            color="engagement_score",
            color_continuous_scale="Viridis",
            template="plotly_white",
            orientation='v'
        )
        st.plotly_chart(fig_region, use_container_width=True)

    with col_dist:
        st.markdown("#### Score Distribution")
        fig_dist = px.histogram(
            df_filtered,
            x="engagement_score",
            nbins=20,
            color_discrete_sequence=['#636EFA'],
            template="plotly_white"
        )
        fig_dist.update_layout(yaxis_title=None, xaxis_title="Engagement Score")
        st.plotly_chart(fig_dist, use_container_width=True)

# ==================== TAB 3: INTELLIGENCE (ML) ====================
with tab_ml:
    st.markdown("### 🤖 Hybrid Intelligence Engine")
    
    # Training (Cached ideally, but running here per original logic)
    with st.spinner("Training Model on current data subset..."):
        model, le, accuracy, cm, features = train_model(df_filtered)

    # --- Section A: Model Performance ---
    col_metrics, col_feats = st.columns([1, 2])
    
    with col_metrics:
        st.markdown("#### Model Accuracy")
        st.metric(label="Classifier Accuracy", value=f"{accuracy*100:.1f}%")
        
        st.markdown("#### Confusion Matrix")
        fig_cm, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=le.classes_, yticklabels=le.classes_, ax=ax
        )
        st.pyplot(fig_cm)

    with col_feats:
        st.markdown("#### 🔑 What drives engagement?")
        fi_df = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        }).sort_values(by="Importance", ascending=True)
        
        fig_imp = px.bar(
            fi_df, x="Importance", y="Feature", orientation='h',
            title="Feature Importance", template="plotly_white"
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()

    # --- Section B: Interactive Prediction ---
    st.subheader("🔮 Simulator: Predict Post Performance")
    st.markdown("Enter metrics below to simulate how a post might perform.")

    # Using a Form to prevent reload on every keystroke
    with st.form("prediction_form"):
        c_in1, c_in2, c_in3, c_in4 = st.columns(4)
        
        with c_in1:
            v = st.number_input("Est. Views", 1000, 10_000_000, 5000, step=1000)
        with c_in2:
            l = st.number_input("Target Likes", 100, 1_000_000, 200, step=50)
        with c_in3:
            s = st.number_input("Target Shares", 10, 500_000, 50, step=10)
        with c_in4:
            c = st.number_input("Target Comments", 5, 200_000, 20, step=5)
            
        submitted = st.form_submit_button("🚀 Analyze Post Potential", type="primary")

    if submitted:
        # Hybrid Logic
        rule_label, rule_score = calculate_rule_engagement(v, l, s, c)
        
        # Prepare feature vector for ML (ensure order matches training)
        # Note: Depending on your train_model implementation, ensure these features align
        input_data = [[v, l, s, c, l/v if v else 0, s/v if v else 0, c/v if v else 0]]
        probs = model.predict_proba(input_data)[0]

        # Results Display
        res_col1, res_col2 = st.columns(2)
        
        with res_col1:
            st.markdown("#### 📏 Rule-Based Verdict")
            st.metric("Engagement Rate", f"{rule_score*100:.2f}%")
            if rule_label == "High":
                st.success(f"**Level: {rule_label}**")
            elif rule_label == "Medium":
                st.warning(f"**Level: {rule_label}**")
            else:
                st.error(f"**Level: {rule_label}**")

        with res_col2:
            st.markdown("#### 🤖 AI Probability Check")
            for cls, p in zip(le.classes_, probs):
                st.progress(p, text=f"{cls} Probability: {p:.2f}")