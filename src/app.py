import streamlit as st
import pandas as pd
import numpy as np
import os

st.set_page_config(
    page_title="Ocean Plastic Risk Predictor",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .reportview-container {
        background: #0f172a;
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #38bdf8;
        margin-top: 5px;
    }
    .metric-label {
        font-size: 0.95rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stAlert {
        border-radius: 10px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        font-size: 16px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    csv_path = "reports/country_risk_assessment_detailed.csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    else:
        fallback_path = "reports/country_risk_assessment.csv"
        if os.path.exists(fallback_path):
            return pd.read_csv(fallback_path)
        return None

df = load_data()

# Load downloaded image if available
try:
    from PIL import Image
    downloaded_img = Image.open("download")
except Exception:
    downloaded_img = None

st.sidebar.image("https://images.unsplash.com/photo-1548032766-3d23190ab747?q=80&w=300", use_container_width=True, caption="Ocean Pollution Global View")
if downloaded_img is not None:
    st.sidebar.image(downloaded_img, use_container_width=True, caption="Save Our Oceans")
st.sidebar.header("Interactive Input Controls")
st.sidebar.write("Select a country and a year to predict expected ocean plastic accumulation and view tailored solutions.")

if df is not None:
    countries = sorted(df['country'].dropna().unique())
    years = sorted(df['year'].unique())
    selected_country = st.sidebar.selectbox("Select Target Country", countries, index=countries.index("India") if "India" in countries else 0)
    selected_year = st.sidebar.select_slider("Select Prediction Target Year", options=years, value=max(years))
    country_data = df[(df['country'] == selected_country) & (df['year'] == selected_year)]
else:
    selected_country = None
    selected_year = None
    country_data = None

st.title("🌊 Ocean Plastic Accumulation Risk Assessment Dashboard")
st.subheader("Interactive predictions, drivers, trends, and targeted prevention systems")

st.write("---")
tab1, tab2, tab3 = st.tabs([
    "📈 Expected Global Risk Trend", 
    "🗺️ Environmental Risk Regions", 
    "🔍 Pollution Drivers & Importances"
])

with tab1:
    st.markdown("### What is the expected risk trend?")
    st.write("Below is the expected global trajectory showing the total projected ocean plastic accumulation from the 2019 baseline through 2030.")
    
    trend_img = "reports/figures/expected_risk_trend.png"
    if os.path.exists(trend_img):
        st.image(trend_img, width="stretch", caption="Global Expected Risk Trend Line")
    else:
        st.warning("Expected risk trend chart not found. Please run validation scripts first.")

with tab2:
    st.markdown("### Which regions are environmentally risky?")
    st.write("Here are the top 10 countries projected for the highest corporate plastic waste accumulation in 2030.")
    
    risk_img = "reports/figures/country_risk_projections.png"
    if os.path.exists(risk_img):
        st.image(risk_img, width="stretch", caption="Top At-Risk Regions in 2030")
    else:
        st.warning("Country risk projections chart not found. Please run validation scripts first.")

with tab3:
    st.markdown("### What factors drive/influence plastic pollution?")
    st.write("Features that most influence the machine learning model's predictions and how variables correlate with plastic waste.")
    
    col_drivers_left, col_drivers_right = st.columns(2)
    
    with col_drivers_left:
        st.markdown("**Feature Importance Analysis**")
        imp_img = "reports/figures/feature_importances.png"
        if os.path.exists(imp_img):
            st.image(imp_img, width="stretch", caption="Model Weight Rankings")
        else:
            st.warning("Feature importances chart not found.")
            
    with col_drivers_right:
        st.markdown("**Correlation Heatmap**")
        corr_img = "reports/figures/feature_correlations.png"
        if os.path.exists(corr_img):
            st.image(corr_img, width="stretch", caption="Feature Correlations Heatmap")
        else:
            st.warning("Correlation heatmap not found.")

st.write("---")
st.header(f"📊 Risk Profile for {selected_country} in {selected_year}")

if country_data is not None and not country_data.empty:
    row = country_data.iloc[0]
    pred_accumulation = row['predicted_accumulation']
    pop_val = row.get('Total Population', np.nan)
    gdp_val = row.get('GDP (USD)', np.nan)
    rain_val = row.get('Rainfall', np.nan)
    vol_val = row.get('volunteers', np.nan)
    
    df_hist = df[(df['country'] == selected_country) & (df['year'] <= 2021)]
    if df_hist is not None and not df_hist.empty:
        latest_hist_year = df_hist['year'].max()
        baseline_val = df_hist[df_hist['year'] == latest_hist_year]['predicted_accumulation'].values[0]
        if baseline_val > 0:
            change_pct = ((pred_accumulation - baseline_val) / baseline_val) * 100.0
        else:
            change_pct = 0.0
    else:
        baseline_val = 0.0
        change_pct = 0.0
        
    if change_pct > 2.0:
        trend_class = "Increasing"
        trend_color = "#f87171"
        trend_icon = "📈"
    elif change_pct < -2.0:
        trend_class = "Decreasing"
        trend_color = "#4ade80"
        trend_icon = "📉"
    else:
        trend_class = "Stable"
        trend_color = "#facc15"
        trend_icon = "➖"
        
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Expected Accumulation</div>
            <div class="metric-value">{pred_accumulation:,.1f} units</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Risk Trend</div>
            <div class="metric-value" style="color: {trend_color};">{trend_icon} {trend_class}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        pop_str = f"{pop_val / 1e6:.2f} M" if not np.isnan(pop_val) else "N/A"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Projected Population</div>
            <div class="metric-value">{pop_str}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col4:
        gdp_str = f"${gdp_val / 1e9:.2f} B" if not np.isnan(gdp_val) else "N/A"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Projected GDP</div>
            <div class="metric-value">{gdp_str}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col5:
        rain_str = f"{rain_val:,.1f} mm" if not np.isnan(rain_val) else "N/A"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Historical Rainfall</div>
            <div class="metric-value">{rain_str}</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.write("")
    if pred_accumulation > 1500:
        st.error(f"🚨 **CRITICAL RISK ALERT**: {selected_country} is projected to accumulate a very high volume of plastic waste ({pred_accumulation:,.1f} units) in {selected_year}. Immediate environmental policy measures are required.")
    elif pred_accumulation > 500:
        st.warning(f"⚠️ **ELEVATED RISK**: {selected_country} is projected to accumulate a moderate-to-high volume of plastic waste ({pred_accumulation:,.1f} units) in {selected_year}. Monitoring and waste mitigation should be scaled up.")
    else:
        st.success(f"✅ **LOW RISK**: {selected_country} is projected to experience low plastic accumulation ({pred_accumulation:,.1f} units) in {selected_year}.")
        
    st.markdown("### 🛠️ Data-Driven Policy & Prevention Measures")
    
    col_mit_left, col_mit_right = st.columns(2)
    
    with col_mit_left:
        st.markdown("#### **Systemic Policy Interventions**")
        is_high_gdp = gdp_val > 1e11 if not np.isnan(gdp_val) else False
        
        if is_high_gdp:
            st.info("💡 **Category A (High GDP Profile)**: Focus is on reducing per capita usage and implementing circular economy loops.")
            st.write("""
            * **Deposit Return Schemes (DRS)**: Introduce refunds (e.g. 10 cents) on returned beverage bottles. High GDP countries using DRS routinely hit over 90% collection rates for PET.
            * **Virgin Plastic Taxes**: Tax packaging made from virgin (new) plastic. This drives up corporate demand for recycled resins and shifts packaging to aluminum/cardboard.
            * **Extended Producer Responsibility (EPR)**: Legislate that corporations pay collection fees based on the recyclability of their packages, incentivizing mono-material packaging designs.
            """)
        else:
            st.info("💡 **Category B (Low-to-Middle GDP Profile)**: Focus is on building baseline collection networks and blocking non-recyclables.")
            st.write("""
            * **Eliminate Single-Use Sachets**: Sachets (dry/liquid packaging for single household uses) represent the bulk of floating plastic waste. Restrict sachets and transition corporate delivery to public refill stations.
            * **Establish Community Plastic Banks**: Implement neighborhood collection booths where individuals can exchange sorted plastic directly for cash or clean water, turning waste into a local currency.
            * **State-Level EPR Sponsorships**: Form public-private partnerships with consumer goods companies to subsidize regional municipal sorting lines.
            """)
            
    with col_mit_right:
        st.markdown("#### **Local Environmental Engineering**")
        is_high_rain = rain_val > 1500 if not np.isnan(rain_val) else False
        is_high_pop = pop_val > 5e7 if not np.isnan(pop_val) else False
        
        if is_high_rain:
            st.warning("🌊 **High Rainfall Risk**: High rainfall carries land waste into waterways. Waterway barriers are highly critical here.")
            st.write("""
            * **River Interceptors & Trash Booms**: Install automated floating trash barriers (e.g. trash wheels or river nets) at major river mouths to trap plastic before it enters coastal zones.
            * **Storm Drain Netting**: Retrofit urban coastal storm drains with heavy-duty mesh bags to capture municipal trash swept away during seasonal storms.
            """)
        else:
            st.write("""
            * **Seasonal Coastal Cleanups**: Organize structured volunteer cleanups ahead of seasonal winds to prevent dry beach waste from washing out to sea.
            * **Urban Waste Containment**: Improve closed containment of urban street bins to prevent wind-blown plastic from entering local waterways.
            """)
            
        if is_high_pop:
            st.write("""
            * **High Density Waste Management**: Deploy high-frequency trash collection schedules in dense coastal cities to prevent overflow accumulation on public streets.
            """)
else:
    st.info("Please verify that the detailed country assessment dataset is available.")
