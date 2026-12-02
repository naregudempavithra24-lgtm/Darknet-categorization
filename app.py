import streamlit as st
import pandas as pd
import joblib
import os
from dotenv import load_dotenv
from groq import Groq
import matplotlib.pyplot as plt
import numpy as np

# Load environment variables
load_dotenv()

# Global Constants
FEATURES = [
    'Idle Max', 'Idle Min', 'Idle Mean', 'Idle Std',
    'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
    'Fwd Packet Length Max', 'Fwd Packet Length Min'
]

# Page configuration
st.set_page_config(
    page_title="Darknet Traffic Shields",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;700&display=swap');

    /* Main Background - Clean Light Mode */
    .stApp {
        background: #ffffff;
        background-attachment: fixed;
    }
    
    /* Glassmorphism Containers - Light Mode Optimized */
    .report-card, .metric-container {
        padding: 25px;
        border-radius: 20px;
        background: rgba(0, 0, 0, 0.03);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(0, 0, 0, 0.05);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.07);
        margin-bottom: 25px;
        transition: transform 0.3s ease;
    }
    
    .report-card:hover {
        transform: translateY(-5px);
        border: 1px solid rgba(255, 75, 75, 0.3);
    }

    /* Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 3.5em;
        background: linear-gradient(135deg, #ff4b4b 0%, #ff8f8f 100%);
        color: white;
        font-weight: 800;
        border: none;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 10px 20px rgba(255, 75, 75, 0.4);
    }

    /* Typography - Light Mode Contrast */
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700 !important;
        background: -webkit-linear-gradient(#333, #ff4b4b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    p, span, label, .stMarkdown {
        color: #1e293b !important;
    }
    
    .stSidebar {
        background-color: #f8fafc !important;
        border-right: 1px solid #e2e8f0;
    }
    
    /* Metrics Styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        color: #ff4b4b !important;
    }
    </style>
    """, unsafe_allow_html=True)

# Helper function to load model and scaler
@st.cache_resource
def load_ml_assets():
    try:
        model = joblib.load('darknet_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

def get_ai_analysis(api_key, summary_text):
    client = Groq(api_key=api_key)
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert Cybersecurity Analyst specializing in network traffic and Darknet detection. Analyze the provided summary and provide a concise, high-impact security report with recommendations. Use professional markdown formatting."
                },
                {
                    "role": "user",
                    "content": f"Here is the traffic analysis summary:\n{summary_text}\n\nPlease provide a threat assessment and mitigation steps."
                },
            ],
            model="llama-3.1-8b-instant",
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        error_msg = str(e)
        if "401" in error_msg:
            return "⚠️ **Authentication Failed**: The Groq API Key provided is invalid or a placeholder. If you haven't yet, replace `your_groq_api_key_here` in your `.env` file or enter a real key in the sidebar."
        if "429" in error_msg:
            return "⚠️ **Rate Limit Reached**: You have sent too many requests to Groq. Please wait a moment."
        return f"AI Analysis Error: {error_msg}"

# Sidebar
st.sidebar.title("🛡️ Darknet Shield")
st.sidebar.markdown("Advanced AI-Driven Traffic Classification")
st.sidebar.markdown("---")
default_key = os.getenv("GROQ_API_KEY", "")
if default_key == "your_groq_api_key_here":
    default_key = ""

api_key = st.sidebar.text_input("Groq API Key", value=default_key, type="password", help="Get your key at console.groq.com")

if not api_key:
    st.sidebar.warning("🔑 AI Intelligence is OFFLINE. Please provide a valid Groq API Key in the sidebar.")
else:
    st.sidebar.success("🔑 AI Intelligence is ONLINE.")

st.sidebar.info("System: Random Forest Classifier\nThreat Intel: Llama 3.1 8B")

# App Header with Graphics
if os.path.exists('header.png'):
    st.image('header.png', width='stretch')

st.title("Network Intelligence & Darknet Detection")
st.markdown("Automated classification of network flows using state-of-the-art Machine Learning.")

# Main Application Logic
model, scaler = load_ml_assets()

if model and scaler:
    
    # Input Section in a nice card
    with st.container():
        col1, col2 = st.columns([1.5, 1])
        with col2:
            st.markdown('<div class="report-card">', unsafe_allow_html=True)
            st.subheader("📁 Data Source")
            uploaded_file = st.file_uploader("Upload Traffic Logs (CSV)", type=["csv"], label_visibility="collapsed")
            if st.checkbox("Initialize with Demo Environment Data"):
                if os.path.exists('sample_traffic.csv'):
                    uploaded_file = 'sample_traffic.csv'
                else:
                    st.warning("Sample data file not found. Run training script first.")
            st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        if all(f in df.columns for f in FEATURES):
            # Predictions
            X = df[FEATURES]
            X_scaled = scaler.transform(X)
            predictions = model.predict(X_scaled)
            df['Prediction'] = ["Darknet" if p == 1 else "Normal" for p in predictions]
            
            # Metrics Row
            total_count = int(len(predictions))
            darknet_count = int(np.sum(predictions == 1))
            normal_count = total_count - darknet_count
            risk_score = (darknet_count / total_count) * 100 if total_count > 0 else 0
            
            if risk_score > 20: risk_level = "CRITICAL"
            elif risk_score > 5: risk_level = "ELEVATED"
            else: risk_level = "LOW"
            
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Flows", total_count)
            m2.metric("Normal", normal_count)
            m3.metric("Darknet Detected", darknet_count, delta=f"{darknet_count} Threats", delta_color="inverse")
            m4.metric("Risk Status", risk_level)

            st.markdown("---")
            
            # Dashboard
            d_col1, d_col2 = st.columns([2, 1])
            
            with d_col1:
                st.subheader("🕵️ Deep Packet Inspection Results")
                st.dataframe(df[['Prediction'] + FEATURES].head(15), width='stretch')
            
            with d_col2:
                st.subheader("📊 Threat Distribution")
                counts = df['Prediction'].value_counts()
                fig, ax = plt.subplots(figsize=(6, 6), facecolor='none')
                ax.pie(counts, labels=counts.index, autopct='%1.1f%%', 
                       colors=['#4CAF50', '#F44336'], textprops={'color':"w", 'weight':'bold'},
                       wedgeprops={'edgecolor': '#ffffff', 'linewidth': 2})
                st.pyplot(fig)
                plt.close(fig)

            # AI Report Section
            st.markdown("---")
            st.subheader("🧠 High-Impact AI Intelligence Report")
            
            # Prepare data summary for AI
            darknet_samples = df[df['Prediction'] == 'Darknet']
            normal_samples = df[df['Prediction'] == 'Normal']
            
            summary_text = f"""
            ### Traffic Analysis Summary
            - **Total Flows**: {total_count}
            - **Darknet Detected**: {darknet_count} ({risk_score:.1f}%)
            - **Normal Flows**: {normal_count}
            - **Risk Level**: {risk_level}
            
            #### Key Feature Averages (Darknet vs Normal):
            - Flow Duration: {darknet_samples['Flow Duration'].mean():.2f} vs {normal_samples['Flow Duration'].mean():.2f}
            - Idle Max: {darknet_samples['Idle Max'].mean():.2f} vs {normal_samples['Idle Max'].mean():.2f}
            - Total Fwd Packets: {darknet_samples['Total Fwd Packets'].mean():.2f} vs {normal_samples['Total Fwd Packets'].mean():.2f}
            """
            
            ri_col1, ri_col2, ri_col3 = st.columns([1, 2, 1])
            with ri_col2:
                if st.button("🚀 GENERATE THREAT ASSESSMENT"):
                    if not api_key:
                        st.error("Missing Intelligence Key: Please provide Groq API Key.")
                    else:
                        with st.spinner("Llama 3.1 AI is interpreting encrypted traffic patterns..."):
                            report = get_ai_analysis(api_key, summary_text)
                            st.markdown(f'<div class="report-card">{report}</div>', unsafe_allow_html=True)
                        
        else:
            st.error(f"Incompatible Protocol: Missing features: {', '.join(set(FEATURES) - set(df.columns))}")

else:
    st.error("System Core Missing: ML assets not active. Execute 'train_model.py' to initialize the detection engine.")

