import streamlit as st
import pandas as pd
import joblib

# -------------------------
# Load trained model
# -------------------------
@st.cache_resource
def load_model():
    try:
        return joblib.load("language_detection_model.joblib")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_model()

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Language Detection App", page_icon="🌍", layout="wide")
st.title("🌍 Language Detection App")
st.markdown("Detect the language of text and explore your dataset interactively.")

# Sidebar for navigation
menu = st.sidebar.radio("Navigate", ["📂 Dataset Analysis", "🔮 Language Prediction"])

# -------------------------
# 1. Dataset Analysis
# -------------------------
if menu == "📂 Dataset Analysis":
    st.subheader("Upload and Explore Dataset")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("### First 10 Rows")
        st.dataframe(df.head(10))

        st.write("### Missing Values")
        st.write(df.isnull().sum())

        if "Text" in df.columns:
            empty_count = df['Text'].apply(lambda x: isinstance(x, str) and x.strip() == '').sum()
            st.write(f"Empty or whitespace-only rows in 'Text' column: **{empty_count}**")

        if "Language" in df.columns:
            st.write("### Language Distribution (Top 10)")
            st.bar_chart(df['Language'].value_counts().head(10))

        st.success("Dataset analysis completed ✅")
    else:
        st.info("Please upload a CSV file to analyze.")

# -------------------------
# 2. Language Prediction
# -------------------------
elif menu == "🔮 Language Prediction":
    st.subheader("Try Language Detection")
    user_input = st.text_area("Enter text here", height=150)

    if st.button("Predict Language"):
        if not model:
            st.error("Model not loaded. Please train and save the model first.")
        elif user_input.strip() == "":
            st.warning("⚠️ Please enter some text.")
        else:
            prediction = model.predict([user_input])[0]
            st.success(f"Predicted Language: **{prediction}**")
