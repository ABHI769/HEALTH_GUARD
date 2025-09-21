import streamlit as st
import pandas as pd
import numpy as np
import time
import random
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Set Page Config
st.set_page_config(page_title="Heart Diagnosis AI", layout="wide")

# Synthetic dataset
np.random.seed(42)
n_samples = 100

df = pd.DataFrame({
    "bp_last_week": np.random.randint(110, 160, n_samples),
    "chol_last_week": np.random.randint(170, 250, n_samples),
    "heart_rate_last_week": np.random.randint(65, 100, n_samples),
    "bp_this_week": np.random.randint(110, 160, n_samples),
    "chol_this_week": np.random.randint(170, 250, n_samples),
    "heart_rate_this_week": np.random.randint(65, 100, n_samples),
})

# Label: improved if this_week values are lower
df["condition"] = ((df["bp_this_week"] < df["bp_last_week"]) &
                   (df["chol_this_week"] < df["chol_last_week"]) &
                   (df["heart_rate_this_week"] <= df["heart_rate_last_week"])).astype(int)


# Convert DataFrame to NumPy Arrays
X_np = df.iloc[:, :-1].values
y_np = df['condition'].values

# Standardize Data for Better Performance
scaler = StandardScaler()
X_np = scaler.fit_transform(X_np)

# Train sklearn Logistic Regression Model
sklearn_model = LogisticRegression()
sklearn_model.fit(X_np, y_np)

# Sidebar for Model Info
st.sidebar.title("ℹ️ About the Model")
st.sidebar.write("""
This AI model predicts whether your heart condition has **IMPROVED (✅)** or **NOT IMPROVED (❌)**  
based on **Blood Pressure (BP), Cholesterol (Chol), and Heart Rate (HR)** from **last week & this week**.
""")
st.sidebar.write("**✅ 1 = Improved, ❌ 0 = Not Improved**")
st.sidebar.write("")
st.sidebar.write("")
st.sidebar.write("")
st.sidebar.write("")
st.sidebar.write("")
st.sidebar.write("")
st.sidebar.write("")
st.sidebar.write("")
st.sidebar.write("")


st.sidebar.write("""
DEVELOPED BY:
""")

st.sidebar.write("""**Abhishek Pundeer**
""")
st.sidebar.write("""**Roopesh Sharma**
""")

# Main Title
st.title("💖 AI-Powered Heart Diagnosis")

# Two Columns for Input
col1, col2 = st.columns(2)

with col1:
    st.header("📅 Last Week's Health Data")
    bp_last_week = st.number_input("🩸 Blood Pressure (BP)", 50, 200, step=1, key="bp_last")
    chol_last_week = st.number_input("🧬 Cholesterol Level", 50, 300, step=1, key="chol_last")
    hr_last_week = st.number_input("❤️ Heart Rate (HR)", 40, 150, step=1, key="hr_last")

with col2:
    st.header("📅 This Week's Health Data")
    bp_this_week = st.number_input("🩸 Blood Pressure (BP)", 50, 200, step=1, key="bp_this")
    chol_this_week = st.number_input("🧬 Cholesterol Level", 50, 300, step=1, key="chol_this")
    hr_this_week = st.number_input("❤️ Heart Rate (HR)", 40, 150, step=1, key="hr_this")

# Prediction Button
if st.button("🔍 Analyze Health Condition"):
    input_data = [bp_last_week, chol_last_week, hr_last_week, bp_this_week, chol_this_week, hr_this_week]

    # Check if all fields are filled
    if any(x is None for x in input_data):
        st.error("⚠️ Please fill all input fields!")
    else:
        with st.spinner("Analyzing your health..."):
            time.sleep(2)  # just to simulate processing

        input_array = np.array([input_data])
        input_scaled = scaler.transform(input_array)

        probabilities = sklearn_model.predict_proba(input_scaled)[0]
        prediction = 1 if probabilities[1] > 0.6 else 0

        # Results
        st.subheader("📊 Analysis Results")

        colA, colB = st.columns(2)
        with colA:
            st.metric("🩸 Blood Pressure Change", f"{bp_this_week - bp_last_week}", 
                      f"{(bp_this_week - bp_last_week)/bp_last_week:.1%}")
            st.metric("🧬 Cholesterol Change", f"{chol_this_week - chol_last_week}", 
                      f"{(chol_this_week - chol_last_week)/chol_last_week:.1%}")
            st.metric("❤️ Heart Rate Change", f"{hr_this_week - hr_last_week}", 
                      f"{(hr_this_week - hr_last_week)/hr_last_week:.1%}")
        with colB:
            if prediction == 1:
                st.success("✅ Your condition has **IMPROVED**! 🎉")
                st.progress(probabilities[1])
                st.write(f"Confidence: **{probabilities[1]*100:.2f}%**")
                st.info("### Tips to Maintain Good Health:\n✔️ Balanced diet 🥗\n✔️ Regular exercise 🏃\n✔️ Stay hydrated 💧\n✔️ Manage stress 🧘")
            else:
                st.error("❌ Your condition has **NOT IMPROVED**. Please consult a doctor 🚨")
                st.progress(probabilities[0])
                st.write(f"Confidence: **{probabilities[0]*100:.2f}%**")
                st.warning("### Suggestions for Improvement:\n🔹 Reduce salt & sugar intake 🍬\n🔹 Increase physical activity 🚴\n🔹 Follow a heart-friendly diet 🥦\n🔹 Monitor BP & cholesterol regularly 🏥")

    #Visualization
    st.subheader("📈 Health Comparison Chart")
    categories = ["BP", "Cholesterol", "Heart Rate"]
    last_week = [bp_last_week, chol_last_week, hr_last_week]
    this_week = [bp_this_week, chol_this_week, hr_this_week]

    fig, ax = plt.subplots()
    x = np.arange(len(categories))
    ax.bar(x - 0.2, last_week, 0.4, label="Last Week")
    ax.bar(x + 0.2, this_week, 0.4, label="This Week")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()
    st.pyplot(fig)

# Footer
st.markdown("---")
st.caption("Developed with ❤️ for better heart health.")
