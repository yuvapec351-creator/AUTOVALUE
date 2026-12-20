import streamlit as st
import pandas as pd
import joblib
from datetime import date

st.set_page_config(page_title="AUTOVALUE | AI Car Price Predictor", page_icon="🚘", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
.stApp {background:radial-gradient(circle at 85% 5%,#18394a 0,#0b1422 34%,#080e18 75%);color:#edf4fa}
.block-container{max-width:1180px;padding-top:2.2rem}
.hero{padding:30px 32px;border-radius:22px;background:linear-gradient(115deg,#12263b,#163d4a 75%,#1c4b50);border:1px solid #315767;margin-bottom:24px}
.eyebrow{color:#65dec5;font-size:11px;letter-spacing:3px;font-weight:700}
.hero h1{color:#fff;font-size:42px;margin:8px 0}
.hero p{color:#c1d1dd;font-size:15px;margin-bottom:0}
.panel{background:rgba(17,31,48,.88);border:1px solid #294054;padding:22px;border-radius:18px;margin-bottom:16px}
.result{background:linear-gradient(120deg,#102c38,#174c4b);border:1px solid #3b8278;padding:25px;border-radius:18px}
.result-label{color:#8ce5d2;letter-spacing:2px;font-size:11px;font-weight:700}
.result-price{color:white;font-size:38px;font-weight:700}
div.stButton>button{background:#55d6be;color:#07151c;border:0;border-radius:10px;font-weight:700;min-height:46px;width:100%}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load("car_price_model.joblib")

try:
    bundle = load_bundle()
    model = bundle["model"]
    brands = bundle["brands"]
    fuels = bundle["fuels"]
except Exception:
    st.error("Model file not found. Add car_price_model.joblib beside app.py. See README.md.")
    st.stop()

st.markdown("""
<div class="hero">
  <div class="eyebrow">AUTOMOTIVE DATA LAB · MACHINE LEARNING</div>
  <h1>Know your car's value.</h1>
  <p>Enter a few vehicle details and let our machine-learning model estimate its used-car asking price.</p>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.15, .85], gap="large")
with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("Vehicle information")
    st.caption("Provide the details below to generate an estimate.")
    with st.form("vehicle_form"):
        brand = st.selectbox("Manufacturer", brands)
        model_name = st.text_input("Car model / listing name", placeholder="e.g. Maruti Suzuki Swift VXi")
        c1, c2 = st.columns(2)
        with c1:
            this_year = date.today().year
            year = st.number_input("Manufacturing year", 1990, this_year, min(2018, this_year), 1)
        with c2:
            kms = st.number_input("Kilometres driven", 0, 500000, 35000, 1000)
        fuel = st.selectbox("Fuel type", fuels)
        submitted = st.form_submit_button("ESTIMATE CAR PRICE")
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.subheader("How the estimate works")
    st.write("AUTOVALUE uses the trained regression model from your Colab project.")
    st.markdown("- Manufacturer and listing name\n- Manufacturing year\n- Odometer reading\n- Fuel type")
    st.caption("This estimate reflects patterns in your dataset. It is not a live dealer quote.")
    st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        if not model_name.strip():
            st.warning("Enter the car model / listing name.")
        else:
            row = pd.DataFrame([{
                "name": model_name.strip(),
                "company": brand,
                "year": int(year),
                "kms": int(kms),
                "fuel_type": fuel
            }], columns=["name", "company", "year", "kms", "fuel_type"])
            try:
                estimate = max(0, float(model.predict(row)[0]))
                st.markdown(f"""
                <div class="result">
                  <div class="result-label">ESTIMATED ASKING PRICE</div>
                  <div class="result-price">₹ {estimate:,.0f}</div>
                  <div style="color:#c4ddd9;font-size:13px;">{brand} · {int(year)} · {int(kms):,} km · {fuel}</div>
                </div>""", unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Prediction failed: {e}")

st.markdown("---")
st.caption("AUTOVALUE · Machine-learning demonstration · Estimates depend on dataset quality and coverage.")
