import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
	page_title = "Prediksi Nilai TKA",
	page_icon = "📈"
)

model = joblib.load("model.joblib")

st.title("Prediksi Nilai TKA Siswa")
st.markdown("Prediksi nilai TKA siswa berdasarkan jam belajar, kehadiran, dan bimbel")

jam_belajar =  st.slider(
	"Jam Belajar per Hari",
	0.0, 15.0, 5.0, 0.5
)

kehadiran = st.slider(
	"Presentase kehadiran (%)",
	10, 100, 10
)

bimbel = st.pills(
	"Mengikuti Bimbel?",
	["ya","tidak"],
	default = "ya"
)

if st.button("prediksi", type="primary"):
	data_baru = pd.DataFrame([[jam_belajar,kehadiran,bimbel]], columns=["jam_belajar_per_hari","persen_kehadiran","bimbel"])
	hasil = model.predict(data_baru)[0]
	hasil = np.clip(hasil,0,100)
	
	st.success(f"model memprediksi : **{hasil:.0f}**")
	st.balloons()

st.divider()
st.caption("dibuat oleh Nadya Nurjzillani")