import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Music Recommendation System",
    page_icon="🎧",
    layout="wide"
)

# ==============================
# LOAD MODEL & DATA
# ==============================
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
feature_columns = joblib.load("feature_columns.pkl")
df = joblib.load("spotify_data.pkl")

# ==============================
# REKONSTRUKSI FITUR (ANTI ERROR)
# ==============================
if 'duration_ms_log' in feature_columns and 'duration_ms_log' not in df.columns:
    df['duration_ms_log'] = np.log1p(df['duration_ms'])

if 'tempo_norm' in feature_columns and 'tempo_norm' not in df.columns:
    df['tempo_norm'] = (df['tempo'] - df['tempo'].min()) / (df['tempo'].max() - df['tempo'].min())

if 'loudness_norm' in feature_columns and 'loudness_norm' not in df.columns:
    df['loudness_norm'] = (df['loudness'] - df['loudness'].min()) / (df['loudness'].max() - df['loudness'].min())

# ==============================
# HITUNG CLUSTER UNTUK DATASET
# ==============================
X_all = df[feature_columns]
X_all_scaled = scaler.transform(X_all)
df["cluster"] = kmeans.predict(X_all_scaled)

# ==============================
# HEADER
# ==============================
st.markdown(
    """
    <h1 style='text-align: center;'>🎧 Music Recommendation System</h1>
    <p style='text-align: center; font-size:18px;'>
    Rekomendasi lagu berdasarkan kemiripan karakteristik audio menggunakan Machine Learning
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ==============================
# SIDEBAR INPUT
# ==============================
st.sidebar.header("🎚️ Audio Feature Input")

input_data = {}
for feature in feature_columns:
    input_data[feature] = st.sidebar.slider(
        feature.capitalize(),
        0.0, 1.0, 0.5, 0.01
    )

input_df = pd.DataFrame([input_data])

# ==============================
# PREDIKSI CLUSTER
# ==============================
scaled_input = scaler.transform(input_df)
cluster = kmeans.predict(scaled_input)[0]

# ==============================
# MAIN RESULT
# ==============================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📌 Hasil Analisis")
    st.success(f"Lagu ini termasuk ke dalam **Cluster {cluster}**")

    cluster_desc = {
        0: "🎵 Lagu dengan karakteristik lebih santai dan stabil.",
        1: "🔥 Lagu dengan energi tinggi dan ritme kuat."
    }

    st.info(cluster_desc.get(cluster, "Karakteristik cluster tidak tersedia."))

with col2:
    st.subheader("📊 Visualisasi PCA 2D")

    X_vis = df[feature_columns]
    X_vis_scaled = scaler.transform(X_vis)
    X_vis_pca = pca.transform(X_vis_scaled)

    df_plot = df.copy()
    df_plot["PC1"] = X_vis_pca[:, 0]
    df_plot["PC2"] = X_vis_pca[:, 1]

    input_pca = pca.transform(scaled_input)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(
        df_plot["PC1"],
        df_plot["PC2"],
        c=df_plot["cluster"],
        alpha=0.3
    )

    ax.scatter(
        input_pca[0][0],
        input_pca[0][1],
        color="red",
        s=120,
        marker="X",
        label="Input Lagu"
    )

    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")
    ax.legend()
    st.pyplot(fig)

# ==============================
# RECOMMENDATION
# ==============================
st.divider()
st.subheader("🎶 Rekomendasi Lagu Serupa")

recommendations = (
    df[df["cluster"] == cluster]
    .sample(5, random_state=42)
    [["track_name", "artist_name", "danceability", "energy", "valence"]]
)

st.dataframe(recommendations, use_container_width=True)

# ==============================
# FOOTER
# ==============================
st.markdown(
    """
    <hr>
    <p style='text-align:center; color:gray;'>
    Dibangun menggunakan Streamlit • K-Means Clustering • Spotify Audio Features
    </p>
    """,
    unsafe_allow_html=True
)
