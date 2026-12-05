import io
import pickle
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import folium
from streamlit_folium import st_folium

st.set_page_config(
    page_title="Early Warning Kebakaran Hutan (FCM-ANFIS)",
    page_icon=":material/local_fire_department:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# CSS: peta fullscreen + panel melayang
# (butuh Streamlit >= 1.39 untuk st.container(key=...))
# ==========================================
st.markdown("""
<style>
    header[data-testid="stHeader"] { display: none; }
    .stApp, [data-testid="stMain"] { overflow: hidden; }
    .block-container { padding: 0 !important; max-width: 100% !important; }

    /* ---- Peta sebagai latar penuh ---- */
    .st-key-peta_bg {
        position: fixed; inset: 0; z-index: 0;
    }
    .st-key-peta_bg iframe {
        width: 100vw !important; height: 100vh !important; border: 0;
    }

    /* ---- Bar judul (atas) ---- */
    .st-key-bar_judul {
        position: fixed; top: 16px; left: 3vw;
        width: 94vw !important; max-width: 94vw !important;
        height: auto !important; box-sizing: border-box;
        z-index: 1000;
        background: #484647; border-radius: 20px;
        padding: 16px 28px 20px 28px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }
    .st-key-bar_judul [data-testid="stMarkdownContainer"],
    .st-key-bar_judul [data-testid="stMarkdownContainer"] p,
    .st-key-bar_judul [data-testid="stElementContainer"] {
        margin: 0 !important; padding: 0 !important; height: auto !important;
    }
    .st-key-bar_judul .judul-t {
        display: flex; align-items: center; gap: 10px;
        color: #ffffff !important; font-size: 1.3rem; font-weight: 700; line-height: 1.4;
    }
    .st-key-bar_judul .judul-t svg { width: 24px; height: 24px; fill: #ffffff; flex-shrink: 0; }
    .st-key-bar_judul .judul-s {
        color: #d6d6d6 !important; font-size: 0.85rem; line-height: 1.5; margin-top: 4px;
        padding-left: 34px;
    }

    /* ---- Panel kiri (input) & kanan (output) ---- */
    .st-key-panel_input, .st-key-panel_output {
        position: fixed; top: 112px; z-index: 1000;
        background: #f5f5f5;
        border-radius: 16px; padding: 10px;
        max-height: calc(100vh - 132px); overflow-y: auto;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
    }
    .st-key-panel_input  { left: 3%;  width: 320px; }
    .st-key-panel_output { right: 3%; width: 380px; }
    .st-key-panel_input [data-testid="stExpander"] details,
    .st-key-panel_output [data-testid="stExpander"] details {
        border-radius: 10px; overflow: hidden;
    }
    .st-key-panel_input [data-testid="stExpanderDetails"],
    .st-key-panel_output [data-testid="stExpanderDetails"] { padding: 12px 14px; }
    .st-key-panel_output [data-testid="stHorizontalBlock"] { gap: 0.5rem; }

    .st-key-panel_input, .st-key-panel_output { color-scheme: light; }
    .st-key-panel_input *, .st-key-panel_output * { color: #1a1a1a; }

    /* Header expander */
    .st-key-panel_input [data-testid="stExpander"] details,
    .st-key-panel_output [data-testid="stExpander"] details {
        background: #ffffff !important; border: 1px solid #cfcfcf !important;
    }
    .st-key-panel_input summary, .st-key-panel_output summary,
    .st-key-panel_input summary *, .st-key-panel_output summary * {
        background: #e4e4e4 !important; color: #1a1a1a !important;
    }
    /* Tombol */
    .st-key-panel_input button, .st-key-panel_output button {
        background: #ffffff !important; border: 1px solid #9a9a9a !important;
    }
    .st-key-panel_input button *, .st-key-panel_output button * { color: #1a1a1a !important; }
    /* Kode inline (koordinat, waktu) */
    .st-key-panel_input code, .st-key-panel_output code {
        background: #dcdcdc !important; color: #1a1a1a !important;
    }
    /* Input angka */
    .st-key-panel_input [data-baseweb="input"],
    .st-key-panel_input [data-baseweb="base-input"],
    .st-key-panel_input input {
        background: #ffffff !important; color: #1a1a1a !important;
    }
    /* Tabel */
    .st-key-panel_output [data-testid="stDataFrame"] { color-scheme: light; }

    .st-key-panel_input [data-testid="stMetricValue"],
    .st-key-panel_output [data-testid="stMetricValue"] { font-size: 1.4rem; }
    .st-key-panel_input [data-testid="stMetricLabel"] p,
    .st-key-panel_output [data-testid="stMetricLabel"] p { font-size: 0.8rem; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 1. UNPICKLER DINAMIS & LOAD ARTEFAK
# ==========================================
class DynamicDummyClass:
    pass


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return DynamicDummyClass


def extract_arrays_recursive(obj, found=None, prefix=""):
    if found is None:
        found = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            extract_arrays_recursive(v, found, f"{prefix}{k}.")
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            extract_arrays_recursive(v, found, f"{prefix}{k}.")
    elif isinstance(obj, (np.ndarray, list)):
        arr = np.asarray(obj)
        if arr.ndim >= 1 and np.issubdtype(arr.dtype, np.number):
            found[prefix.rstrip(".")] = arr
    return found


@st.cache_resource
def load_artefak(filepath="model_fcm_anfis.pkl"):
    with open(filepath, "rb") as f:
        obj = SafeUnpickler(f).load()

    arrays = extract_arrays_recursive(obj)
    scaler = obj.get("scaler") if isinstance(obj, dict) else getattr(obj, "scaler", None)
    mean = getattr(scaler, "mean_", None)
    scale = getattr(scaler, "scale_", None)
    c, sigma, consequent = None, None, None

    for path, arr in arrays.items():
        key = path.split(".")[-1].lower()
        if "mean" in key and arr.ndim == 1 and arr.shape[0] == 4:
            mean = arr
        elif ("scale" in key or "std" in key) and arr.ndim == 1 and arr.shape[0] == 4:
            scale = arr
        elif key in ["c", "centers", "center", "mu", "premise_c", "c_"] and arr.ndim == 2 and arr.shape[1] == 4:
            c = arr
        elif key in ["sigma", "sigmas", "widths", "width", "s", "premise_sigma", "sigma_"] and arr.ndim == 2 and arr.shape[1] == 4:
            sigma = arr
        elif key in ["consequent", "consequents", "theta", "params", "p", "weights", "w_consequent", "consequent_params"] and arr.ndim == 2 and (arr.shape[1] == 5 or arr.shape[0] == 5):
            consequent = arr

    return {
        "arrays": arrays,
        "scaler": scaler,
        "mean": np.asarray(mean, dtype=float) if mean is not None else None,
        "scale": np.asarray(scale, dtype=float) if scale is not None else None,
        "c": np.asarray(c, dtype=float) if c is not None else None,
        "sigma": np.asarray(sigma, dtype=float) if sigma is not None else None,
        "consequent": np.asarray(consequent, dtype=float) if consequent is not None else None,
    }


# ==========================================
# 2. DATA CUACA OPEN-METEO
# ==========================================
@st.cache_data(ttl=600)
def fetch_weather_from_coords(lat, lon):
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&current=temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m"
        f"&wind_speed_unit=kmh"
    )
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    data = resp.json()["current"]
    return {
        "temp": float(data["temperature_2m"]),
        "rh": float(data["relative_humidity_2m"]),
        "ws": float(data["wind_speed_10m"]),
        "rain": float(data["precipitation"]),
        "time": data["time"],
    }


# ==========================================
# 3. INFERENSI ANFIS & KLASIFIKASI FWI
# ==========================================
def predict_fwi(x_raw, params):
    if params["scaler"] is not None and hasattr(params["scaler"], "transform"):
        x_norm = params["scaler"].transform(x_raw)
    elif params["mean"] is not None and params["scale"] is not None:
        x_norm = (x_raw - params["mean"]) / params["scale"]
    else:
        x_norm = x_raw

    c, sigma, consequent = params["c"], params["sigma"], params["consequent"]
    diff = x_norm[:, None, :] - c[None, :, :]
    log_mu = -0.5 * ((diff / (sigma[None, :, :] + 1e-8)) ** 2)
    mu_matrix = np.exp(log_mu[0])
    log_w = np.sum(log_mu, axis=2)

    log_w_max = np.max(log_w, axis=1, keepdims=True)
    w = np.exp(log_w - log_w_max)
    w_bar = w / np.sum(w, axis=1, keepdims=True)

    n_rules = c.shape[0]
    x_ext = np.hstack([np.ones((1, 1)), x_norm])
    if consequent.shape[0] != n_rules and consequent.shape[1] == n_rules:
        consequent = consequent.T

    rule_outputs = (x_ext @ consequent.T)[0]
    fwi_pred = max(0.0, float(np.sum(w_bar[0] * rule_outputs)))
    return fwi_pred, w_bar[0], rule_outputs, mu_matrix


def classify_severity(fwi):
    if fwi < 5.2:
        return {"label": "Rendah (Low)", "status": "success", "rekomendasi": "Kondisi relatif aman. Kelembapan cukup tinggi dan potensi penyebaran api minimal."}
    elif fwi < 11.2:
        return {"label": "Sedang (Moderate)", "status": "info", "rekomendasi": "Waspada ringan. Api dapat menyala pada bahan bakar kering; hindari pembakaran terbuka."}
    elif fwi < 21.3:
        return {"label": "Tinggi (High)", "status": "warning", "rekomendasi": "Siaga. Potensi penyebaran api cepat; tingkatkan patroli area rawan."}
    else:
        return {"label": "Sangat Tinggi (Extreme)", "status": "error", "rekomendasi": "Bahaya ekstrem! Risiko kebakaran hebat dan sulit dikendalikan; aktifkan status siaga darurat penuh."}


# ==========================================
# 4. LOAD MODEL & STATE
# ==========================================
try:
    params = load_artefak("model_fcm_anfis.pkl")
except Exception as e:
    st.error(f"Gagal memuat `model_fcm_anfis.pkl`: {e}")
    st.stop()

if params["c"] is None or params["sigma"] is None or params["consequent"] is None:
    st.warning("Struktur nama atribut di `model_fcm_anfis.pkl` perlu dicocokkan:")
    info_rows = [{"Path": k, "Shape": str(v.shape)} for k, v in params["arrays"].items()]
    st.dataframe(pd.DataFrame(info_rows), use_container_width=True, hide_index=True)
    st.stop()

if "coords" not in st.session_state:
    st.session_state.coords = [-2.21, 113.92]  # Palangka Raya
if "weather" not in st.session_state:
    st.session_state.weather = {"temp": 31.0, "rh": 55.0, "ws": 12.0, "rain": 0.0, "time": "Default"}

# ==========================================
# 5. PETA (LATAR PENUH)
# ==========================================
with st.container(key="peta_bg"):
    m = folium.Map(location=st.session_state.coords, zoom_start=6, tiles="OpenStreetMap", zoom_control=False)
    folium.Marker(
        st.session_state.coords,
        popup=f"Titik Terpilih ({st.session_state.coords[0]:.4f}, {st.session_state.coords[1]:.4f})",
        icon=folium.Icon(color="red", icon="fire", prefix="fa"),
    ).add_to(m)
    map_data = st_folium(m, height=700, width=None, key="peta_cuaca", returned_objects=["last_clicked"])

if map_data and map_data.get("last_clicked"):
    clicked_lat = map_data["last_clicked"]["lat"]
    clicked_lon = map_data["last_clicked"]["lng"]
    if [clicked_lat, clicked_lon] != st.session_state.coords:
        st.session_state.coords = [clicked_lat, clicked_lon]
        try:
            st.session_state.weather = fetch_weather_from_coords(clicked_lat, clicked_lon)
        except Exception as e:
            st.session_state.weather_error = str(e)
        st.rerun()

# ==========================================
# 6. BAR JUDUL
# ==========================================
with st.container(key="bar_judul"):
    st.markdown(
        "<div class='judul-t'>"
        "<svg viewBox='0 0 24 24'><path d='M13.5 0.7c0.4 3.2-1.2 5.1-2.8 7-1.7 2-3.5 4-3.5 7.1 "
        "0 1.3 0.4 2.5 1 3.5-2-0.9-3.4-3-3.4-5.4 0-0.6 0.1-1.2 0.2-1.7C2.9 13 2 15.2 2 17.6 "
        "2 21.2 6.5 24 12 24s10-2.800 10-6.400c0-4.700-3.300-6.600-5.100-9.400-0.900-1.400-1.500-3-1.400-5.100 "
        "-1.300 0.700-2.200 1.800-2.700 3.100C14.200 4.300 14 2.300 13.500 0.700z'/></svg>"
        "<span>Sistem Peringatan Dini Tingkat Keparahan Kebakaran Hutan</span></div>"
        "<div class='judul-s'>Hybrid FCM &amp; ANFIS Orde-1 TSK dengan Peta Cuaca Real-Time</div>",
        unsafe_allow_html=True,
    )

# ==========================================
# 7. PANEL KIRI: INPUT (bisa ditutup)
# ==========================================
lat, lon = st.session_state.coords
w = st.session_state.weather

with st.container(key="panel_input"):
    with st.expander(":material/tune: Input", expanded=True):
        mode = st.radio(
            "Sumber data",
            ["Klik peta (real-time)", "Input manual"],
            label_visibility="collapsed",
        )

        if mode == "Klik peta (real-time)":
            st.caption("Klik titik mana saja pada peta untuk mengambil data cuaca terkini.")
            st.caption(f"Koordinat: `{lat:.4f}, {lon:.4f}`")
            if st.button("Segarkan data cuaca", use_container_width=True):
                try:
                    fetch_weather_from_coords.clear()
                    st.session_state.weather = fetch_weather_from_coords(lat, lon)
                    st.rerun()
                except Exception as e:
                    st.error(f"Gagal menyegarkan data: {e}")
            if st.session_state.get("weather_error"):
                st.error(f"Gagal mengambil data cuaca API: {st.session_state.pop('weather_error')}")
            temp_val, rh_val, ws_val, rain_val = w["temp"], w["rh"], w["ws"], w["rain"]
        else:
            temp_val = st.number_input("Suhu Udara (°C)", -5.0, 55.0, float(w["temp"]), 0.5)
            rh_val = st.number_input("Kelembapan Relatif / RH (%)", 5.0, 100.0, float(w["rh"]), 1.0)
            ws_val = st.number_input("Kecepatan Angin (km/jam)", 0.0, 120.0, float(w["ws"]), 0.5)
            rain_val = st.number_input("Curah Hujan (mm)", 0.0, 300.0, float(w["rain"]), 0.1)

# ==========================================
# 8. HITUNG PREDIKSI
# ==========================================
x_input = np.array([[temp_val, rh_val, ws_val, rain_val]], dtype=float)
fwi_val, w_bar, rule_outputs, mu_matrix = predict_fwi(x_input, params)
sev = classify_severity(fwi_val)

# ==========================================
# 9. PANEL KANAN: OUTPUT (bisa ditutup)
# ==========================================
with st.container(key="panel_output"):
    with st.expander(":material/analytics: Output", expanded=True):
        st.caption(f"Koordinat: `{lat:.4f}, {lon:.4f}` | Update: `{w['time']}`")

        a1, a2 = st.columns(2)
        a1.metric("Suhu", f"{temp_val:.1f} °C")
        a2.metric("Kelembapan", f"{rh_val:.0f} %")
        a3, a4 = st.columns(2)
        a3.metric("Angin", f"{ws_val:.1f} km/jam")
        a4.metric("Curah Hujan", f"{rain_val:.1f} mm")

        st.divider()
        b1, b2 = st.columns([1, 1.4])
        b1.metric("Prediksi FWI", f"{fwi_val:.2f}")
        b2.metric("Tingkat Keparahan", sev["label"])

        status_style = {
            "success": ("Status Aman", "#d9f5e3", "#1e8449"),
            "info": ("Status Waspada", "#dcecfa", "#2471a3"),
            "warning": ("Status Siaga", "#fdebd0", "#d68910"),
            "error": ("Status Bahaya", "#fadbd8", "#c0392b"),
        }
        s_title, s_bg, s_border = status_style[sev["status"]]
        st.markdown(
            f"<div style='background:{s_bg};border-left:6px solid {s_border};"
            f"border-radius:8px;padding:10px 14px;color:#1a1a1a;font-size:0.9rem;'>"
            f"<b>{s_title}:</b> {sev['rekomendasi']}</div>",
            unsafe_allow_html=True,
        )

        fig, ax = plt.subplots(figsize=(5, 1.2))
        fig.patch.set_alpha(0)
        batas = [0, 5.2, 11.2, 21.3, 45.0]
        warna = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c"]
        label_zona = ["Rendah", "Sedang", "Tinggi", "Ekstrem"]
        for i in range(4):
            ax.barh(0, batas[i + 1] - batas[i], left=batas[i], height=0.5,
                    color=warna[i], alpha=0.85, edgecolor="white")
            ax.text((batas[i] + batas[i + 1]) / 2, 0, label_zona[i], ha="center", va="center",
                    color="white", fontsize=7, fontweight="bold")
        posisi_marker = min(fwi_val, 44.5)
        ax.plot(posisi_marker, 0.35, marker="v", markersize=10, color="black")
        ax.text(posisi_marker, 0.52, f"FWI: {fwi_val:.2f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
        ax.set_xlim(0, 45)
        ax.set_ylim(-0.35, 0.85)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
        plt.close(fig)
        st.image(buf, use_container_width=True)

        # Streamlit tidak mengizinkan expander di dalam expander, jadi pakai toggle
        if st.toggle("Detail inferensi aturan fuzzy (ANFIS)"):
            df_rules = pd.DataFrame({
                "Aturan": [f"Rule {i+1}" for i in range(len(w_bar))],
                "Bobot (w̄)": [f"{x*100:.2f}%" for x in w_bar],
                "Output (f_i)": [f"{o:.3f}" for o in rule_outputs],
                "Kontribusi": [f"{x*o:.3f}" for x, o in zip(w_bar, rule_outputs)],
            })
            st.dataframe(df_rules, use_container_width=True, hide_index=True)