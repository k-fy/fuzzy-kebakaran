# fuzzy-kebakaran

Sistem peringatan dini tingkat keparahan kebakaran hutan berbasis **Hybrid FCM–ANFIS (Takagi-Sugeno-Kang orde-1)**, ditampilkan sebagai web app Streamlit dengan peta cuaca real-time.

Pengguna cukup klik titik di peta. Aplikasi mengambil data cuaca terkini dari Open-Meteo, memprediksi nilai **Fire Weather Index (FWI)**, lalu mengklasifikasikannya ke dalam empat tingkat keparahan beserta rekomendasi tindakan.

## Fitur

- **Peta interaktif fullscreen**
- **Data cuaca real-time*
- **Mode input manual**, untuk mengisi suhu, kelembapan, angin, dan curah hujan sendiri (berguna untuk simulasi skenario).
- **Prediksi FWI + klasifikasi keparahan**, lengkap dengan gauge berwarna dan rekomendasi status (Aman / Waspada / Siaga / Bahaya).
- **Detail inferensi fuzzy**: bobot ternormalisasi (w̄), output, dan kontribusi tiap aturan ANFIS bisa dilihat lewat toggle.

## Input model

| Fitur | Keterangan | Satuan |
|---|---|---|
| `Temperature` | Suhu udara (2 m) | °C |
| `RH` | Kelembapan relatif | % |
| `Ws` | Kecepatan angin (10 m) | km/jam |
| `Rain` | Curah hujan | mm |

## Klasifikasi keparahan

| FWI | Tingkat | Status |
|---|---|---|
| < 5.2 | Rendah (Low) | Aman |
| 5.2 – 11.2 | Sedang (Moderate) | Waspada |
| 11.2 – 21.3 | Tinggi (High) | Siaga |
| ≥ 21.3 | Sangat Tinggi (Extreme) | Bahaya |

## Cara kerja model

1. **Fuzzy C-Means (FCM)** mengelompokkan data latih untuk menentukan pusat (`centers`) dan lebar (`sigmas`) fungsi keanggotaan Gaussian. Setiap klaster menjadi satu aturan fuzzy. Model saat ini memakai **2 aturan**.
2. **ANFIS TSK orde-1** menghitung derajat keanggotaan tiap input, lalu firing strength tiap aturan (perkalian Gaussian, dihitung di ruang log agar stabil secara numerik). Firing strength kemudian dinormalisasi, dan output akhir adalah rata-rata tertimbang dari output linear tiap aturan (`theta`, 5 parameter per aturan: 4 koefisien + bias).
3. Nilai FWI hasil prediksi dipotong di 0 lalu dipetakan ke tingkat keparahan.

Artefak model tersimpan di `model_fcm_anfis.pkl` (dictionary berisi array NumPy):

| Key | Isi |
|---|---|
| `centers`, `sigmas` | Parameter premis Gaussian, shape `(2, 4)` |
| `theta` | Parameter konsekuen, shape `(2, 5)` |
| `features` | Urutan fitur input |
| `x_min`, `x_rng` | Parameter normalisasi min-max input |
| `y_min`, `y_rng` | Parameter denormalisasi output FWI |
| `severity_bins`, `severity_labels` | Batas dan label kelas keparahan |

## Struktur repo

```
fuzzy-kebakaran/
├── app.py               # aplikasi Streamlit (UI, ambil data cuaca, inferensi ANFIS)
├── model_fcm_anfis.pkl  # artefak model hasil training FCM-ANFIS
├── config.toml          # tema Streamlit (light, aksen merah)
└── README.md
```

## Instalasi & menjalankan

Butuh **Python 3.10+** dan **Streamlit ≥ 1.39**, karena layout panel melayang memakai `st.container(key=...)`.

```bash
git clone https://github.com/k-fy/fuzzy-kebakaran.git
cd fuzzy-kebakaran

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install "streamlit>=1.39" streamlit-folium folium numpy pandas matplotlib requests

streamlit run app.py
```

Aplikasi akan terbuka di `http://localhost:8501`.

> **Catatan tema:** Streamlit membaca konfigurasi dari `.streamlit/config.toml`. Supaya tema di `config.toml` terpakai, pindahkan dulu filenya:
> ```bash
> mkdir -p .streamlit && mv config.toml .streamlit/
> ```

## Penggunaan

1. Pilih sumber data di panel **Input** (kiri):
   - **Klik peta (real-time)**: klik lokasi di peta, dan data cuaca otomatis diambil. Tombol *Segarkan data cuaca* dipakai untuk mengambil ulang.
   - **Input manual**: isi keempat variabel cuaca secara langsung.
2. Lihat hasil di panel **Output** (kanan): ringkasan cuaca, prediksi FWI, tingkat keparahan, gauge, dan rekomendasi.
3. Aktifkan toggle **Detail inferensi aturan fuzzy** untuk melihat kontribusi tiap aturan.

## Tech stack

Python · Streamlit · Folium / streamlit-folium · NumPy · pandas · Matplotlib · Open-Meteo API
