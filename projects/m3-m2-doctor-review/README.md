# CBCT M2–M3 & CEJ Doctor Validation App

Aplikasi web interaktif berbasis Streamlit untuk dokter gigi / spesialis radiologi kedokteran gigi (`drg. / Sp.RKG`) memvalidasi hasil klasifikasi manual pada dua dataset:

1. **M2–M3 Relationship Classification (3-Kelas):** `Independent`, `Contact`, `Resorption` (`data/processed/toothfairy_classified_labels.csv`, 720 kasus).
2. **CEJ Level Classification (4-Kelas):** `Independent`, `Above_CEJ`, `At_CEJ`, `Below_CEJ` (`data/processed/m2_m3_cej_4class_labels.csv`, 720 kasus).

## Fitur Utama
- **True / False + Koreksi Kelas:** Dokter dapat menandai klasifikasi awal sebagai **TRUE (Benar)** atau **FALSE (Salah)** dan langsung memilih kelas koreksi beserta catatan klinis.
- **Blinded Mode (Opsional):** Menyembunyikan label awal agar penilaian dokter bebas bias (*clinical best practice*).
- **Windowing Radiologi:** Pengaturan *Brightness*, *Contrast*, dan *Invert Grayscale* secara *real-time* pada ROI sagital 224×224.
- **Statistik & Ekspor CSV:** Matriks kesesuaian (*confusion matrix*) dan tombol unduh CSV hasil validasi.

## Menjalankan Secara Lokal
```powershell
cd projects\m3-m2-doctor-review
streamlit run app.py
```

## Deploy ke Cloud Gratis
Aplikasi ini **tidak membutuhkan volume 3D mentah (126 GB)** — hanya membutuhkan 2D ROI crops (`~138 MB` `.npy` atau `~12.7 MB` `.png`) dan CSV label (`< 1 MB`) yang sudah ada di Git (`data/processed/`).

Opsi hosting gratis:
1. **Streamlit Community Cloud** (Gratis, langsung dari GitHub repo ini, arahkan *Main file path* ke `projects/m3-m2-doctor-review/app.py`).
2. **Hugging Face Spaces (Streamlit SDK)** (Gratis 2 vCPU / 16 GB RAM, support file >100 MB via Git LFS).
