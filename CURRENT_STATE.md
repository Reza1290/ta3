# CURRENT_STATE.md — Snapshot Riset, Infrastruktur & Progress TA3

> **Tujuan File Ini:** Memberikan konteks utuh kepada setiap AI Agent (Antigravity, Claude Code, Codex) dan peneliti kolaborator mengenai posisi riset saat ini, angka data yang sah, lokasi aset cloud/server, serta pekerjaan yang sudah selesai maupun yang masih terbuka.

---

## 1. Pemisahan 2 Jalur Riset (Wajib Dipahami Agent)

| Jalur | Fokus & Scope | Kelas Target | Status |
| :--- | :--- | :--- | :--- |
| **A. Paper Jurnal (Prioritas Saat Ini)** | Ablasi Dual-ROI (**Model A** visual tanpa KD-Tree vs **Model B** otomatis cKDTree $D_{\min}$) + ViT Ensemble (*Swin-S+MHA, Swin-Small, ViT-B/16*) + Clinical Triage Gate ($\tau = 0.70$). **TANPA CEJ & TANPA istilah "Multimodal AI".** | **2 Kelas (Biner):** `Contact` (0) vs `Independent` (1) | Hasil Test Set 70:15:15 sudah ada; notebook Kaggle masih perlu disinkronkan dari 80:10:10 ke 70:15:15. |
| **B. Tugas Akhir / TA (Prototype Lanjutan)** | Pipeline hierarkis Stage 1 $\rightarrow$ Stage 2 **CEJ 4-Kelas** + Web Validasi Dokter (`mycbct.web.id`) + Web CDSS (`m3-m2-cdss-app`) + Pengujian DICOM Klinis (`runners/`). | **4 Kelas CEJ:** `Independent`, `Above_CEJ`, `At_CEJ`, `Below_CEJ` | Web Validasi Dokter live; Stage 2 Canonical ViT-B/16 (5-Fold CV) & uji DICOM pasien Pratiwi selesai di `runners/`. |
| **C. `projects/m3-m2-rebuild/`** | Pipeline independen dengan *physical-FOV* & *provenance tracking* ketat (`PROVISIONAL_NOT_CLINICALLY_VALIDATED`). | 4 Kelas CEJ | Berjalan independen; jangan mencampur output-nya ke `data/` shared. |

---

## 2. Angka Kohort & Hasil Benchmark Terbaru (Verified)

### Sumber Dataset
* **ToothFairy2 (3D CBCT + Mask FDI):** `287` volume unik (`case_id`) yang memiliki pasangan M2–M3 (`17-18`, `27-28`, `37-38`, `47-48`).
  *(Catatan: angka "283 pasien" di beberapa catatan diskusi lama adalah salah jumlah dari $201 + 43 + 43 = 287$).*
* **Master Manifest (`data/manifests/dataset_4class_manifest.csv`):** **720 pasangan ROI** (`423 Contact + 17 Resorption + 280 Independent`).
* **Kohort Biner Paper (`data/processed/toothfairy_binary_labels.csv`):** **703 pasangan ROI** (`423 Contact + 280 Independent`; 17 kasus *Resorption* disisihkan dari klasifikasi kontak standar). *(Angka "704" di draft lama adalah typo dari 703).*

### Split Pasien 70 : 15 : 15 (Seed = 42, Zero Data Leakage)
* **Train (70%):** 201 pasien $\rightarrow$ **493 ROI** (70.1%)
* **Val (15%):** 43 pasien $\rightarrow$ **108 ROI** (15.4%)
* **Test (15%):** 43 pasien $\rightarrow$ **102 ROI** (14.5%)
* **Total:** **287 pasien** $\rightarrow$ **703 ROI**

### Hasil Evaluasi Test Set 70:15:15 ($N = 102$ ROI, Ensemble Frozen Weights)

| Metrik (102 Data Uji) | Model B (cKDTree Baseline) | Model A (Visual / Tanpa KD-Tree) | Selisih |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **70.59%** (72/102) | **64.71%** (66/102) | **+5.88%** |
| **Macro-F1** | **70.58%** | **64.03%** | **+6.55%** |
| **Macro-AUC** | **80.77%** | **72.77%** | **+8.00%** |
| **Triage Selective Acc ($\tau \ge 0.70$)** | **81.97%** (61/102 auto) | **73.33%** (60/102 auto) | **+8.64%** |

> [!IMPORTANT]
> Label awal pada `dataset_4class_manifest.csv` dan `toothfairy_binary_labels.csv` berstatus `heuristic_pseudo` (`PROVISIONAL_NOT_CLINICALLY_VALIDATED`) dan sedang divalidasi oleh klinisi melalui aplikasi `mycbct.web.id`.

### Temuan Penting dari Sesi Antigravity Lain (`54ccded8` & `runners/`)
* **Segmentasi ToothFairy2 + Uji DICOM Pasien Nyata (`runners/test_dicom_aligned.py`, `runners/test_pratiwi_cej.py`):**
  * Pasien klinis RSGM (`Ny. PRATIWI SISWI DIANA`, `data/DICOMM/output_aligned/volume.mha` & `pred_fdi_mask.mha`) telah disegmentasi menggunakan **PlainConvUNet ToothFairy2** (mendeteksi 29 gigi) dan diuji end-to-end pada 4 kuadran (`17-18`, `27-28`, `37-38`, `47-48`) beserta estimasi angulasi (`67.0°`, `89.8°`, `12.2°`).
  * Bug orientasi sumbu Z & `ax.contour(..., origin="upper")` telah diperbaiki pada skrip visualisasi di `runners/`.
* **Stage 2 Canonical CEJ ViT-B/16 (`runners/train_stage2_canonical.py`):**
  * Setelah koreksi polaritas sumbu Z pada rahang atas/bawah, 5-Fold CV pada $N = 408$ kasus kontak (`data/custom/gemini-3.8/stage2_canonical_labels.csv`) mencapai **Accuracy 96.81%**, **Macro-F1 = 0.9236 ± 0.0679** (`Above_CEJ` F1 0.9814, `At_CEJ` F1 0.9091, `Below_CEJ` F1 0.8810).

---

## 3. Peta Infrastruktur, Cloud & Deployment

| Komponen | Lokasi / URL | Status & Catatan |
| :--- | :--- | :--- |
| **GitHub Parent Repo** | `https://github.com/Reza1290/ta3` | Submodules sudah HTTPS (`.gitmodules`); ada `setup_workspace.ps1` (Windows) & `setup_linux.sh` (Linux/macOS). |
| **GitHub Riset** | `https://github.com/Reza1290/m3-m2-experiments` | CLI `train_ensemble_binary.py` & `evaluate_ensemble_binary.py` mendukung `--train-ratio 0.70 --val-ratio 0.15 --roi model_b\|model_a`. |
| **Web Validasi Dokter** | `https://mycbct.web.id` (`lenovo` port `8501`) | Service `m3m2-streamlit.service` aktif. Sudah support layout horizontal **Sagittal \| Coronal \| Axial** + toggle checkbox **Nomor FDI**. |
| **Web Dokumentasi Peneliti** | `https://docs.mycbct.web.id` (`lenovo` port `8502`) | File statis `docs/index.html` bergaya GitHub Docs, berisi setup portabel, prompt AI Agent, dan state Kaggle. |
| **Kaggle Notebook** | `reza1290/m3-m2-paper-reproduction` | **Private.** Status `COMPLETE` (GPU T4). *Catatan: masih memakai split `80:10:10` (`patient_splits_seed42.json`), belum di-update ke `70:15:15` + komparasi Model A vs B.* |
| **Kaggle Dataset** | `reza1290/m3-m2-cbct-crops` | **Private.** Berisi 2D crops Model A & B + manifests. |
| **Hugging Face Hub** | `Reza1290/m3-m2-cbct-crops` & `Reza1290/m3-m2-vit-ensemble-weights` | **Private.** Menyimpan mirror dataset & 5 checkpoint `.pth`. |
| **Server Lenovo** | SSH alias `lenovo` (`192.168.2.251`, user `mrezam`) | Terhubung via Cloudflare Tunnel (`m3-m2-doctor-review`). |

---

## 4. Pekerjaan Terbuka (*Open Backlog / Next Steps*)

1. **Sinkronisasi Kaggle Notebook:** Update `reza1290/m3-m2-paper-reproduction` agar memakai split **70:15:15** (493 / 108 / 102), menampilkan komparasi **Model B vs Model A**, dan membaca `HF_TOKEN` dari **Kaggle Secrets** (tanpa token hardcode).
2. **Permintaan Pembimbing (Bu Nana) yang Belum Dibangun:**
   * **Pipeline Lanjutan Angulasi & Kedalaman (Winter's / Pell & Gregory):** Klasifikasi angulasi (*Mesioangular, Horizontal, Vertical, Distoangular*) dan kedalaman (*Level A/B/C*) setelah tahap `Contact` vs `Independent` (saat ini lanjutan yang ada baru CEJ 4-kelas).
   * **Live ToothFairy2 Segmentation Inference (nnU-Net) di Paket Utama:** Saat ini segmentasi otomatis `PlainConvUNet` ToothFairy2 baru dijalankan terpisah (menghasilkan `pred_fdi_mask.mha` untuk uji DICOM di `runners/`), belum terintegrasi sebagai modul runner langsung di dalam `projects/m3-m2-experiments/src/`.
   * **Akses Kolaborator Server PENS:** Pastikan akses repo/dataset/weights sudah dibagikan ke akun Bu Nana (`nana@pens.ac.id`) jika ingin dijalankan di GPU PENS.
3. **Finalisasi Validasi Klinis:** Mengumpulkan hasil review dokter dari `https://mycbct.web.id` (`reviews_output/`) untuk menggantikan status `PROVISIONAL_NOT_CLINICALLY_VALIDATED`.
