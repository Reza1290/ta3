"""Interactive Clinical Validation App for M2-M3 & CEJ CBCT Classifications.

Allows dentists / oral radiologists (drg. / Sp.RKG) to review pre-labeled
2D sagittal CBCT ROIs, inspect 3D/MPR volumes, mark each classification as
True or False, and allows researchers to curate custom dataset presets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from data_service import (
    TASK_CONFIG,
    get_doctor_reviews_path,
    has_seen_tour,
    load_all_doctor_reviews,
    load_reviews,
    load_sagittal_image,
    load_task_dataset,
    mark_tour_seen,
    normalize_doctor_id,
    resolve_data_root,
    save_review_entry,
)
from preset_service import (
    delete_preset,
    get_active_preset_id,
    list_presets,
    load_preset,
    load_split_map,
    save_preset,
    set_active_preset_id,
)
from volume_3d import (
    HAS_3D_DEPS,
    build_3d_figure,
    extract_tooth_traces,
    find_3d_case_paths,
    load_3d_volume_and_mask,
    render_mpr_slice,
)

APP_DIR = Path(__file__).resolve().parent
REVIEWS_DIR = APP_DIR / "reviews_output"
PRESETS_DIR = APP_DIR / "presets"

st.set_page_config(
    page_title="CBCT M2–M3 & CEJ Doctor Validation",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle UI polish
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 10px;
        padding: 10px 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dataset(task_key: str, data_root_str: str) -> pd.DataFrame:
    df = load_task_dataset(task_key, Path(data_root_str))
    split_map = load_split_map(Path(data_root_str))
    if split_map:
        df["split"] = df["case_key"].map(split_map).fillna("unassigned")
    else:
        df["split"] = "unassigned"
    return df


@st.cache_resource(max_entries=10, show_spinner="Memuat volume CBCT 3D & mask...")
def get_3d_bundle(case_id: str, data_root_str: str, m2_fdi: int, m3_fdi: int, full_volume: bool = False):
    return load_3d_volume_and_mask(case_id, Path(data_root_str), m2_fdi, m3_fdi, full_volume=full_volume)


@st.cache_resource(max_entries=15, show_spinner="Menyiapkan mesh 3D...")
def get_cached_tooth_traces(
    case_id: str,
    data_root_str: str,
    m2_fdi: int,
    m3_fdi: int,
    include_context: bool = False,
):
    bundle = get_3d_bundle(case_id, data_root_str, m2_fdi, m3_fdi, full_volume=include_context)
    if bundle is None:
        return None
    return extract_tooth_traces(bundle, m2_fdi, m3_fdi, include_context=include_context)


@st.fragment
def render_3d_mpr_fragment(
    c_id: str,
    data_root_str: str,
    m2_id: int,
    m3_id: int,
    default_sag: int,
    cej_z_val: Optional[int],
) -> None:
    """Isolated fragment so sliding Sagittal/Coronal/Axial never reruns the whole page."""
    c_opt1, c_opt2, c_opt3, c_opt4 = st.columns(4)
    show_mask_3d = c_opt1.checkbox("Overlay Mask", value=True, key="mpr_mask")
    show_fdi_3d = c_opt2.checkbox("Nomor FDI", value=True, key="mpr_fdi")
    crop_roi_3d = c_opt3.checkbox("Zoom M2–M3", value=True, key="mpr_crop")
    show_plane_3d = c_opt4.checkbox("Bidang di 3D", value=True, key="mpr_plane")

    bundle = get_3d_bundle(c_id, data_root_str, m2_id, m3_id, full_volume=not crop_roi_3d)
    if bundle is None:
        st.warning(f"Mask 3D untuk FDI {m2_id}/{m3_id} pada `{c_id}` tidak ditemukan.")
        return

    tooth_traces = get_cached_tooth_traces(
        c_id, data_root_str, m2_id, m3_id, include_context=not crop_roi_3d
    )
    z_dim, y_dim, x_dim = bundle.get("full_shape", bundle["vol"].shape)
    z0, z1, y0, y1, x0, x1 = bundle["bbox"]

    st.markdown("##### 📐 Irisan Multiplanar: Sagittal (X) | Coronal (Y) | Axial (Z)")
    sag_min = x0 if crop_roi_3d else 0
    sag_max = (x1 - 1) if crop_roi_3d else (x_dim - 1)
    sag_init = int(np.clip(default_sag, sag_min, sag_max))

    cor_min = y0 if crop_roi_3d else 0
    cor_max = (y1 - 1) if crop_roi_3d else (y_dim - 1)

    ax_min = z0 if crop_roi_3d else 0
    ax_max = (z1 - 1) if crop_roi_3d else (z_dim - 1)
    ax_default = cej_z_val if cej_z_val is not None else (ax_min + ax_max) // 2

    col_sag, col_cor, col_ax = st.columns(3)

    with col_sag:
        sag_idx = st.slider(
            f"Sagittal (X) — Def: #{default_sag}",
            min_value=sag_min,
            max_value=sag_max,
            value=sag_init,
            key=f"sag_slider_{c_id}_{m2_id}_{m3_id}_{crop_roi_3d}",
        )
        st.session_state["active_sag_idx"] = sag_idx
        sag_img = render_mpr_slice(
            bundle,
            "sagittal",
            sag_idx,
            m2_id,
            m3_id,
            crop_to_roi=crop_roi_3d,
            show_mask=show_mask_3d,
            show_fdi_labels=show_fdi_3d,
            brightness=float(st.session_state["brightness"]),
            contrast=float(st.session_state["contrast"]),
            invert=bool(st.session_state["invert_gray"]),
        )
        st.image(
            sag_img,
            caption=f"Sagittal #{sag_idx} (Δ {sag_idx - default_sag:+d})",
            width="stretch",
        )

    with col_cor:
        cor_idx = st.slider(
            "Coronal (Y)",
            cor_min,
            cor_max,
            (cor_min + cor_max) // 2,
            key=f"cor_{c_id}_{crop_roi_3d}",
        )
        st.image(
            render_mpr_slice(
                bundle,
                "coronal",
                cor_idx,
                m2_id,
                m3_id,
                crop_to_roi=crop_roi_3d,
                show_mask=show_mask_3d,
                show_fdi_labels=show_fdi_3d,
                brightness=float(st.session_state["brightness"]),
                contrast=float(st.session_state["contrast"]),
                invert=bool(st.session_state["invert_gray"]),
            ),
            caption=f"Coronal #{cor_idx}",
            width="stretch",
        )

    with col_ax:
        ax_idx = st.slider(
            "Axial (Z)",
            ax_min,
            ax_max,
            int(np.clip(ax_default, ax_min, ax_max)),
            key=f"ax_{c_id}_{crop_roi_3d}",
        )
        st.image(
            render_mpr_slice(
                bundle,
                "axial",
                ax_idx,
                m2_id,
                m3_id,
                crop_to_roi=crop_roi_3d,
                show_mask=show_mask_3d,
                show_fdi_labels=show_fdi_3d,
                brightness=float(st.session_state["brightness"]),
                contrast=float(st.session_state["contrast"]),
                invert=bool(st.session_state["invert_gray"]),
            ),
            caption=f"Axial #{ax_idx}",
            width="stretch",
        )

    fig_3d = build_3d_figure(
        bundle,
        m2_id,
        m3_id,
        sagittal_x=sag_idx,
        show_slice_plane=show_plane_3d,
        cached_traces=tooth_traces,
        full_extent=not crop_roi_3d,
    )
    fig_3d.update_layout(height=360)
    st.plotly_chart(fig_3d, width="stretch")


def init_state() -> None:
    qp_doc = str(st.query_params.get("doc", "")).strip()
    qp_task = str(st.query_params.get("task", "m2m3")).strip()
    qp_preset = str(st.query_params.get("preset", "")).strip() or None

    defaults = {
        "doctor_name": qp_doc,
        "task_key": qp_task if qp_task in ("m2m3", "cej") else "m2m3",
        "preset_choice": qp_preset,
        "case_pos": 0,
        "false_mode": False,
        "view_mode": "2d",
        "doc_page": "review",
        "tour_step": None,
        "tour_initialized_for": "",
        "brightness": 0.0,
        "contrast": 1.0,
        "invert_gray": False,
        "preset_selected_keys": None,
        "preset_excluded_keys": set(),
        "admin_curate_pos": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _build_preset_options(saved_presets: List[Dict[str, object]], active_preset_id: Optional[str]):
    preset_options: List[Optional[str]] = [None] + [str(p["preset_id"]) for p in saved_presets]
    preset_labels: Dict[Optional[str], str] = {None: "Semua Kasus (720)"}
    for p in saved_presets:
        pid = str(p["preset_id"])
        tag = " ★ Aktif" if pid == active_preset_id else ""
        preset_labels[pid] = f"{p['name']} ({p['count']}){tag}"
    return preset_options, preset_labels


def render_doctor_login_gate(
    saved_presets: List[Dict[str, object]],
    active_preset_id: Optional[str],
) -> None:
    """Step-by-step onboarding: doctor initials, task, and dataset preset (no password)."""
    preset_options, preset_labels = _build_preset_options(saved_presets, active_preset_id)
    default_preset_idx = (
        preset_options.index(active_preset_id) if active_preset_id in preset_options else 0
    )

    _, center, _ = st.columns([1, 1.6, 1])
    with center:
        st.title("🦷 Validasi Klinis CBCT")
        st.caption("Sistem Pendukung Keputusan Klinis Relasi Gigi M2–M3 & Level CEJ")

        with st.expander("👋 Panduan Singkat Cara Penggunaan (Untuk Dokter)", expanded=True):
            st.markdown(
                """
                1. **Isi Identitas (Inisial/Nama):** Tanpa password. Hasil Anda tersimpan terpisah agar tidak menimpa dokter lain.
                2. **Tinjau Citra (2D / 3D & Irisan):** Lihat ROI sagital 2D, atau buka mode **3D & Irisan** untuk memutar model 3D (**Biru = M2**, **Oranye = M3**) dan menggeser slice *Sagittal / Coronal / Axial*.
                3. **Beri Keputusan:** Klik **✅ TRUE** jika label sudah tepat, **❌ FALSE** untuk memilih kelas yang benar, atau **⏸️ Ragu / Lewati**.
                """
            )

        with st.form("doctor_credential_form", clear_on_submit=False):
            st.markdown("#### 1. Identitas Dokter / Reviewer")
            entered = st.text_input(
                "Nama / Inisial Dokter *",
                placeholder="Contoh: drg. Ani  |  drg. R. Pratama  |  admin (Mode Kurasi Preset)",
                help="Tanpa password. Nama berawalan `admin` membuka Mode Kurasi Preset.",
            )

            st.markdown("#### 2. Pilih Tugas Klasifikasi")
            task_options = {
                "m2m3": "1️⃣ M2–M3 Classification (3-Kelas: Independent / Contact / Resorption)",
                "cej": "2️⃣ CEJ Level Classification (4-Kelas: Independent / Above / At / Below CEJ)",
            }
            chosen_task = st.radio(
                "Tugas Klasifikasi",
                options=list(task_options.keys()),
                format_func=lambda k: task_options[k],
                label_visibility="collapsed",
            )

            st.markdown("#### 3. Pilih Dataset / Preset")
            chosen_preset = st.selectbox(
                "Dataset / Preset",
                options=preset_options,
                index=default_preset_idx,
                format_func=lambda k: preset_labels[k],
                label_visibility="collapsed",
            )

            submitted = st.form_submit_button("Masuk & Mulai Validasi ➡️", type="primary", width="stretch")
            if submitted:
                cleaned = entered.strip()
                if len(cleaned) < 2:
                    st.warning("Mohon isi minimal 2 karakter (contoh: `drg. Ani` atau `RP-01`).")
                else:
                    st.session_state["doctor_name"] = cleaned
                    st.session_state["task_key"] = chosen_task
                    st.session_state["preset_choice"] = chosen_preset
                    st.session_state["case_pos"] = 0
                    st.session_state["false_mode"] = False
                    st.query_params["doc"] = cleaned
                    st.query_params["task"] = chosen_task
                    if chosen_preset:
                        st.query_params["preset"] = chosen_preset
                    elif "preset" in st.query_params:
                        del st.query_params["preset"]
                    st.rerun()


def find_next_unreviewed(
    filtered_df: pd.DataFrame,
    task_reviews: pd.DataFrame,
    current_pos: int,
) -> Optional[int]:
    reviewed_keys = set(task_reviews["case_key"].tolist()) if not task_reviews.empty else set()
    n = len(filtered_df)
    if n == 0:
        return None
    for offset in range(1, n + 1):
        idx = (current_pos + offset) % n
        if filtered_df.iloc[idx]["case_key"] not in reviewed_keys:
            return idx
    return (current_pos + 1) % n


def render_admin_preset_curator(
    data_root: Path,
    saved_presets: List[Dict[str, object]],
    active_preset_id: Optional[str],
) -> None:
    """Admin-only workspace: left-right visual review to include/exclude cases into a preset."""
    st.markdown("### ⚙️ Mode Admin — Kurasi Preset Dataset (Visual Review)")
    st.caption(
        "Review gambar satu per satu (kiri-kanan) untuk menentukan apakah kasus **Masuk Preset** atau **Tidak**, "
        "atau gunakan filter massal / *stratified sampling* di bawah."
    )

    df_m2 = get_dataset("m2m3", str(data_root))[
        ["case_key", "case_id", "quadrant", "m2_fdi", "m3_fdi", "dmin_mm", "sagittal_slice", "class_name", "confidence", "crop_path_npy", "split"]
    ].rename(columns={"class_name": "m2m3_class", "confidence": "m2m3_conf"})
    df_cej = get_dataset("cej", str(data_root))[
        ["case_key", "class_name", "confidence", "findings", "image_path_png"]
    ].rename(columns={"class_name": "cej_class", "confidence": "cej_conf"})
    curation_df = df_m2.merge(df_cej, on="case_key", how="left")

    if st.session_state["preset_selected_keys"] is None:
        # Start empty or from active preset if available
        if active_preset_id:
            act_obj = load_preset(PRESETS_DIR, active_preset_id)
            st.session_state["preset_selected_keys"] = set(act_obj["case_keys"]) if act_obj else set()
        else:
            st.session_state["preset_selected_keys"] = set()

    inc_keys: set = st.session_state["preset_selected_keys"]
    exc_keys: set = st.session_state["preset_excluded_keys"]

    # Quick stats bar
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Dataset", len(curation_df))
    s2.metric("✅ Masuk Preset", len(inc_keys))
    s3.metric("❌ Dikeluarkan", len(exc_keys))
    s4.metric("⏳ Belum Diputuskan", max(0, len(curation_df) - len(inc_keys | exc_keys)))

    # Filters
    with st.expander("🔍 Filter & Pengambilan Otomatis (Stratified / 70-15-15)", expanded=False):
        fc1, fc2, fc3, fc4 = st.columns(4)
        splits_avail = sorted(curation_df["split"].unique().tolist())
        sel_splits = fc1.multiselect("Split", options=splits_avail, default=splits_avail, key="adm_splits")
        sel_m2 = fc2.multiselect(
            "Kelas M2–M3",
            options=sorted(curation_df["m2m3_class"].unique().tolist()),
            default=sorted(curation_df["m2m3_class"].unique().tolist()),
            key="adm_m2",
        )
        sel_cej = fc3.multiselect(
            "Kelas CEJ",
            options=sorted(curation_df["cej_class"].dropna().unique().tolist()),
            default=sorted(curation_df["cej_class"].dropna().unique().tolist()),
            key="adm_cej",
        )
        min_conf = fc4.slider("Min. Confidence", 0.0, 1.0, 0.0, 0.05, key="adm_conf")

        qa1, qa2, qa3, qa4 = st.columns([1.2, 1.2, 1.3, 1.3])
        with qa1:
            if st.button("✅ Masukkan Semua Hasil Filter", width="stretch"):
                keys_f = set(
                    curation_df[
                        (curation_df["split"].isin(sel_splits))
                        & (curation_df["m2m3_class"].isin(sel_m2))
                        & (curation_df["cej_class"].isin(sel_cej))
                        & (curation_df["m2m3_conf"] >= min_conf)
                    ]["case_key"].tolist()
                )
                st.session_state["preset_selected_keys"] = inc_keys | keys_f
                st.session_state["preset_excluded_keys"] = exc_keys - keys_f
                st.rerun()
        with qa2:
            if st.button("🧹 Reset Semua Pilihan", width="stretch"):
                st.session_state["preset_selected_keys"] = set()
                st.session_state["preset_excluded_keys"] = set()
                st.rerun()
        with qa3:
            target_n = st.number_input("Target Stratified", min_value=1, max_value=len(curation_df), value=min(505, len(curation_df)), step=5, label_visibility="collapsed")
        with qa4:
            if st.button(f"🎯 Auto-Pilih {int(target_n)} Kasus", width="stretch"):
                pool = curation_df[
                    (curation_df["split"].isin(sel_splits))
                    & (curation_df["m2m3_class"].isin(sel_m2))
                    & (curation_df["cej_class"].isin(sel_cej))
                    & (curation_df["m2m3_conf"] >= min_conf)
                ]
                if len(pool) <= int(target_n):
                    chosen = set(pool["case_key"].tolist())
                else:
                    sampled = pool.groupby("m2m3_class", group_keys=False).apply(
                        lambda g: g.sample(
                            n=max(1, int(round(len(g) / len(pool) * int(target_n)))),
                            random_state=42,
                        )
                    )
                    if len(sampled) > int(target_n):
                        sampled = sampled.sample(n=int(target_n), random_state=42)
                    chosen = set(sampled["case_key"].tolist())
                st.session_state["preset_selected_keys"] = chosen
                st.session_state["preset_excluded_keys"] = set()
                st.rerun()

    # Filter status for visual review
    f_status = st.radio(
        "Tampilkan di Review Visual:",
        ["Semua", "⏳ Belum Diputuskan", "✅ Masuk Preset", "❌ Dikeluarkan"],
        horizontal=True,
    )

    view_df = curation_df[
        (curation_df["split"].isin(sel_splits))
        & (curation_df["m2m3_class"].isin(sel_m2))
        & (curation_df["cej_class"].isin(sel_cej))
        & (curation_df["m2m3_conf"] >= min_conf)
    ].copy()

    if f_status == "⏳ Belum Diputuskan":
        view_df = view_df[~view_df["case_key"].isin(inc_keys | exc_keys)]
    elif f_status == "✅ Masuk Preset":
        view_df = view_df[view_df["case_key"].isin(inc_keys)]
    elif f_status == "❌ Dikeluarkan":
        view_df = view_df[view_df["case_key"].isin(exc_keys)]

    view_df = view_df.reset_index(drop=True)

    st.divider()

    if view_df.empty:
        st.info("Tidak ada kasus pada filter ini.")
    else:
        if st.session_state["admin_curate_pos"] >= len(view_df):
            st.session_state["admin_curate_pos"] = 0
        pos = st.session_state["admin_curate_pos"]

        nav1, nav2, nav3, nav4 = st.columns([1, 4, 1, 1.5])
        with nav1:
            if st.button("⬅️ Sebelumnya", key="adm_prev", width="stretch"):
                st.session_state["admin_curate_pos"] = (pos - 1) % len(view_df)
                st.rerun()
        with nav2:
            def _status_icon(k: str) -> str:
                if k in inc_keys:
                    return "✅"
                if k in exc_keys:
                    return "❌"
                return "⏳"

            labels = [
                f"[{i + 1}/{len(view_df)}] {r['case_id']} | FDI {int(r['m2_fdi'])}-{int(r['m3_fdi'])} ({r['split']}) {_status_icon(r['case_key'])}"
                for i, r in view_df.iterrows()
            ]
            chosen_idx = st.selectbox(
                "Pilih Kasus Admin",
                options=list(range(len(view_df))),
                index=pos,
                format_func=lambda i: labels[i],
                label_visibility="collapsed",
            )
            if chosen_idx != pos:
                st.session_state["admin_curate_pos"] = chosen_idx
                st.rerun()
        with nav3:
            if st.button("Berikutnya ➡️", key="adm_next", width="stretch"):
                st.session_state["admin_curate_pos"] = (pos + 1) % len(view_df)
                st.rerun()
        with nav4:
            if st.button("⏭️ Belum Diputuskan", key="adm_undecided", width="stretch"):
                decided = inc_keys | exc_keys
                nxt = (pos + 1) % len(view_df)
                for off in range(1, len(view_df) + 1):
                    cand = (pos + off) % len(view_df)
                    if view_df.iloc[cand]["case_key"] not in decided:
                        nxt = cand
                        break
                st.session_state["admin_curate_pos"] = nxt
                st.rerun()

        row = view_df.iloc[st.session_state["admin_curate_pos"]]
        ckey = str(row["case_key"])

        col_l, col_r = st.columns([1.05, 1.25], gap="large")
        with col_l:
            img = load_sagittal_image(
                row,
                data_root,
                brightness=float(st.session_state["brightness"]),
                contrast=float(st.session_state["contrast"]),
                invert=bool(st.session_state["invert_gray"]),
            )
            st.image(
                img,
                caption=f"{row['case_id']} | {row['quadrant']} | FDI {int(row['m2_fdi'])}–{int(row['m3_fdi'])} | Slice #{int(row['sagittal_slice'])}",
                width="stretch",
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("D_min (mm)", f"{float(row['dmin_mm']):.2f}" if pd.notna(row.get("dmin_mm")) else "—")
            m2.metric("Confidence", f"{float(row['m2m3_conf']):.2f}")
            m3.metric("Split", str(row["split"]))

        with col_r:
            if ckey in inc_keys:
                st.success("Status Saat Ini: **✅ MASUK PRESET**")
            elif ckey in exc_keys:
                st.error("Status Saat Ini: **❌ TIDAK MASUK PRESET**")
            else:
                st.info("Status Saat Ini: **⏳ Belum Diputuskan**")

            st.markdown("#### Info Klasifikasi Awal")
            b1, b2 = st.columns(2)
            with b1:
                st.caption("M2–M3 Class")
                st.markdown(render_badge(str(row["m2m3_class"]), LABEL_COLORS.get(str(row["m2m3_class"]), "#455a64")), unsafe_allow_html=True)
            with b2:
                st.caption("CEJ Class")
                st.markdown(render_badge(str(row["cej_class"]), LABEL_COLORS.get(str(row["cej_class"]), "#455a64")), unsafe_allow_html=True)

            if pd.notna(row.get("findings")):
                st.caption(f"**Temuan:** {row['findings']}")

            st.divider()
            st.markdown("#### Keputusan Kurasi: Masukkan ke Preset?")
            btn_in, btn_out = st.columns(2)
            with btn_in:
                if st.button("✅ Masukkan ke Preset", type="primary", width="stretch"):
                    st.session_state["preset_selected_keys"] = inc_keys | {ckey}
                    st.session_state["preset_excluded_keys"] = exc_keys - {ckey}
                    st.session_state["admin_curate_pos"] = (pos + 1) % len(view_df)
                    st.rerun()
            with btn_out:
                if st.button("❌ Jangan Masukkan (Skip)", width="stretch"):
                    st.session_state["preset_excluded_keys"] = exc_keys | {ckey}
                    st.session_state["preset_selected_keys"] = inc_keys - {ckey}
                    st.session_state["admin_curate_pos"] = (pos + 1) % len(view_df)
                    st.rerun()

    # Save & manage presets
    st.divider()
    sp1, sp2 = st.columns([1.2, 1], gap="large")
    with sp1:
        st.markdown("#### 💾 Simpan Preset untuk Dokter")
        with st.form("admin_save_preset_form"):
            p_name = st.text_input("Nama Preset", placeholder="mis. Ground Truth 505 / Test Split 74")
            p_desc = st.text_input("Deskripsi (opsional)", placeholder="mis. Kasus jelas hasil kurasi visual admin")
            p_active = st.checkbox("Langsung jadikan Preset Aktif untuk Dokter", value=True)
            if st.form_submit_button("💾 Simpan Preset", type="primary", width="stretch"):
                if not p_name.strip():
                    st.warning("Nama preset tidak boleh kosong.")
                elif len(inc_keys) == 0:
                    st.warning("Belum ada kasus yang dimasukkan ke preset.")
                else:
                    saved = save_preset(
                        PRESETS_DIR,
                        name=p_name,
                        case_keys=sorted(inc_keys),
                        description=p_desc,
                        set_active=p_active,
                    )
                    st.success(f"Preset `{saved['name']}` ({saved['count']} kasus) tersimpan!")
                    st.rerun()

    with sp2:
        st.markdown("#### 📂 Preset Tersimpan")
        if not saved_presets:
            st.info("Belum ada preset tersimpan.")
        else:
            for p in saved_presets:
                pid = str(p["preset_id"])
                is_act = pid == active_preset_id
                badge = " ⭐ **(Aktif)**" if is_act else ""
                st.markdown(f"- **{p['name']}** — `{p['count']} kasus`{badge}")
                b_act, b_load, b_del = st.columns(3)
                if b_act.button("Aktifkan", key=f"adm_act_{pid}", disabled=is_act, width="stretch"):
                    set_active_preset_id(PRESETS_DIR, pid)
                    st.rerun()
                if b_load.button("Muat", key=f"adm_load_{pid}", width="stretch"):
                    st.session_state["preset_selected_keys"] = set(p["case_keys"])
                    st.session_state["preset_excluded_keys"] = set()
                    st.rerun()
                if b_del.button("Hapus", key=f"adm_del_{pid}", width="stretch"):
                    delete_preset(PRESETS_DIR, pid)
                    st.rerun()

            if active_preset_id is not None:
                if st.button("Reset ke Semua 720 Kasus", key="adm_reset_all", width="stretch"):
                    set_active_preset_id(PRESETS_DIR, None)
                    st.rerun()


def render_admin_doctor_results() -> None:
    """Admin-only dashboard to inspect, filter, and export all doctors' validation results."""
    st.markdown("### 📋 Mode Admin — Hasil Validasi Semua Dokter")
    st.caption("Pantau progres tiap dokter, cek kasus yang dikoreksi (FALSE) atau evaluasi ROI, dan unduh hasil gabungan.")

    all_df = load_all_doctor_reviews(REVIEWS_DIR)
    if all_df.empty:
        st.info("Belum ada hasil validasi dari dokter mana pun di `reviews_output/`.")
        return

    # Exclude admin self-tests if needed? Keep all, or let admin filter by doctor_id!
    doctors_avail = sorted(all_df["doctor_id"].dropna().unique().tolist())
    tasks_avail = sorted(all_df["task_key"].dropna().unique().tolist())

    reviewed_all = all_df[all_df["status"] == "reviewed"]
    n_true_all = int((reviewed_all["is_correct"].astype(str) == "True").sum())
    n_false_all = int((reviewed_all["is_correct"].astype(str) == "False").sum())
    n_rev_all = len(reviewed_all)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Dokter", len(doctors_avail))
    m2.metric("Total Review Masuk", len(all_df))
    m3.metric("TRUE (Sesuai)", f"{n_true_all} ({(n_true_all / n_rev_all * 100):.1f}%)" if n_rev_all else "0")
    m4.metric("FALSE (Koreksi)", f"{n_false_all} ({(n_false_all / n_rev_all * 100):.1f}%)" if n_rev_all else "0")

    # Per-doctor summary table
    st.markdown("#### 👥 Ringkasan Per Dokter")
    summary_rows = []
    for doc_id in doctors_avail:
        sub = all_df[all_df["doctor_id"] == doc_id]
        sub_rev = sub[sub["status"] == "reviewed"]
        summary_rows.append(
            {
                "doctor_id": doc_id,
                "doctor_name": sub["doctor_name"].iloc[-1],
                "m2m3_total": int((sub["task_key"] == "m2m3").sum()),
                "cej_total": int((sub["task_key"] == "cej").sum()),
                "TRUE": int((sub_rev["is_correct"].astype(str) == "True").sum()),
                "FALSE": int((sub_rev["is_correct"].astype(str) == "False").sum()),
                "skipped": int((sub["status"] == "skipped").sum()),
                "roi_not_ok": int((sub["roi_ok"].astype(str) == "False").sum()),
                "last_activity_utc": str(sub["reviewed_at_utc"].max()),
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### 🔍 Filter & Detail Data Review")
    f1, f2, f3 = st.columns(3)
    sel_docs = f1.multiselect("Filter Dokter (`doctor_id`)", options=doctors_avail, default=doctors_avail)
    sel_tasks = f2.multiselect("Filter Tugas", options=tasks_avail, default=tasks_avail)
    only_false = f3.checkbox("Hanya yang Dikoreksi (FALSE)", value=False)

    view_df = all_df[all_df["doctor_id"].isin(sel_docs) & all_df["task_key"].isin(sel_tasks)].copy()
    if only_false:
        view_df = view_df[view_df["is_correct"].astype(str) == "False"]

    st.caption(f"Menampilkan **{len(view_df)}** baris hasil review")
    st.dataframe(
        view_df[
            [
                "doctor_name",
                "doctor_id",
                "task_key",
                "case_id",
                "quadrant",
                "m2_fdi",
                "m3_fdi",
                "proposed_label",
                "is_correct",
                "doctor_label",
                "roi_ok",
                "doctor_sagittal_slice",
                "status",
                "notes",
                "reviewed_at_utc",
            ]
        ],
        width="stretch",
        height=380,
        hide_index=True,
    )

    view_rev = view_df[view_df["status"] == "reviewed"]
    if not view_rev.empty:
        st.markdown("#### Matriks Kesesuaian (Filter Aktif)")
        cm = pd.crosstab(
            view_rev["proposed_label"],
            view_rev["doctor_label"],
            rownames=["Label Awal"],
            colnames=["Keputusan Dokter"],
            margins=True,
        )
        st.dataframe(cm, width="stretch")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Unduh Data Terfilter (CSV)",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="doctor_reviews_filtered.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            "⬇️ Unduh Gabungan Semua Dokter (CSV)",
            data=all_df.to_csv(index=False).encode("utf-8"),
            file_name="all_doctors_validation_combined.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )


def render_badge(label: str, color: str = "#1f77b4") -> str:
    return (
        f"<span style='display:inline-block;padding:4px 12px;border-radius:999px;"
        f"background:{color};color:#fff;font-weight:600;font-size:0.92rem;'>{label}</span>"
    )


LABEL_COLORS: Dict[str, str] = {
    "Independent": "#2e7d32",
    "Contact": "#ef6c00",
    "Resorption": "#c62828",
    "Above_CEJ": "#0277bd",
    "At_CEJ": "#f9a825",
    "Below_CEJ": "#c62828",
}


def main() -> None:
    init_state()

    saved_presets = list_presets(PRESETS_DIR)
    active_preset_id = get_active_preset_id(PRESETS_DIR)

    if not st.session_state["doctor_name"].strip():
        render_doctor_login_gate(saved_presets, active_preset_id)
        st.stop()

    doctor_name = st.session_state["doctor_name"].strip()
    is_admin = doctor_name.lower().startswith("admin")
    doctor_id = normalize_doctor_id(doctor_name)
    reviews_path = get_doctor_reviews_path(REVIEWS_DIR, doctor_name)

    if st.session_state.get("tour_initialized_for") != doctor_id:
        st.session_state["tour_initialized_for"] = doctor_id
        st.session_state["tour_step"] = None if (is_admin or has_seen_tour(REVIEWS_DIR, doctor_id)) else 0

    try:
        data_root = resolve_data_root(APP_DIR)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    reviews_df = load_reviews(reviews_path)

    # ── Sidebar Controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.title("🦷 Validasi Klinis")
        if is_admin:
            st.warning(f"**🛡️ Mode Admin:** {doctor_name}\n\n`ID: {doctor_id}`")
        else:
            st.success(f"**Dokter:** {doctor_name}\n\n`ID: {doctor_id}`")
        if st.button("🔄 Ganti Dokter / Keluar", width="stretch"):
            st.session_state["doctor_name"] = ""
            st.session_state["tour_initialized_for"] = ""
            st.session_state["tour_step"] = None
            st.session_state["case_pos"] = 0
            st.session_state["false_mode"] = False
            st.query_params.clear()
            st.rerun()

        st.divider()

        admin_menu = "🩺 Validasi Klasifikasi"
        if is_admin:
            admin_menu = st.radio(
                "Menu Admin",
                ["📋 Hasil Review Dokter (Admin)", "⚙️ Kurasi Preset (Admin)", "🩺 Validasi Klasifikasi"],
                index=0,
            )
            st.divider()
            if admin_menu == "⚙️ Kurasi Preset (Admin)":
                st.subheader("Windowing Citra")
                st.session_state["brightness"] = st.slider("Brightness", -0.50, 0.50, float(st.session_state["brightness"]), 0.05)
                st.session_state["contrast"] = st.slider("Contrast", 0.50, 3.00, float(st.session_state["contrast"]), 0.10)
                st.session_state["invert_gray"] = st.checkbox("Invert Grayscale", value=bool(st.session_state["invert_gray"]))

    if is_admin and admin_menu == "📋 Hasil Review Dokter (Admin)":
        render_admin_doctor_results()
        return

    if is_admin and admin_menu == "⚙️ Kurasi Preset (Admin)":
        render_admin_preset_curator(data_root, saved_presets, active_preset_id)
        return

    with st.sidebar:

        # Preset selector (synced with initial choice & query_params)
        preset_options, preset_labels = _build_preset_options(saved_presets, active_preset_id)
        cur_preset = st.session_state.get("preset_choice")
        if cur_preset is None and active_preset_id in preset_options and "preset" not in st.query_params:
            cur_preset = active_preset_id
        default_preset_idx = preset_options.index(cur_preset) if cur_preset in preset_options else 0

        chosen_preset_id = st.selectbox(
            "Preset Dataset",
            options=preset_options,
            index=default_preset_idx,
            format_func=lambda k: preset_labels[k],
            help="Pilih subset kasus yang sudah dikurasi agar tidak perlu mereview semua 720 kasus.",
        )
        if chosen_preset_id != st.session_state.get("preset_choice"):
            st.session_state["preset_choice"] = chosen_preset_id
            st.session_state["case_pos"] = 0
            st.session_state["false_mode"] = False
            if chosen_preset_id:
                st.query_params["preset"] = chosen_preset_id
            elif "preset" in st.query_params:
                del st.query_params["preset"]

        task_options = {
            "m2m3": "1️⃣ M2–M3 Classification (3-Kelas)",
            "cej": "2️⃣ CEJ Level Classification (4-Kelas)",
        }
        task_keys = list(task_options.keys())
        cur_task_idx = task_keys.index(st.session_state["task_key"]) if st.session_state["task_key"] in task_keys else 0
        selected_task = st.radio(
            "Tugas Klasifikasi",
            options=task_keys,
            index=cur_task_idx,
            format_func=lambda k: task_options[k],
        )
        if selected_task != st.session_state["task_key"]:
            st.session_state["task_key"] = selected_task
            st.session_state["case_pos"] = 0
            st.session_state["false_mode"] = False
            st.query_params["task"] = selected_task

        task_cfg = TASK_CONFIG[selected_task]
        full_df = get_dataset(selected_task, str(data_root))

        # Apply preset subset if selected
        active_preset_obj = load_preset(PRESETS_DIR, chosen_preset_id) if chosen_preset_id else None
        if active_preset_obj is not None:
            preset_keys = set(active_preset_obj["case_keys"])
            df = full_df[full_df["case_key"].isin(preset_keys)].reset_index(drop=True)
        else:
            df = full_df

        task_reviews = reviews_df[
            (reviews_df["task_key"] == selected_task)
            & (reviews_df["case_key"].isin(set(df["case_key"])))
        ].copy()

        blinded_mode = st.toggle(
            "Blinded Mode",
            value=False,
            help="Sembunyikan label awal agar penilaian bebas bias.",
        )

        st.divider()
        st.subheader("Filter Tampilan")
        filter_status = st.selectbox(
            "Status Review",
            ["Semua Kasus", "Belum Direview", "Sudah Direview", "Dikoreksi (False)", "Ragu / Dilewati"],
        )
        class_filter = st.selectbox(
            "Filter Label Awal",
            ["Semua Kelas"] + list(task_cfg["classes"]),
        )
        search_q = st.text_input("Cari Case ID", placeholder="mis. ToothFairy2F_004")

        st.divider()
        reviewed_count = len(task_reviews)
        total_count = len(df)
        st.metric("Progres Validasi", f"{reviewed_count} / {total_count}")
        st.progress(reviewed_count / max(total_count, 1))

        if not reviews_df.empty:
            st.download_button(
                f"⬇️ Unduh Hasil ({doctor_id}.csv)",
                data=reviews_df.to_csv(index=False).encode("utf-8"),
                file_name=f"doctor_validation_{doctor_id}.csv",
                mime="text/csv",
                width="stretch",
            )

        if st.button("❓ Mulai Tur Panduan", width="stretch"):
            st.session_state["tour_step"] = 0
            st.session_state["doc_page"] = "review"
            st.rerun()

    # ── Apply Filters ─────────────────────────────────────────────────────────
    merged = df.merge(
        task_reviews[
            ["case_key", "is_correct", "doctor_label", "roi_ok", "doctor_sagittal_slice", "status", "notes", "doctor_name"]
        ],
        on="case_key",
        how="left",
        suffixes=("", "_rev"),
    )

    filtered = merged.copy()
    if filter_status == "Belum Direview":
        filtered = filtered[filtered["status"].isna()]
    elif filter_status == "Sudah Direview":
        filtered = filtered[filtered["status"].notna()]
    elif filter_status == "Dikoreksi (False)":
        filtered = filtered[filtered["is_correct"].astype(str) == "False"]
    elif filter_status == "Ragu / Dilewati":
        filtered = filtered[filtered["status"] == "skipped"]

    if class_filter != "Semua Kelas":
        filtered = filtered[filtered["class_name"] == class_filter]

    if search_q.strip():
        q = search_q.strip().lower()
        filtered = filtered[filtered["case_key"].str.lower().str.contains(q)]

    filtered = filtered.reset_index(drop=True)

    # ── Main Header & Top Page Switcher ───────────────────────────────────────
    preset_badge = (
        f"Preset: `{active_preset_obj['name']}` ({len(df)} kasus)"
        if active_preset_obj is not None
        else f"Semua Kasus ({len(df)} kasus)"
    )
    h_col, p1_col, p2_col = st.columns([3, 1.1, 1.1], vertical_alignment="center")
    with h_col:
        st.markdown(f"### {task_cfg['title']}")
        st.caption(f"Dataset aktif: **{preset_badge}**")
    with p1_col:
        if st.button(
            "🩺 Ruang Validasi",
            type="primary" if st.session_state["doc_page"] == "review" else "secondary",
            width="stretch",
        ):
            st.session_state["doc_page"] = "review"
            st.rerun()
    with p2_col:
        if st.button(
            "📊 Ringkasan & Ekspor",
            type="primary" if st.session_state["doc_page"] == "summary" else "secondary",
            width="stretch",
        ):
            st.session_state["doc_page"] = "summary"
            st.rerun()

    st.divider()

    # ── Unified 1-Section Validation Workspace ────────────────────────────────
    if st.session_state["doc_page"] == "review":
        tour_step = st.session_state.get("tour_step")
        TOUR_STEPS = [
            {
                "title": "1/4 — Navigasi & Daftar Kasus",
                "body": "Gunakan tombol **⬅️ Sebelumnya**, **Berikutnya ➡️**, atau **⏭️ Belum Direview** untuk berpindah antar pasien. Ikon ✅ menandakan kasus sudah divalidasi, ⏳ belum divalidasi.",
            },
            {
                "title": "2/4 — Tinjau Citra 2D atau 3D & Irisan",
                "body": "Lihat potongan sagital **2D** di sini. Jika ingin memastikan anatomi lebih detail, klik **🧊 Validasi Kasus (3D & Irisan)** untuk memutar model 3D (**Biru = M2**, **Oranye = M3**) dan menggeser slice *Sagittal / Coronal / Axial*.",
            },
            {
                "title": "3/4 — Keputusan Dokter (TRUE / FALSE)",
                "body": "Bandingkan citra dengan **Klasifikasi Awal**. Klik **✅ TRUE (Benar)** jika sesuai, **❌ FALSE (Salah)** untuk memilih kelas koreksi + catatan klinis, atau **⏸️ Ragu / Lewati**.",
            },
            {
                "title": "4/4 — Evaluasi ROI Extraction & Ringkasan",
                "body": "Jika irisan ROI default terasa kurang pas, buka **📐 Evaluasi ROI Extraction** di bawah untuk menyimpan slice pilihan Anda. Hasil lengkap bisa dilihat & diunduh di **📊 Ringkasan & Ekspor**.",
            },
        ]

        if tour_step is not None and 0 <= int(tour_step) < len(TOUR_STEPS):
            active_idx = int(tour_step)
            dim_selectors = ", ".join(
                f".st-key-tour_box_{i}" for i in range(len(TOUR_STEPS)) if i != active_idx
            )
            st.markdown(
                f"""
                <style>
                .st-key-tour_card_box {{
                    position: fixed !important;
                    bottom: 24px !important;
                    right: 24px !important;
                    width: min(440px, 92vw) !important;
                    z-index: 99999 !important;
                    background-color: #0f172a !important;
                    color: #f8fafc !important;
                    border: 2.5px solid #38bdf8 !important;
                    border-radius: 14px !important;
                    box-shadow: 0 14px 44px rgba(0, 0, 0, 0.65) !important;
                    padding: 16px 20px !important;
                }}
                .st-key-tour_card_box h4,
                .st-key-tour_card_box p,
                .st-key-tour_card_box span,
                .st-key-tour_card_box strong,
                .st-key-tour_card_box em {{
                    color: #f8fafc !important;
                }}
                .st-key-tour_card_box button[kind="secondary"] {{
                    background-color: #1e293b !important;
                    color: #f8fafc !important;
                    border: 1px solid #475569 !important;
                }}
                .st-key-tour_card_box button[kind="secondary"]:hover {{
                    background-color: #334155 !important;
                    border-color: #38bdf8 !important;
                }}
                .st-key-tour_box_{active_idx} {{
                    border: 3px solid #38bdf8 !important;
                    box-shadow: 0 0 0 9999px rgba(0, 0, 0, 0.52), 0 0 30px rgba(56, 189, 248, 0.80) !important;
                    border-radius: 12px !important;
                    position: relative !important;
                    z-index: 9990 !important;
                    transition: all 0.25s ease-in-out;
                }}
                {dim_selectors} {{
                    opacity: 0.35 !important;
                    transition: opacity 0.25s ease-in-out;
                }}
                </style>
                """,
                unsafe_allow_html=True,
            )
            cur_t = TOUR_STEPS[active_idx]
            with st.container(border=True, key="tour_card_box"):
                st.markdown(f"#### 💡 {cur_t['title']}")
                st.markdown(cur_t["body"])
                st.progress((active_idx + 1) / len(TOUR_STEPS))
                tb1, tb2, tb3 = st.columns(3)
                with tb1:
                    if st.button("⬅️ Kembali", disabled=(active_idx == 0), width="stretch"):
                        st.session_state["tour_step"] = active_idx - 1
                        st.rerun()
                with tb2:
                    if active_idx < len(TOUR_STEPS) - 1:
                        if st.button("Lanjut ➡️", type="primary", width="stretch"):
                            st.session_state["tour_step"] = active_idx + 1
                            st.rerun()
                    else:
                        if st.button("🎉 Selesai", type="primary", width="stretch"):
                            mark_tour_seen(REVIEWS_DIR, doctor_id)
                            st.session_state["tour_step"] = None
                            st.rerun()
                with tb3:
                    if st.button("Lewati Tur", width="stretch"):
                        mark_tour_seen(REVIEWS_DIR, doctor_id)
                        st.session_state["tour_step"] = None
                        st.rerun()

        if filtered.empty:
            st.info("Tidak ada kasus yang cocok dengan filter saat ini. Ubah filter di sidebar.")
        else:
            if st.session_state["case_pos"] >= len(filtered):
                st.session_state["case_pos"] = 0

            pos = st.session_state["case_pos"]

            with st.container(border=(tour_step is not None), key="tour_box_0"):
                nav1, nav2, nav3, nav4 = st.columns([1, 4, 1, 1.5])
                with nav1:
                    if st.button("⬅️ Sebelumnya", width="stretch"):
                        st.session_state["case_pos"] = (pos - 1) % len(filtered)
                        st.session_state["false_mode"] = False
                        st.rerun()
                with nav2:
                    case_labels = [
                        f"[{i + 1}/{len(filtered)}] {r['case_id']} | FDI {int(r['m2_fdi'])}-{int(r['m3_fdi'])} ({r['split']})"
                        + (" ✅" if pd.notna(r["status"]) else " ⏳")
                        for i, r in filtered.iterrows()
                    ]
                    chosen_idx = st.selectbox(
                        "Pilih Kasus",
                        options=list(range(len(filtered))),
                        index=pos,
                        format_func=lambda i: case_labels[i],
                        label_visibility="collapsed",
                    )
                    if chosen_idx != pos:
                        st.session_state["case_pos"] = chosen_idx
                        st.session_state["false_mode"] = False
                        st.rerun()
                with nav3:
                    if st.button("Berikutnya ➡️", width="stretch"):
                        st.session_state["case_pos"] = (pos + 1) % len(filtered)
                        st.session_state["false_mode"] = False
                        st.rerun()
                with nav4:
                    if st.button("⏭️ Belum Direview", width="stretch"):
                        nxt = find_next_unreviewed(filtered, task_reviews, pos)
                        if nxt is not None:
                            st.session_state["case_pos"] = nxt
                            st.session_state["false_mode"] = False
                            st.rerun()

            row = filtered.iloc[st.session_state["case_pos"]]
            proposed_label = str(row["class_name"])

            col_img, col_ctrl = st.columns([1.18, 1.08], gap="large")

            with col_img:
                with st.container(border=(tour_step is not None), key="tour_box_1"):
                    # Prominent Tab-Pane Switcher for 2D vs 3D & Irisan
                    vm1, vm2 = st.columns(2)
                    with vm1:
                        if st.button(
                            "🖼️ Validasi Kasus (2D)",
                            type="primary" if st.session_state["view_mode"] == "2d" else "secondary",
                            width="stretch",
                        ):
                            st.session_state["view_mode"] = "2d"
                            st.rerun()
                    with vm2:
                        if st.button(
                            "🧊 Validasi Kasus (3D & Irisan)",
                            type="primary" if st.session_state["view_mode"] == "3d" else "secondary",
                            width="stretch",
                        ):
                            st.session_state["view_mode"] = "3d"
                            st.rerun()

                    if st.session_state["view_mode"] == "2d":
                        img = load_sagittal_image(
                            row,
                            data_root,
                            brightness=float(st.session_state["brightness"]),
                            contrast=float(st.session_state["contrast"]),
                            invert=bool(st.session_state["invert_gray"]),
                        )
                        st.image(
                            img,
                            caption=f"{row['case_id']} | {row['quadrant']} | FDI {int(row['m2_fdi'])}–{int(row['m3_fdi'])} | Slice #{int(row['sagittal_slice'])}",
                            width="stretch",
                        )

                        m1, m2, m3 = st.columns(3)
                        m1.metric("D_min (mm)", f"{float(row['dmin_mm']):.2f}" if pd.notna(row.get("dmin_mm")) else "—")
                        m2.metric("Sagittal Slice", f"#{int(row['sagittal_slice'])}")
                        m3.metric("Split", str(row.get("split", "—")))

                        if selected_task == "cej":
                            c1, c2 = st.columns(2)
                            cej_z = row.get("cej_z_slice")
                            dz = row.get("delta_z_cej_mm")
                            c1.metric("CEJ Z-Slice", f"#{int(cej_z)}" if pd.notna(cej_z) else "—")
                            c2.metric("ΔZ dari CEJ (mm)", f"{float(dz):+.2f}" if pd.notna(dz) else "—")
                            if pd.notna(row.get("findings")) and not blinded_mode:
                                st.info(f"**Temuan Awal:** {row['findings']}")

                        with st.expander("🎛️ Windowing Citra (Brightness / Contrast)", expanded=False):
                            w1, w2 = st.columns(2)
                            b_val = w1.slider("Brightness", -0.50, 0.50, float(st.session_state["brightness"]), 0.05)
                            c_val = w2.slider("Contrast", 0.50, 3.00, float(st.session_state["contrast"]), 0.10)
                            inv_val = st.checkbox("Invert Grayscale", value=bool(st.session_state["invert_gray"]))
                            st.session_state["brightness"] = b_val
                            st.session_state["contrast"] = c_val
                            st.session_state["invert_gray"] = inv_val
                            if st.button("Reset Windowing", width="stretch"):
                                st.session_state["brightness"] = 0.0
                                st.session_state["contrast"] = 1.0
                                st.session_state["invert_gray"] = False
                                st.rerun()
                    else:
                        # 3D & Multi-Planar Reconstruction (MPR) inside the same workspace!
                        if not HAS_3D_DEPS:
                            st.warning("Dependensi 3D (`SimpleITK`, `scikit-image`, `plotly`) belum terpasang.")
                        else:
                            c_id = str(row["case_id"])
                            m2_id = int(row["m2_fdi"])
                            m3_id = int(row["m3_fdi"])
                            default_sag = int(row["sagittal_slice"])

                            vol_path, msk_path = find_3d_case_paths(c_id, data_root)
                            if vol_path is None or msk_path is None:
                                st.info(
                                    f"Volume 3D mentah untuk `{c_id}` tidak ditemukan di `data/raw/` atau `data/toothfairy2/`."
                                )
                            else:
                                cej_z_val = int(row["cej_z_slice"]) if pd.notna(row.get("cej_z_slice")) else None
                                render_3d_mpr_fragment(c_id, str(data_root), m2_id, m3_id, default_sag, cej_z_val)

            with col_ctrl:
                with st.container(border=(tour_step is not None), key="tour_box_2"):
                    with st.expander("📖 Panduan Definisi Kelas Klinis", expanded=False):
                        for cls_name, desc in task_cfg["descriptions"].items():
                            st.markdown(f"- **{cls_name}**: {desc}")

                    if pd.notna(row.get("status")):
                        if row["status"] == "skipped":
                            st.warning(f"Status tersimpan: **Ragu / Dilewati** oleh `{row['doctor_name']}`")
                        elif str(row["is_correct"]) == "True":
                            st.success(
                                f"Sudah divalidasi: **TRUE (Sesuai)** → `{row['doctor_label']}` oleh `{row['doctor_name']}`"
                            )
                        else:
                            st.error(
                                f"Sudah dikoreksi: **FALSE** → `{row['doctor_label']}` (sebelumnya `{proposed_label}`) oleh `{row['doctor_name']}`"
                            )

                    if not blinded_mode:
                        st.markdown("#### Klasifikasi Awal (Label Saat Ini)")
                        badge_color = LABEL_COLORS.get(proposed_label, "#455a64")
                        st.markdown(render_badge(proposed_label, badge_color), unsafe_allow_html=True)
                        st.caption(task_cfg["descriptions"].get(proposed_label, ""))
                        st.divider()

                        st.markdown("#### Keputusan Dokter: Apakah Klasifikasi Ini Benar?")
                        b_true, b_false, b_skip = st.columns(3)

                        with b_true:
                            if st.button("✅ TRUE (Benar)", type="primary", width="stretch"):
                                updated_rev = save_review_entry(
                                    reviews_path,
                                    selected_task,
                                    row,
                                    is_correct=True,
                                    doctor_label=proposed_label,
                                    status="reviewed",
                                    doctor_name=doctor_name,
                                )
                                nxt = find_next_unreviewed(
                                    filtered,
                                    updated_rev[updated_rev["task_key"] == selected_task],
                                    st.session_state["case_pos"],
                                )
                                if nxt is not None:
                                    st.session_state["case_pos"] = nxt
                                st.session_state["false_mode"] = False
                                st.rerun()

                        with b_false:
                            if st.button("❌ FALSE (Salah)", width="stretch"):
                                st.session_state["false_mode"] = True
                                st.rerun()

                        with b_skip:
                            if st.button("⏸️ Ragu / Lewati", width="stretch"):
                                updated_rev = save_review_entry(
                                    reviews_path,
                                    selected_task,
                                    row,
                                    is_correct=None,
                                    doctor_label="",
                                    status="skipped",
                                    doctor_name=doctor_name,
                                )
                                nxt = find_next_unreviewed(
                                    filtered,
                                    updated_rev[updated_rev["task_key"] == selected_task],
                                    st.session_state["case_pos"],
                                )
                                if nxt is not None:
                                    st.session_state["case_pos"] = nxt
                                st.session_state["false_mode"] = False
                                st.rerun()

                        if st.session_state["false_mode"]:
                            st.markdown("---")
                            st.markdown("#### 🔧 Koreksi Klasifikasi (Jika FALSE)")
                            alt_classes = [c for c in task_cfg["classes"] if c != proposed_label]
                            corrected_class = st.radio(
                                "Seharusnya diklasifikasikan sebagai:",
                                options=alt_classes,
                                horizontal=True,
                            )
                            clinical_note = st.text_area(
                                "Catatan Klinis / Alasan Koreksi (opsional)",
                                value=str(row["notes"]) if pd.notna(row.get("notes")) else "",
                                placeholder="Contoh: Tampak celah PDL utuh, atau kontak berada tepat di CEJ...",
                                height=80,
                            )
                            c_save, c_cancel = st.columns(2)
                            with c_save:
                                if st.button("💾 Simpan Koreksi & Lanjut", type="primary", width="stretch"):
                                    updated_rev = save_review_entry(
                                        reviews_path,
                                        selected_task,
                                        row,
                                        is_correct=False,
                                        doctor_label=corrected_class,
                                        status="reviewed",
                                        doctor_name=doctor_name,
                                        notes=clinical_note,
                                    )
                                    nxt = find_next_unreviewed(
                                        filtered,
                                        updated_rev[updated_rev["task_key"] == selected_task],
                                        st.session_state["case_pos"],
                                    )
                                    if nxt is not None:
                                        st.session_state["case_pos"] = nxt
                                    st.session_state["false_mode"] = False
                                    st.rerun()
                            with c_cancel:
                                if st.button("Batal", width="stretch"):
                                    st.session_state["false_mode"] = False
                                    st.rerun()
                    else:
                        st.markdown("#### Mode Blinded: Pilih Klasifikasi Menurut Dokter")
                        chosen_class = st.radio(
                            "Klasifikasi Klinis:",
                            options=list(task_cfg["classes"]),
                            horizontal=False,
                        )
                        clinical_note = st.text_area(
                            "Catatan Klinis (opsional)",
                            value=str(row["notes"]) if pd.notna(row.get("notes")) else "",
                            height=80,
                        )
                        b1, b2 = st.columns(2)
                        with b1:
                            if st.button("💾 Simpan Penilaian & Lanjut", type="primary", width="stretch"):
                                is_corr = chosen_class == proposed_label
                                updated_rev = save_review_entry(
                                    reviews_path,
                                    selected_task,
                                    row,
                                    is_correct=is_corr,
                                    doctor_label=chosen_class,
                                    status="reviewed",
                                    doctor_name=doctor_name,
                                    notes=clinical_note,
                                )
                                nxt = find_next_unreviewed(
                                    filtered,
                                    updated_rev[updated_rev["task_key"] == selected_task],
                                    st.session_state["case_pos"],
                                )
                                if nxt is not None:
                                    st.session_state["case_pos"] = nxt
                                st.rerun()
                        with b2:
                            if st.button("⏸️ Ragu / Lewati", width="stretch"):
                                updated_rev = save_review_entry(
                                    reviews_path,
                                    selected_task,
                                    row,
                                    is_correct=None,
                                    doctor_label="",
                                    status="skipped",
                                    doctor_name=doctor_name,
                                )
                                nxt = find_next_unreviewed(
                                    filtered,
                                    updated_rev[updated_rev["task_key"] == selected_task],
                                    st.session_state["case_pos"],
                                )
                                if nxt is not None:
                                    st.session_state["case_pos"] = nxt
                                st.rerun()

                st.divider()
                c_id_r = str(row["case_id"])
                m2_id_r = int(row["m2_fdi"])
                m3_id_r = int(row["m3_fdi"])
                cur_sag_r = int(st.session_state.get("active_sag_idx", int(row["sagittal_slice"]))) if st.session_state["view_mode"] == "3d" else int(row["sagittal_slice"])

                with st.container(border=(tour_step is not None), key="tour_box_3"):
                    with st.expander("📐 Evaluasi ROI Extraction (Jika Slice Default Kurang Tepat)", expanded=False):
                        roi_choice = st.radio(
                            "Apakah irisan ROI default sudah tepat?",
                            options=["ROI Sudah OK", "ROI Kurang Tepat (Gunakan Slice Pilihan Dokter)"],
                            horizontal=True,
                            key=f"roi_eval_{c_id_r}_{m2_id_r}_{m3_id_r}",
                        )
                        roi_note = st.text_input(
                            "Catatan ROI / Irisan (opsional)",
                            placeholder="mis. Kontak baru terlihat jelas di slice #286",
                            key=f"roi_note_{c_id_r}_{m2_id_r}_{m3_id_r}",
                        )
                        if st.button("💾 Simpan Evaluasi ROI & Slice", width="stretch"):
                            is_roi_ok = roi_choice == "ROI Sudah OK"
                            existing_status = str(row["status"]) if pd.notna(row.get("status")) else "roi_checked"
                            existing_label = str(row["doctor_label"]) if pd.notna(row.get("doctor_label")) else str(row["class_name"])
                            existing_corr = None
                            if pd.notna(row.get("is_correct")) and str(row["is_correct"]) in ("True", "False"):
                                existing_corr = str(row["is_correct"]) == "True"
                            save_review_entry(
                                reviews_path,
                                selected_task,
                                row,
                                is_correct=existing_corr,
                                doctor_label=existing_label,
                                status=existing_status,
                                doctor_name=doctor_name,
                                notes=roi_note,
                                roi_ok=is_roi_ok,
                                doctor_sagittal_slice=cur_sag_r,
                            )
                            st.success(f"Evaluasi ROI tersimpan (ROI OK: {is_roi_ok}, Slice Dokter: #{cur_sag_r}).")

    # ── Summary & Export Page ─────────────────────────────────────────────────
    else:
        st.subheader(f"Statistik Validasi — {task_cfg['short_name']}")
        reviewed_only = task_reviews[task_reviews["status"] == "reviewed"]
        n_total = len(df)
        n_rev = len(reviewed_only)
        n_true = int((reviewed_only["is_correct"].astype(str) == "True").sum())
        n_false = int((reviewed_only["is_correct"].astype(str) == "False").sum())
        n_skip = int((task_reviews["status"] == "skipped").sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Kasus (Preset)", n_total)
        k2.metric("Sudah Divalidasi", n_rev)
        k3.metric("TRUE (Sesuai)", f"{n_true} ({(n_true / n_rev * 100):.1f}%)" if n_rev else "0")
        k4.metric("FALSE (Koreksi)", f"{n_false} ({(n_false / n_rev * 100):.1f}%)" if n_rev else "0")

        if n_skip:
            st.caption(f"Kasus dilewati (Ragu): {n_skip}")

        if n_rev > 0:
            st.markdown("#### Matriks Kesesuaian (Label Awal vs Keputusan Dokter)")
            cm = pd.crosstab(
                reviewed_only["proposed_label"],
                reviewed_only["doctor_label"],
                rownames=["Label Awal"],
                colnames=["Keputusan Dokter"],
                margins=True,
            )
            st.dataframe(cm, width="stretch")

            corrected = reviewed_only[reviewed_only["is_correct"].astype(str) == "False"]
            if not corrected.empty:
                st.markdown("#### Daftar Kasus yang Dikoreksi (FALSE)")
                st.dataframe(
                    corrected[
                        ["case_id", "quadrant", "m2_fdi", "m3_fdi", "proposed_label", "doctor_label", "notes", "doctor_name"]
                    ],
                    width="stretch",
                )

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    f"⬇️ Unduh Hasil {task_cfg['short_name']} ({doctor_id})",
                    data=task_reviews.to_csv(index=False).encode("utf-8"),
                    file_name=f"doctor_validation_{selected_task}_{doctor_id}.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl2:
                all_docs_df = load_all_doctor_reviews(REVIEWS_DIR)
                if not all_docs_df.empty:
                    st.download_button(
                        "⬇️ Unduh Gabungan Semua Dokter (CSV)",
                        data=all_docs_df.to_csv(index=False).encode("utf-8"),
                        file_name="all_doctors_validation_combined.csv",
                        mime="text/csv",
                        width="stretch",
                    )
        else:
            st.info("Belum ada kasus yang divalidasi pada tugas ini.")


if __name__ == "__main__":
    main()
