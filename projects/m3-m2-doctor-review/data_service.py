"""Data loading, image windowing, and persistent review storage for Doctor Review App."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

M2M3_CLASSES: List[str] = ["Independent", "Contact", "Resorption"]
CEJ_CLASSES: List[str] = ["Independent", "Above_CEJ", "At_CEJ", "Below_CEJ"]

TASK_CONFIG: Dict[str, Dict[str, object]] = {
    "m2m3": {
        "title": "Klasifikasi Relasi M2–M3 (3-Kelas)",
        "short_name": "M2–M3 Classification",
        "csv_rel": "processed/toothfairy_classified_labels.csv",
        "classes": M2M3_CLASSES,
        "descriptions": {
            "Independent": "Tampak celah radiolusen PDL dan/atau septum tulang utuh memisahkan M3 dari M2 (tidak ada kontak).",
            "Contact": "Mahkota/permukaan M3 berkontak langsung dengan M2 tanpa tanda resorpsi akar yang jelas.",
            "Resorption": "Tampak tanda resorpsi akar eksternal (ERR) pada dinding akar M2 akibat tekanan mahkota M3.",
        },
    },
    "cej": {
        "title": "Klasifikasi Level CEJ M2–M3 (4-Kelas)",
        "short_name": "CEJ 4-Class Classification",
        "csv_rel": "processed/m2_m3_cej_4class_labels.csv",
        "classes": CEJ_CLASSES,
        "descriptions": {
            "Independent": "Tidak ada kontak antara M3 dan M2.",
            "Above_CEJ": "Titik kontak berada di koronal / di atas Cementoenamel Junction (CEJ) M2.",
            "At_CEJ": "Titik kontak tepat berada di area Cementoenamel Junction (CEJ) M2.",
            "Below_CEJ": "Titik kontak berada di apikal / di bawah CEJ M2 (zona risiko tinggi ERR pada sementum/dentin akar).",
        },
    },
}


def resolve_data_root(app_dir: Optional[Path] = None) -> Path:
    """Locate the shared `data/` directory from monorepo or standalone deployment."""
    base = app_dir or Path(__file__).resolve().parent
    candidates = [
        base / "data",
        base.parent.parent / "data",
        Path.cwd() / "data",
    ]
    for cand in candidates:
        if (cand / "processed").exists():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate `data/processed/`. Ensure `data/` is present at repo root or linked."
    )


def make_case_key(row: pd.Series) -> str:
    """Create a deterministic unique key per M2-M3 pair."""
    return f"{row['case_id']}_{int(row['m2_fdi'])}_{int(row['m3_fdi'])}"


def load_task_dataset(task_key: str, data_root: Path) -> pd.DataFrame:
    """Load and normalize either the M2-M3 or CEJ dataset."""
    if task_key not in TASK_CONFIG:
        raise ValueError(f"Unknown task_key: {task_key}")

    csv_path = data_root / str(TASK_CONFIG[task_key]["csv_rel"])
    df = pd.read_csv(csv_path)
    df["case_key"] = df.apply(make_case_key, axis=1)

    if "crop_path" in df.columns and "crop_path_npy" not in df.columns:
        df["crop_path_npy"] = df["crop_path"]

    return df


def resolve_image_paths(row: pd.Series, data_root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Resolve `.npy` and `.png` paths relative to `data_root`."""
    npy_path: Optional[Path] = None
    png_path: Optional[Path] = None

    raw_npy = row.get("crop_path_npy") or row.get("crop_path")
    if isinstance(raw_npy, str) and raw_npy.strip():
        rel = raw_npy.replace("\\", "/")
        if rel.startswith("data/"):
            rel = rel[len("data/") :]
        cand = data_root / rel
        if cand.exists():
            npy_path = cand

    raw_png = row.get("image_path_png")
    if isinstance(raw_png, str) and raw_png.strip():
        rel = raw_png.replace("\\", "/")
        if rel.startswith("data/"):
            rel = rel[len("data/") :]
        cand = data_root / rel
        if cand.exists():
            png_path = cand

    if png_path is None:
        # Fallback: look up PNG in custom/labeledbyaimultimodal_4class by filename
        fname = f"{make_case_key(row)}.png"
        matches = list((data_root / "custom" / "labeledbyaimultimodal_4class").glob(f"*/{fname}"))
        if matches:
            png_path = matches[0]

    return npy_path, png_path


def load_sagittal_image(
    row: pd.Series,
    data_root: Path,
    brightness: float = 0.0,
    contrast: float = 1.0,
    invert: bool = False,
) -> Image.Image:
    """Load 224x224 sagittal ROI and apply radiological windowing (brightness/contrast)."""
    npy_path, png_path = resolve_image_paths(row, data_root)

    if npy_path is not None:
        arr = np.load(npy_path).astype(np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
    elif png_path is not None:
        arr = np.asarray(Image.open(png_path).convert("L"), dtype=np.float32) / 255.0
    else:
        arr = np.zeros((224, 224), dtype=np.float32)

    # Apply contrast around midpoint 0.5 and brightness offset
    adjusted = (arr - 0.5) * contrast + 0.5 + brightness
    adjusted = np.clip(adjusted, 0.0, 1.0)
    if invert:
        adjusted = 1.0 - adjusted

    uint8_img = (adjusted * 255.0).astype(np.uint8)
    return Image.fromarray(uint8_img, mode="L")


REVIEW_COLUMNS: List[str] = [
    "task_key",
    "case_key",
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
    "doctor_id",
    "doctor_name",
    "notes",
    "reviewed_at_utc",
]


def normalize_doctor_id(doctor_name: str) -> str:
    """Convert doctor name/initials into a safe, stable identifier for file & row isolation."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", doctor_name.strip().lower()).strip("_")
    return cleaned or "anonymous_doctor"


def get_doctor_reviews_path(reviews_dir: Path, doctor_name: str) -> Path:
    """Return per-doctor CSV path so different doctors never overwrite each other."""
    return reviews_dir / f"reviews_{normalize_doctor_id(doctor_name)}.csv"


def load_reviews(reviews_path: Path) -> pd.DataFrame:
    """Load saved doctor reviews from CSV, or return empty structured DataFrame."""
    if reviews_path.exists() and reviews_path.stat().st_size > 0:
        df = pd.read_csv(reviews_path, dtype={"case_key": str, "task_key": str, "doctor_id": str})
        for col in REVIEW_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[REVIEW_COLUMNS]
    return pd.DataFrame(columns=REVIEW_COLUMNS)


def load_all_doctor_reviews(reviews_dir: Path) -> pd.DataFrame:
    """Combine all per-doctor review CSVs in `reviews_dir` for multi-rater export."""
    if not reviews_dir.exists():
        return pd.DataFrame(columns=REVIEW_COLUMNS)
    frames = [load_reviews(p) for p in sorted(reviews_dir.glob("reviews_*.csv"))]
    if not frames:
        return pd.DataFrame(columns=REVIEW_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def save_review_entry(
    reviews_path: Path,
    task_key: str,
    row: pd.Series,
    is_correct: Optional[bool],
    doctor_label: str,
    status: str,
    doctor_name: str,
    notes: str = "",
    roi_ok: Optional[bool] = None,
    doctor_sagittal_slice: Optional[int] = None,
) -> pd.DataFrame:
    """Upsert a single doctor review decision (scoped by task, case, and doctor_id)."""
    reviews_path.parent.mkdir(parents=True, exist_ok=True)
    df = load_reviews(reviews_path)

    case_key = make_case_key(row)
    doctor_id = normalize_doctor_id(doctor_name)
    mask = (df["task_key"] == task_key) & (df["case_key"] == case_key) & (df["doctor_id"] == doctor_id)
    df = df.loc[~mask].copy()

    new_entry = pd.DataFrame(
        [
            {
                "task_key": task_key,
                "case_key": case_key,
                "case_id": row["case_id"],
                "quadrant": row["quadrant"],
                "m2_fdi": int(row["m2_fdi"]),
                "m3_fdi": int(row["m3_fdi"]),
                "proposed_label": str(row["class_name"]),
                "is_correct": "" if is_correct is None else str(bool(is_correct)),
                "doctor_label": doctor_label,
                "roi_ok": "" if roi_ok is None else str(bool(roi_ok)),
                "doctor_sagittal_slice": "" if doctor_sagittal_slice is None else str(int(doctor_sagittal_slice)),
                "status": status,
                "doctor_id": doctor_id,
                "doctor_name": doctor_name.strip() or "Anonymous Doctor",
                "notes": notes.strip(),
                "reviewed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        ]
    )

    updated = pd.concat([df, new_entry], ignore_index=True)
    updated.to_csv(reviews_path, index=False)
    return updated


def _tour_state_path(reviews_dir: Path) -> Path:
    return reviews_dir / "_tour_seen.json"


def has_seen_tour(reviews_dir: Path, doctor_id: str) -> bool:
    """Return True if this doctor_id has already completed or skipped the onboarding tour."""
    p = _tour_state_path(reviews_dir)
    if not p.exists():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return bool(data.get(doctor_id, False))
    except Exception:
        return False


def mark_tour_seen(reviews_dir: Path, doctor_id: str) -> None:
    """Persist that this doctor_id has completed or skipped the onboarding tour."""
    reviews_dir.mkdir(parents=True, exist_ok=True)
    p = _tour_state_path(reviews_dir)
    data: Dict[str, bool] = {}
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data[doctor_id] = True
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
