"""Preset / custom dataset curation management for Doctor Validation App."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from data_service import make_case_key


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "custom_preset"


def load_split_map(data_root: Path) -> Dict[str, str]:
    """Load `split` (train/val/test) per case_key from master manifest if present."""
    manifest_path = data_root / "manifests" / "dataset_4class_manifest.csv"
    if not manifest_path.exists():
        return {}
    df = pd.read_csv(manifest_path)
    if "split" not in df.columns:
        return {}
    keys = df.apply(make_case_key, axis=1)
    return dict(zip(keys, df["split"].astype(str)))


def _config_path(presets_dir: Path) -> Path:
    return presets_dir / "_active_config.json"


def get_active_preset_id(presets_dir: Path) -> Optional[str]:
    """Return active preset_id, or None if using all 720 cases."""
    cfg_file = _config_path(presets_dir)
    if not cfg_file.exists():
        return None
    try:
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        val = data.get("active_preset_id")
        return str(val) if val else None
    except Exception:
        return None


def set_active_preset_id(presets_dir: Path, preset_id: Optional[str]) -> None:
    """Set or clear the active preset_id."""
    presets_dir.mkdir(parents=True, exist_ok=True)
    _config_path(presets_dir).write_text(
        json.dumps({"active_preset_id": preset_id}, indent=2),
        encoding="utf-8",
    )


def save_preset(
    presets_dir: Path,
    name: str,
    case_keys: List[str],
    description: str = "",
    set_active: bool = True,
) -> Dict[str, object]:
    """Save a curated list of case_keys as a named preset JSON."""
    presets_dir.mkdir(parents=True, exist_ok=True)
    preset_id = _slugify(name)
    unique_keys = list(dict.fromkeys(str(k) for k in case_keys))

    payload = {
        "preset_id": preset_id,
        "name": name.strip() or preset_id,
        "description": description.strip(),
        "count": len(unique_keys),
        "case_keys": unique_keys,
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_path = presets_dir / f"{preset_id}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if set_active:
        set_active_preset_id(presets_dir, preset_id)

    return payload


def list_presets(presets_dir: Path) -> List[Dict[str, object]]:
    """Return all saved presets sorted by name."""
    if not presets_dir.exists():
        return []
    presets: List[Dict[str, object]] = []
    for p in sorted(presets_dir.glob("*.json")):
        if p.name.startswith("_"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if "case_keys" in data:
                presets.append(data)
        except Exception:
            continue
    return presets


def load_preset(presets_dir: Path, preset_id: str) -> Optional[Dict[str, object]]:
    """Load a specific preset by preset_id."""
    p = presets_dir / f"{preset_id}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def delete_preset(presets_dir: Path, preset_id: str) -> None:
    """Delete a preset JSON and clear active pointer if it was active."""
    p = presets_dir / f"{preset_id}.json"
    if p.exists():
        p.unlink()
    if get_active_preset_id(presets_dir) == preset_id:
        set_active_preset_id(presets_dir, None)
