"""3D Mesh & Multi-Planar Reconstruction (MPR) helpers for Doctor Review App."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import SimpleITK as sitk
    from skimage.measure import marching_cubes
    import plotly.graph_objects as go

    HAS_3D_DEPS = True
except ImportError:
    HAS_3D_DEPS = False


def find_3d_case_paths(case_id: str, data_root: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate raw 3D CBCT volume (.mha) and ToothFairy2 segmentation mask (.mha)."""
    vol_candidates = [
        data_root / "raw" / f"{case_id}_0000.mha",
        data_root / "raw" / f"{case_id}.mha",
        data_root / "toothfairy2" / "Dataset112_ToothFairy2" / "imagesTr" / f"{case_id}_0000.mha",
    ]
    msk_candidates = [
        data_root / "toothfairy2" / "Dataset112_ToothFairy2" / "labelsTr" / f"{case_id}.mha",
    ]
    vol_path = next((p for p in vol_candidates if p.exists()), None)
    msk_path = next((p for p in msk_candidates if p.exists()), None)
    return vol_path, msk_path


def load_3d_volume_and_mask(
    case_id: str,
    data_root: Path,
    m2_fdi: int,
    m3_fdi: int,
    pad: int = 35,
    full_volume: bool = False,
) -> Optional[Dict[str, object]]:
    """Load 3D CBCT & mask with fast cropped `.npz` disk cache (`data/cache_3d/`)."""
    if not HAS_3D_DEPS:
        return None

    cache_dir = data_root / "cache_3d"
    cache_file = cache_dir / f"{case_id}_{m2_fdi}_{m3_fdi}.npz"

    if not full_volume and cache_file.exists():
        try:
            with np.load(cache_file) as zf:
                return {
                    "vol": zf["vol_crop"].astype(np.float32),
                    "msk": zf["msk_crop"].astype(np.int32),
                    "spacing": tuple(float(v) for v in zf["spacing"]),
                    "bbox": tuple(int(v) for v in zf["bbox"]),
                    "full_shape": tuple(int(v) for v in zf["full_shape"]),
                    "is_cropped": True,
                }
        except Exception:
            pass

    vol_path, msk_path = find_3d_case_paths(case_id, data_root)
    if vol_path is None or msk_path is None:
        return None

    img_sitk = sitk.ReadImage(str(vol_path))
    msk_sitk = sitk.ReadImage(str(msk_path))

    vol = sitk.GetArrayFromImage(img_sitk).astype(np.float32)  # (Z, Y, X)
    msk = sitk.GetArrayFromImage(msk_sitk).astype(np.int32)    # (Z, Y, X)
    spacing = img_sitk.GetSpacing()  # (sx, sy, sz)

    m2_coords = np.argwhere(msk == m2_fdi)
    m3_coords = np.argwhere(msk == m3_fdi)
    if len(m2_coords) == 0 and len(m3_coords) == 0:
        return None

    all_coords = np.vstack([c for c in (m2_coords, m3_coords) if len(c) > 0])
    z0, y0, x0 = np.maximum(all_coords.min(axis=0) - pad, 0)
    z1, y1, x1 = np.minimum(all_coords.max(axis=0) + pad + 1, vol.shape)
    bbox = (int(z0), int(z1), int(y0), int(y1), int(x0), int(x1))
    full_shape = tuple(int(v) for v in vol.shape)

    # Save lightweight cropped disk cache for instant repeat loads
    vol_crop = vol[z0:z1, y0:y1, x0:x1]
    msk_crop = msk[z0:z1, y0:y1, x0:x1]
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_file,
            vol_crop=np.clip(vol_crop, -32768, 32767).astype(np.int16),
            msk_crop=np.clip(msk_crop, 0, 255).astype(np.uint8),
            spacing=np.array(spacing, dtype=np.float64),
            bbox=np.array(bbox, dtype=np.int32),
            full_shape=np.array(full_shape, dtype=np.int32),
        )
    except Exception:
        pass

    if not full_volume:
        return {
            "vol": vol_crop,
            "msk": msk_crop,
            "spacing": spacing,
            "bbox": bbox,
            "full_shape": full_shape,
            "is_cropped": True,
        }

    return {
        "vol": vol,
        "msk": msk,
        "spacing": spacing,
        "bbox": bbox,
        "full_shape": full_shape,
        "is_cropped": False,
    }


def _extract_mesh_trace(
    binary_mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    origin_zyx: Tuple[int, int, int],
    name: str,
    color: str,
    opacity: float = 0.92,
    step_size: int = 2,
):
    """Run marching_cubes on a cropped binary mask and return a Plotly Mesh3d trace."""
    if binary_mask.sum() < 20:
        return None

    verts, faces, _, _ = marching_cubes(binary_mask.astype(np.float32), level=0.5, step_size=step_size)
    # Shift to full-volume voxel coordinates, then scale by physical spacing (mm)
    oz, oy, ox = origin_zyx
    sz, sy, sx = spacing_zyx
    z_mm = (verts[:, 0] + oz) * sz
    y_mm = (verts[:, 1] + oy) * sy
    x_mm = (verts[:, 2] + ox) * sx

    return go.Mesh3d(
        x=x_mm,
        y=y_mm,
        z=z_mm,
        i=faces[:, 0],
        j=faces[:, 1],
        k=faces[:, 2],
        name=name,
        color=color,
        opacity=opacity,
        flatshading=False,
        lighting=dict(ambient=0.45, diffuse=0.8, specular=0.35, roughness=0.4),
        showlegend=True,
    )


def extract_tooth_traces(
    bundle: Dict[str, object],
    m2_fdi: int,
    m3_fdi: int,
    include_context: bool = False,
) -> list:
    """Extract M2, M3, and optional full-anatomy context Mesh3d traces."""
    msk = bundle["msk"]
    sx, sy, sz = bundle["spacing"]
    z0, z1, y0, y1, x0, x1 = bundle["bbox"]

    msk_crop = msk if bundle.get("is_cropped", False) else msk[z0:z1, y0:y1, x0:x1]
    spacing_zyx = (sz, sy, sx)
    origin_zyx = (z0, y0, x0)

    traces = []
    if include_context and not bundle.get("is_cropped", False):
        other_mask = (msk > 0) & (msk != m2_fdi) & (msk != m3_fdi)
        ctx_trace = _extract_mesh_trace(
            other_mask,
            spacing_zyx,
            (0, 0, 0),
            "Struktur Lain (Gigi & Rahang)",
            "#cbd5e1",
            opacity=0.22,
            step_size=4,
        )
        if ctx_trace is not None:
            traces.append(ctx_trace)

    m2_trace = _extract_mesh_trace(msk_crop == m2_fdi, spacing_zyx, origin_zyx, f"M2 (FDI {m2_fdi})", "#2b8cbe", 0.92)
    m3_trace = _extract_mesh_trace(msk_crop == m3_fdi, spacing_zyx, origin_zyx, f"M3 (FDI {m3_fdi})", "#e66101", 0.92)
    if m2_trace is not None:
        traces.append(m2_trace)
    if m3_trace is not None:
        traces.append(m3_trace)
    return traces


def build_3d_figure(
    bundle: Dict[str, object],
    m2_fdi: int,
    m3_fdi: int,
    sagittal_x: int,
    show_slice_plane: bool = True,
    cached_traces: Optional[list] = None,
    full_extent: bool = False,
):
    """Create an interactive Plotly 3D figure of M2, M3, and the current sagittal slice plane."""
    sx, sy, sz = bundle["spacing"]
    z0, z1, y0, y1, x0, x1 = bundle["bbox"]
    fz, fy, _ = bundle.get("full_shape", bundle["vol"].shape)

    traces = list(cached_traces) if cached_traces is not None else extract_tooth_traces(
        bundle, m2_fdi, m3_fdi, include_context=full_extent
    )

    if show_slice_plane:
        x_plane = sagittal_x * sx
        if full_extent:
            y_min, y_max = 0.0, fy * sy
            z_min, z_max = 0.0, fz * sz
        else:
            y_min, y_max = y0 * sy, y1 * sy
            z_min, z_max = z0 * sz, z1 * sz
        traces.append(
            go.Mesh3d(
                x=[x_plane, x_plane, x_plane, x_plane],
                y=[y_min, y_max, y_max, y_min],
                z=[z_min, z_min, z_max, z_max],
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                color="#00e676",
                opacity=0.28,
                name=f"Sagittal Slice #{sagittal_x}",
                showlegend=True,
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        scene=dict(
            xaxis_title="X (Sagittal, mm)",
            yaxis_title="Y (Coronal, mm)",
            zaxis_title="Z (Axial, mm)",
            aspectmode="data",
            bgcolor="#0e1117",
        ),
        margin=dict(l=0, r=0, t=28, b=0),
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig


def render_mpr_slice(
    bundle: Dict[str, object],
    plane: str,
    slice_idx: int,
    m2_fdi: int,
    m3_fdi: int,
    crop_to_roi: bool = True,
    show_mask: bool = True,
    show_fdi_labels: bool = True,
    brightness: float = 0.0,
    contrast: float = 1.0,
    invert: bool = False,
) -> Image.Image:
    """Render a 2D Sagittal (X), Coronal (Y), or Axial (Z) slice with optional M2/M3 overlay."""
    vol = bundle["vol"]
    msk = bundle["msk"]
    z0, z1, y0, y1, x0, x1 = bundle["bbox"]
    is_cropped = bool(bundle.get("is_cropped", False))

    if plane == "sagittal":
        if is_cropped:
            local_x = int(np.clip(slice_idx - x0, 0, vol.shape[2] - 1))
            raw = vol[:, :, local_x]
            mslice = msk[:, :, local_x]
        else:
            raw = vol[:, :, slice_idx]
            mslice = msk[:, :, slice_idx]
            if crop_to_roi:
                raw = raw[z0:z1, y0:y1]
                mslice = mslice[z0:z1, y0:y1]
        # Flip Z so superior is at the top
        raw = np.flipud(raw)
        mslice = np.flipud(mslice)
    elif plane == "coronal":
        if is_cropped:
            local_y = int(np.clip(slice_idx - y0, 0, vol.shape[1] - 1))
            raw = vol[:, local_y, :]
            mslice = msk[:, local_y, :]
        else:
            raw = vol[:, slice_idx, :]
            mslice = msk[:, slice_idx, :]
            if crop_to_roi:
                raw = raw[z0:z1, x0:x1]
                mslice = mslice[z0:z1, x0:x1]
        raw = np.flipud(raw)
        mslice = np.flipud(mslice)
    else:  # axial
        if is_cropped:
            local_z = int(np.clip(slice_idx - z0, 0, vol.shape[0] - 1))
            raw = vol[local_z, :, :]
            mslice = msk[local_z, :, :]
        else:
            raw = vol[slice_idx, :, :]
            mslice = msk[slice_idx, :, :]
            if crop_to_roi:
                raw = raw[y0:y1, x0:x1]
                mslice = mslice[y0:y1, x0:x1]

    # Robust percentile normalization for CBCT HU values
    p1, p99 = np.percentile(raw, (1, 99.5))
    if p99 > p1:
        norm = np.clip((raw - p1) / (p99 - p1), 0.0, 1.0)
    else:
        norm = np.zeros_like(raw, dtype=np.float32)

    norm = np.clip((norm - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    if invert:
        norm = 1.0 - norm

    rgb = np.stack([norm] * 3, axis=-1)
    if show_mask:
        alpha = 0.38
        m2_b = mslice == m2_fdi
        m3_b = mslice == m3_fdi
        rgb[m2_b] = (1.0 - alpha) * rgb[m2_b] + alpha * np.array([0.17, 0.55, 0.75])
        rgb[m3_b] = (1.0 - alpha) * rgb[m3_b] + alpha * np.array([0.90, 0.38, 0.01])

    uint8_rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(uint8_rgb, mode="RGB")

    if show_fdi_labels:
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        h, w = mslice.shape
        for fdi_val, bg_color in [(m2_fdi, (31, 107, 184)), (m3_fdi, (199, 92, 20))]:
            ys, xs = np.where(mslice == fdi_val)
            if len(ys) == 0:
                continue
            cx, cy = int(np.mean(xs)), int(np.mean(ys))
            label = str(fdi_val)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = int(np.clip(cx - tw // 2, 2, max(2, w - tw - 4)))
            ty = int(np.clip(cy - th // 2, 2, max(2, h - th - 4)))
            draw.rectangle([tx - 2, ty - 1, tx + tw + 2, ty + th + 2], fill=bg_color)
            draw.text((tx, ty), label, fill=(255, 255, 255), font=font)

    return img
