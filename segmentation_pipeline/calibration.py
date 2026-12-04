"""
WSI-level calibration module for cervical cytology morphometry and photometry (`calibration.py`).

Implements a two-level Empirical Bayes hierarchical calibration of:
  1. Clean-glass background intensity (I0) per slide and per patch:
     - Multi-criteria clean-glass pixel isolation (outside segmentation masks, non-saturated,
       white-balanced low chromaticity, spatially smooth via local variance, and low preliminary OD,
       following Beer-Lambert / Macenko et al., ISBI 2009 and Anghel et al., Front. Med. 2019).
     - Automatic variance-component shrinkage (`i0_mode="auto"`, Morris 1983 Empirical Bayes):
       adapts seamlessly between locked-exposure WSI scanners (between-patch variance ~ 0, strong
       pooling toward I0_slide) and variable-exposure microscopy fields (high between-patch variance,
       trusting clean local glass while shrinking dense/obscured fields toward I0_slide).
  2. Internal reference "mean cell" ("célula média") across the WSI:
     - Strict selection of well-preserved, mononucleated normal intermediate squamous cells
       (The Bethesda System, Nayar & Wilbur 2015; ESACP DNA-ICM consensus, Haroske et al. 1998),
       avoiding contamination from pyknotic superficial nuclei and karyomegalic ASC-US/LSIL cells.
     - Log-MAD outlier rejection, bootstrap 95% confidence intervals, ESACP sample-size (n >= 30)
       and median precision-CV (<= 5%) quality control, and Empirical Bayes log-shrinkage toward
       configurable laboratory/scanner priors (`LabPrior`) or Bethesda priors when n is small.

Stage-2 features included:
  - Spatial 2D flat-field / vignetting gain correction v(x, y) learned across clean-glass
    regions of slide tiles (smooth quadratic polynomial surface normalized to median 1.0)
    plus configurable dark/glare black-level offset z: I_corr = (I - z) / v(x, y).
  - Hardened scale-free (mpp == 0) reference-cell selection via half-sample mode, asymmetric
    right-tail rejection, and superficial pyknotic cross-anchoring.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import json
import math

import numpy as np
import scipy.ndimage as ndi
from skimage.draw import polygon2mask


# --------------------------------------------------------------------------------------
# Helper statistics (robust log-MAD, KDE mode, vectorized bootstrap)
# --------------------------------------------------------------------------------------
MAD_SCALE = 1.4826  # consistency constant for normal distributions


def _robust_mad(values: np.ndarray) -> float:
    """Scaled Median Absolute Deviation (1.4826 * median(|x - median(x)|))."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 2:
        return 0.0
    med = float(np.median(vals))
    return float(MAD_SCALE * np.median(np.abs(vals - med)))


def _histogram_kde_mode(hist: np.ndarray, bandwidth: float = 2.0, min_bin: int = 1, max_bin: int = 254) -> float:
    """Smoothed mode over a 256-bin intensity histogram, avoiding 0 and 255 clipping bins."""
    h = np.asarray(hist, dtype=float).copy()
    if h.shape[0] < 256:
        h = np.pad(h, (0, 256 - h.shape[0]))
    lo = max(0, int(min_bin))
    hi = min(255, int(max_bin))
    sub = np.zeros_like(h)
    sub[lo : hi + 1] = h[lo : hi + 1]
    if sub.sum() <= 0:
        if h.sum() <= 0:
            return float("nan")
        sub = h
    radius = max(1, int(math.ceil(3.0 * bandwidth)))
    grid = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (grid / max(bandwidth, 1e-3)) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(sub, kernel, mode="same")
    peak = int(np.argmax(smooth))
    # Parabolic sub-bin refinement when interior
    if 0 < peak < 255:
        y0, y1, y2 = smooth[peak - 1], smooth[peak], smooth[peak + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12 and y1 >= y0 and y1 >= y2:
            delta = 0.5 * (y0 - y2) / denom
            if abs(delta) <= 1.0:
                return float(peak + delta)
    return float(peak)


def _histogram_quantile(hist: np.ndarray, q: float, min_bin: int = 0, max_bin: int = 255) -> float:
    """Exact quantile from a 256-bin nonnegative histogram."""
    h = np.asarray(hist, dtype=float).copy()
    lo = max(0, int(min_bin))
    hi = min(len(h) - 1, int(max_bin))
    mask_h = np.zeros_like(h)
    mask_h[lo : hi + 1] = h[lo : hi + 1]
    total = mask_h.sum()
    if total <= 0:
        total = h.sum()
        if total <= 0:
            return float("nan")
        mask_h = h
    cdf = np.cumsum(mask_h) / total
    q_clamped = float(np.clip(q, 0.0, 1.0))
    idx = int(np.searchsorted(cdf, q_clamped, side="left"))
    return float(np.clip(idx, 0, len(h) - 1))


def _log_mad_inliers(values: np.ndarray, mad_z: float = 3.0) -> Tuple[np.ndarray, int]:
    """Filter strictly positive values using symmetric log-space MAD outlier rejection.

    Working in log-space handles multiplicative cytomorphometric skewness naturally
    (e.g., 2.5x-3x karyomegalic ASC-US/LSIL outliers vs normal intermediate nuclei).
    """
    vals = np.asarray(values, dtype=float)
    finite_pos = vals[np.isfinite(vals) & (vals > 0)]
    if len(finite_pos) < 4 or mad_z <= 0:
        return finite_pos, 0
    logs = np.log(finite_pos)
    med_log = float(np.median(logs))
    mad_log = _robust_mad(logs)
    if mad_log <= 1e-9:
        return finite_pos, 0
    keep = np.abs(logs - med_log) <= mad_z * mad_log
    if int(keep.sum()) < max(2, len(finite_pos) // 3):
        return finite_pos, 0
    return finite_pos[keep], int((~keep).sum())


def _half_sample_mode(values: np.ndarray) -> float:
    """Estimate the densest primary mode via Bickel & Frühwirth (2006) half-sample mode."""
    x = np.sort(np.asarray(values, dtype=float))
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return float("nan")
    while len(x) > 3:
        m = int(math.ceil(len(x) / 2.0))
        diffs = x[m - 1 :] - x[: len(x) - m + 1]
        i = int(np.argmin(diffs))
        x = x[i : i + m]
    if len(x) <= 2:
        return float(np.mean(x))
    return float(0.5 * (x[0] + x[1])) if (x[1] - x[0]) <= (x[2] - x[1]) else float(0.5 * (x[1] + x[2]))


def _compute_clean_glass_grid(
    inten_net: np.ndarray,
    glass_mask: np.ndarray,
    ref_level: float,
    grid_size: int = 16,
) -> Tuple[List[List[Optional[float]]], List[List[int]]]:
    """Summarize spatial clean-glass intensities on a coarse grid normalized by `ref_level`."""
    h, w = inten_net.shape[:2]
    g = int(max(4, grid_size))
    denom = max(float(ref_level), 1.0)
    r_edges = np.linspace(0, h, g + 1, dtype=int)
    c_edges = np.linspace(0, w, g + 1, dtype=int)
    grid_vals: List[List[Optional[float]]] = [[None] * g for _ in range(g)]
    grid_cnts: List[List[int]] = [[0] * g for _ in range(g)]
    for i in range(g):
        r0, r1 = int(r_edges[i]), int(r_edges[i + 1])
        for j in range(g):
            c0, c1 = int(c_edges[j]), int(c_edges[j + 1])
            m = glass_mask[r0:r1, c0:c1]
            cnt = int(m.sum())
            if cnt >= 12:
                grid_vals[i][j] = float(np.median(inten_net[r0:r1, c0:c1][m]) / denom)
                grid_cnts[i][j] = cnt
    return grid_vals, grid_cnts


def _eval_poly2_basis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Design matrix [1, x, y, x^2, x*y, y^2] for normalized coordinates in [-1, 1]."""
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


def _evaluate_flat_field_points(
    coefs: Optional[Sequence[float]],
    xs_norm: np.ndarray,
    ys_norm: np.ndarray,
    clip_range: Tuple[float, float] = (0.55, 1.50),
) -> np.ndarray:
    """Evaluate fitted quadratic flat-field shading v(x, y) at normalized points in [-1, 1]."""
    xs = np.asarray(xs_norm, dtype=np.float64)
    if coefs is None or len(coefs) != 6:
        return np.ones_like(xs, dtype=np.float64)
    ys = np.asarray(ys_norm, dtype=np.float64)
    design = _eval_poly2_basis(xs, ys)
    v = design @ np.asarray(coefs, dtype=np.float64)
    return np.clip(v, clip_range[0], clip_range[1])


def _evaluate_flat_field(
    coefs: Optional[Sequence[float]],
    height: int,
    width: int,
    clip_range: Tuple[float, float] = (0.55, 1.50),
) -> np.ndarray:
    """Evaluate 2D flat-field gain map v(y, x) of shape (height, width) cleanly."""
    if coefs is None or len(coefs) != 6:
        return np.ones((height, width), dtype=np.float32)
    c0, c1, c2, c3, c4, c5 = [float(v) for v in coefs]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    surface = c0 + c1 * xs + c2 * ys + c3 * (xs * xs) + c4 * (xs * ys) + c5 * (ys * ys)
    return np.clip(surface, clip_range[0], clip_range[1]).astype(np.float32)


def _fit_flat_field_surface(
    grids_vals: Sequence[List[List[Optional[float]]]],
    grids_cnts: Sequence[List[List[int]]],
    min_coverage: float = 0.25,
    min_range: float = 0.015,
    ridge: float = 1e-2,
) -> Optional[List[float]]:
    """Fit a smooth 2D quadratic shading surface v(x, y) across clean-glass tile bins."""
    if not grids_vals:
        return None
    g = len(grids_vals[0])
    # Aggregate bin-wise robust medians across patches (every patch already normalized to its median glass)
    bin_centers = (np.arange(g, dtype=np.float64) + 0.5) / g * 2.0 - 1.0
    xs_obs, ys_obs, zs_obs, ws_obs = [], [], [], []
    covered_bins = 0
    for i in range(g):
        for j in range(g):
            vals_ij = []
            cnts_ij = []
            for gv, gc in zip(grids_vals, grids_cnts):
                v = gv[i][j]
                c = gc[i][j]
                if v is not None and c > 0 and np.isfinite(v) and 0.40 <= v <= 1.80:
                    vals_ij.append(float(v))
                    cnts_ij.append(float(c))
            if vals_ij:
                covered_bins += 1
                w_arr = np.asarray(cnts_ij, dtype=np.float64)
                z_arr = np.asarray(vals_ij, dtype=np.float64)
                # Weighted median approximation via weighted average if trimmed, or median across patches
                z_med = float(np.median(z_arr)) if len(z_arr) >= 3 else float(np.sum(w_arr * z_arr) / np.sum(w_arr))
                xs_obs.append(bin_centers[j])
                ys_obs.append(bin_centers[i])
                zs_obs.append(z_med)
                ws_obs.append(math.sqrt(float(w_arr.sum())))

    if covered_bins / float(g * g) < min_coverage or len(xs_obs) < 12:
        return None

    X = _eval_poly2_basis(np.asarray(xs_obs), np.asarray(ys_obs))
    z = np.asarray(zs_obs, dtype=np.float64)
    w = np.asarray(ws_obs, dtype=np.float64)

    # Huber-like IRLS weighted ridge regression (3 iterations)
    reg = np.diag([0.0, ridge, ridge, ridge, ridge, ridge])
    weights = w.copy()
    beta = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for _ in range(4):
        Xw = X * weights[:, None]
        lhs = Xw.T @ X + reg
        rhs = Xw.T @ z + np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        beta = np.linalg.solve(lhs, rhs)
        resid = z - (X @ beta)
        scale = max(_robust_mad(resid), 0.01)
        huber = np.minimum(1.0, (1.5 * scale) / np.maximum(np.abs(resid), 1e-6))
        weights = w * huber

    # Normalize coefficients so median surface over [-1, 1]^2 equals 1.0
    grid_eval = _evaluate_flat_field(beta.tolist(), 33, 33)
    med_v = float(np.median(grid_eval))
    if not np.isfinite(med_v) or med_v <= 0.1:
        return None
    beta = beta / med_v
    norm_grid = _evaluate_flat_field(beta.tolist(), 33, 33)
    rng_v = float(norm_grid.max() - norm_grid.min())
    if rng_v < min_range:
        return None
    return [round(float(c), 6) for c in beta.tolist()]


def _bootstrap_median_ci(
    values: np.ndarray, n_bootstrap: int = 400, rng: Optional[np.random.Generator] = None
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return (ci95_low, ci95_high, relative_se) for the sample median."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return None, None, None
    med = float(np.median(vals))
    if n == 1 or n_bootstrap <= 0:
        return med, med, None
    if rng is None:
        rng = np.random.default_rng(42)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_meds = np.median(vals[idx], axis=1)
    lo, hi = np.percentile(boot_meds, [2.5, 97.5])
    se = float(np.std(boot_meds, ddof=1))
    rel_se = float(se / abs(med)) if abs(med) > 1e-12 else None
    return float(lo), float(hi), rel_se


def _clean_json_value(obj: Any) -> Any:
    """Recursively sanitize numpy types and non-finite floats for JSON serialization."""
    if isinstance(obj, dict):
        return {str(k): _clean_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json_value(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


# --------------------------------------------------------------------------------------
# Priors and Calibration Data Structures
# --------------------------------------------------------------------------------------
@dataclass
class LabPrior:
    """Configurable laboratory / scanner prior for Empirical Bayes reference shrinkage.

    Can represent either:
      - A generic textbook Bethesda prior (`LabPrior.bethesda_default(...)`), where only
        nuclear area has a physical µm² anchor (~34–36 µm²) and optical/textural metrics
        remain unanchored (`None`) because OD and entropy depend on stain & scanner; or
      - An empirical scanner/laboratory prior learned across multiple slides via
        `LabPrior.from_calibrations(...)` or `LabPrior.from_reference_table(...)`, which
        anchors A_ref, OD_ref, E_ref, Ac_ref, NC_ref, and Cyto_OD_ref with measured
        between-slide log-dispersions (`tau_log_*`).
    """

    name: str = "bethesda_default"
    specimen_type: Optional[str] = None
    mpp: float = 0.0
    intensity_channel: str = "red"
    a_ref: Optional[float] = None
    od_ref: Optional[float] = None
    e_ref: Optional[float] = None
    ac_ref: Optional[float] = None
    nc_ref: Optional[float] = None
    cyto_od_ref: Optional[float] = None
    i0_prior: Optional[float] = None
    black_level: float = 0.0
    # Between-slide / prior uncertainty in natural-log space (~0.28 => ~32% scale uncertainty)
    tau_log: Dict[str, float] = field(
        default_factory=lambda: {
            "a_ref": 0.28,
            "od_ref": 0.25,
            "e_ref": 0.12,
            "ac_ref": 0.30,
            "nc_ref": 0.30,
            "cyto_od_ref": 0.30,
        }
    )

    @classmethod
    def bethesda_default(
        cls,
        specimen_type: Optional[str] = None,
        mpp: float = 0.0,
        intensity_channel: str = "red",
    ) -> "LabPrior":
        """Standard Bethesda 3rd ed. (Nayar & Wilbur 2015) prior when no lab slides exist yet."""
        spec = (specimen_type or "").strip().upper()
        if mpp and mpp > 0:
            if spec in ("CONVENTIONAL", "CPS", "CONVENCIONAL"):
                a0 = 36.0
            elif spec in ("LIQUID_BASED", "LBC", "CML", "THINPREP", "SUREPATH"):
                a0 = 34.0
            else:
                a0 = 35.0
            ac0 = 1000.0
        else:
            a0 = None
            ac0 = None
        return cls(
            name="bethesda_default",
            specimen_type=specimen_type,
            mpp=float(mpp or 0.0),
            intensity_channel=intensity_channel,
            a_ref=a0,
            od_ref=None,
            e_ref=None,
            ac_ref=ac0,
            nc_ref=0.038,
            cyto_od_ref=None,
        )

    @classmethod
    def from_calibrations(
        cls,
        calibrations: Sequence["SlideCalibration"],
        name: str = "empirical_lab_prior",
    ) -> "LabPrior":
        """Fit a scanner/laboratory prior from a collection of SlideCalibration objects."""
        if not calibrations:
            raise ValueError("calibrations must be non-empty to fit LabPrior")
        first = calibrations[0]
        metrics = ("a_ref", "od_ref", "e_ref", "ac_ref", "nc_ref", "cyto_od_ref")
        values_map: Dict[str, Optional[float]] = {}
        tau_map: Dict[str, float] = {}
        for m in metrics:
            vals = []
            for cal in calibrations:
                est = cal.reference_cell.get(m)
                if est is not None and est.raw_median is not None and est.raw_median > 0 and est.n >= 1:
                    vals.append(float(est.raw_median))
            if vals:
                arr = np.asarray(vals, dtype=float)
                values_map[m] = float(np.median(arr))
                mad_log = _robust_mad(np.log(arr)) if len(arr) >= 3 else 0.15
                tau_map[m] = float(np.clip(mad_log, 0.05, 0.35))
            else:
                values_map[m] = None
                tau_map[m] = 0.25
        i0_vals = [cal.i0_slide for cal in calibrations if cal.i0_slide is not None and np.isfinite(cal.i0_slide)]
        bl_vals = [cal.black_level for cal in calibrations if getattr(cal, "black_level", None) is not None and np.isfinite(cal.black_level)]
        return cls(
            name=name,
            specimen_type=first.specimen_type,
            mpp=first.mpp,
            intensity_channel=first.intensity_channel,
            a_ref=values_map["a_ref"],
            od_ref=values_map["od_ref"],
            e_ref=values_map["e_ref"],
            ac_ref=values_map["ac_ref"],
            nc_ref=values_map["nc_ref"],
            cyto_od_ref=values_map["cyto_od_ref"],
            i0_prior=float(np.median(i0_vals)) if i0_vals else None,
            black_level=float(np.median(bl_vals)) if bl_vals else 0.0,
            tau_log=tau_map,
        )

    def to_dict(self) -> Dict[str, Any]:
        return _clean_json_value(asdict(self))

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LabPrior":
        d = dict(data)
        d.setdefault("black_level", 0.0)
        return cls(**d)

    def save(self, path: Union[str, Path], indent: int = 2) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=indent, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LabPrior":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class PatchBackgroundStats:
    """Per-patch background diagnostics and hierarchical I0 estimate."""

    patch_id: str
    raw_p99: float
    clean_glass_i0: Optional[float]
    calibrated_i0: float
    shrinkage_weight: float
    clean_glass_fraction: float
    clean_glass_px: int
    clean_glass_std: Optional[float]
    saturated_fraction: float
    bg_od_p95: Optional[float]
    white_point_rgb: Tuple[float, float, float]
    qc_flags: List[str] = field(default_factory=list)


@dataclass
class ReferenceMetricEstimate:
    """Robust slide-level estimate and QC metadata for one attribute of the reference cell."""

    value: Optional[float]
    raw_median: Optional[float]
    prior_value: Optional[float]
    shrinkage_weight: float
    n: int
    n_outliers_removed: int
    population_cv: Optional[float]
    robust_cv: Optional[float]
    estimator_cv: Optional[float]
    ci95: Tuple[Optional[float], Optional[float]]
    source: str


@dataclass
class SlideCalibration:
    """Immutable-like audit artifact representing the full WSI-level calibration."""

    slide_id: str
    mpp: float
    intensity_channel: str
    specimen_type: Optional[str]
    i0_mode: str
    i0_slide: float
    i0_between_patch_std: float
    bg_od_p95: float
    bg_noise_std: float
    n_patches: int
    n_total_nuclei: int
    n_ref_candidates_raw: int
    n_ref_inliers: int
    esacp_qc: Dict[str, Any]
    reference_cell: Dict[str, ReferenceMetricEstimate]
    patch_backgrounds: Dict[str, PatchBackgroundStats] = field(default_factory=dict)
    reference_keys: List[str] = field(default_factory=list)
    calibrator_config: Dict[str, Any] = field(default_factory=dict)
    black_level: float = 0.0
    flat_field_coefs: Optional[List[float]] = None
    qc_flags: List[str] = field(default_factory=list)

    @property
    def has_spatial_correction(self) -> bool:
        return bool(self.flat_field_coefs is not None or abs(float(self.black_level)) > 1e-9)

    def correct_intensity(self, patch_or_intensity: Any) -> np.ndarray:
        """Apply black-level offset subtraction and spatial flat-field division (I - z) / v(x, y).

        Returns the original array untouched when neither black_level nor flat_field_coefs is active.
        """
        arr = getattr(patch_or_intensity, "intensity", patch_or_intensity)
        if not self.has_spatial_correction:
            return arr
        out = np.asarray(arr, dtype=np.float32)
        if abs(float(self.black_level)) > 1e-9:
            out = np.maximum(out - float(self.black_level), 1.0)
        if self.flat_field_coefs is not None and out.ndim >= 2:
            h, w = out.shape[:2]
            v = _evaluate_flat_field(self.flat_field_coefs, h, w)
            out = np.clip(out / v, 1.0, 255.0)
        return out

    @property
    def a_ref(self) -> Optional[float]:
        est = self.reference_cell.get("a_ref")
        return est.value if est is not None else None

    @property
    def od_ref(self) -> Optional[float]:
        est = self.reference_cell.get("od_ref")
        return est.value if est is not None else None

    @property
    def e_ref(self) -> Optional[float]:
        est = self.reference_cell.get("e_ref")
        return est.value if est is not None else None

    @property
    def ac_ref(self) -> Optional[float]:
        est = self.reference_cell.get("ac_ref")
        return est.value if est is not None else None

    @property
    def nc_ref(self) -> Optional[float]:
        est = self.reference_cell.get("nc_ref")
        return est.value if est is not None else None

    @property
    def cyto_od_ref(self) -> Optional[float]:
        est = self.reference_cell.get("cyto_od_ref")
        return est.value if est is not None else None

    def get_i0(self, patch_or_id: Any = None) -> float:
        """Resolve calibrated I0 for a registered patch ID, a Patch object, or the slide."""
        if patch_or_id is None:
            return float(self.i0_slide)
        if isinstance(patch_or_id, (str, Path)):
            key = str(patch_or_id)
            if key in self.patch_backgrounds:
                return float(self.patch_backgrounds[key].calibrated_i0)
            stem = Path(key).stem
            if stem in self.patch_backgrounds:
                return float(self.patch_backgrounds[stem].calibrated_i0)
            return float(self.i0_slide)

        # Assume Patch-like object
        img_path = getattr(patch_or_id, "image_path", None)
        if img_path is not None:
            for candidate in (str(img_path), Path(img_path).name, Path(img_path).stem):
                if candidate in self.patch_backgrounds:
                    return float(self.patch_backgrounds[candidate].calibrated_i0)

        if self.i0_mode == "slide":
            return float(self.i0_slide)

        # On-the-fly hierarchical shrinkage for an unseen patch from the same slide
        cfg = self.calibrator_config or {}
        info = measure_patch_background(
            patch_rgb=patch_or_id.patch,
            intensity=patch_or_id.intensity,
            polygons=getattr(patch_or_id, "polygons", None),
            glass_max_od=cfg.get("glass_max_od", 0.08),
            glass_max_saturation=cfg.get("glass_max_saturation", 0.12),
            glass_max_local_std=cfg.get("glass_max_local_std", 4.0),
            glass_quantile=cfg.get("glass_quantile", 0.80),
            black_level=self.black_level,
        )
        i0_hat = info["clean_glass_i0"]
        if i0_hat is not None and self.flat_field_coefs is not None:
            v_bar = _weighted_grid_flat_field_mean(
                self.flat_field_coefs,
                info.get("bg_grid_counts"),
                info.get("glass_grid_counts"),
            )
            if v_bar is not None and v_bar > 0.2:
                i0_hat = float(i0_hat / v_bar)
        n_px = info["clean_glass_px"]
        frac = info["clean_glass_fraction"]
        min_px = int(cfg.get("min_glass_px", 200))
        if i0_hat is None or not np.isfinite(i0_hat) or n_px < min_px:
            return float(self.i0_slide)
        if self.i0_mode == "patch":
            return float(i0_hat)
        f_ref = float(cfg.get("ref_glass_fraction", 0.10))
        sigma0 = float(cfg.get("sigma0_glass", 2.0))
        nu2 = (sigma0 ** 2) / max(frac / max(f_ref, 1e-6), 1e-6)
        tau2 = float(self.i0_between_patch_std ** 2)
        w = tau2 / (tau2 + nu2) if (tau2 + nu2) > 0 else 0.0
        return float(w * i0_hat + (1.0 - w) * self.i0_slide)

    def is_calibrated_reference_cell(
        self,
        *,
        patch_id: Optional[str] = None,
        cell_idx: Optional[int] = None,
        high_conf: bool = True,
        num_nuclei: int = 1,
        nuc_solidity: float = 1.0,
        maturity: str = "intermediaria",
        area_nuclear: Optional[float] = None,
        area_cell: Optional[float] = None,
        nc_ratio: Optional[float] = None,
    ) -> bool:
        """Check whether a cell meets the calibrated reference-cell ("célula média") criteria."""
        if patch_id is not None and cell_idx is not None and self.reference_keys:
            key = f"{patch_id}:C{cell_idx}"
            if key in self.reference_keys:
                return True
        if not high_conf or num_nuclei != 1:
            return False
        min_sol = float(self.calibrator_config.get("min_nuc_solidity", 0.92))
        if nuc_solidity < min_sol:
            return False
        mat_norm = "intermediaria" if maturity == "intermediária" else maturity
        if mat_norm != "intermediaria":
            return False
        if nc_ratio is not None and nc_ratio > 0.12:
            return False
        if self.mpp and self.mpp > 0:
            bounds = self.calibrator_config.get("nuc_area_um2_bounds", (18.0, 68.0))
            if bounds is not None and area_nuclear is not None:
                if not (bounds[0] <= area_nuclear <= bounds[1]):
                    return False
            if area_cell is not None and area_cell < 600.0:
                return False
        elif self.a_ref is not None and self.a_ref > 0 and area_nuclear is not None:
            if not (0.45 * self.a_ref <= area_nuclear <= 1.65 * self.a_ref):
                return False
        return True

    def to_ref_dict(self) -> Dict[str, Any]:
        """Format reference parameters compatibly with `Patch.estimate_reference()` (`P2`)."""
        src = {}
        out: Dict[str, Any] = {"n_ref": int(self.n_ref_inliers), "source": src}
        for key in ("a_ref", "od_ref", "e_ref", "ac_ref", "nc_ref", "cyto_od_ref"):
            est = self.reference_cell.get(key)
            if est is not None:
                out[key] = est.value
                src[key] = est.source
                out[f"n_{key}"] = int(est.n)
            else:
                out[key] = None
                src[key] = "none"
                out[f"n_{key}"] = 0
        out["slide_id"] = self.slide_id
        out["i0_slide"] = self.i0_slide
        out["black_level"] = self.black_level
        out["flat_field_applied"] = self.flat_field_coefs is not None
        out["qc_flags"] = list(self.qc_flags)
        out["esacp_qc"] = dict(self.esacp_qc)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return _clean_json_value(asdict(self))

    def save(self, path: Union[str, Path], indent: int = 2) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=indent, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SlideCalibration":
        ref_map = {
            k: ReferenceMetricEstimate(
                value=v["value"],
                raw_median=v["raw_median"],
                prior_value=v["prior_value"],
                shrinkage_weight=float(v["shrinkage_weight"]),
                n=int(v["n"]),
                n_outliers_removed=int(v["n_outliers_removed"]),
                population_cv=v["population_cv"],
                robust_cv=v["robust_cv"],
                estimator_cv=v["estimator_cv"],
                ci95=(v["ci95"][0], v["ci95"][1]) if v.get("ci95") else (None, None),
                source=str(v["source"]),
            )
            for k, v in data.get("reference_cell", {}).items()
        }
        bg_map = {
            k: PatchBackgroundStats(
                patch_id=str(v["patch_id"]),
                raw_p99=float(v["raw_p99"]),
                clean_glass_i0=v["clean_glass_i0"],
                calibrated_i0=float(v["calibrated_i0"]),
                shrinkage_weight=float(v["shrinkage_weight"]),
                clean_glass_fraction=float(v["clean_glass_fraction"]),
                clean_glass_px=int(v["clean_glass_px"]),
                clean_glass_std=v["clean_glass_std"],
                saturated_fraction=float(v["saturated_fraction"]),
                bg_od_p95=v.get("bg_od_p95"),
                white_point_rgb=tuple(v["white_point_rgb"]),
                qc_flags=list(v.get("qc_flags", [])),
            )
            for k, v in data.get("patch_backgrounds", {}).items()
        }
        ff_raw = data.get("flat_field_coefs")
        ff_coefs = [float(x) for x in ff_raw] if ff_raw is not None else None
        return cls(
            slide_id=str(data["slide_id"]),
            mpp=float(data["mpp"]),
            intensity_channel=str(data["intensity_channel"]),
            specimen_type=data.get("specimen_type"),
            i0_mode=str(data["i0_mode"]),
            i0_slide=float(data["i0_slide"]),
            i0_between_patch_std=float(data["i0_between_patch_std"]),
            bg_od_p95=float(data.get("bg_od_p95", 0.0) or 0.0),
            bg_noise_std=float(data.get("bg_noise_std", 0.0) or 0.0),
            n_patches=int(data["n_patches"]),
            n_total_nuclei=int(data["n_total_nuclei"]),
            n_ref_candidates_raw=int(data["n_ref_candidates_raw"]),
            n_ref_inliers=int(data["n_ref_inliers"]),
            esacp_qc=dict(data.get("esacp_qc", {})),
            reference_cell=ref_map,
            patch_backgrounds=bg_map,
            reference_keys=list(data.get("reference_keys", [])),
            calibrator_config=dict(data.get("calibrator_config", {})),
            black_level=float(data.get("black_level", 0.0) or 0.0),
            flat_field_coefs=ff_coefs,
            qc_flags=list(data.get("qc_flags", [])),
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SlideCalibration":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _weighted_grid_flat_field_mean(
    coefs: Sequence[float],
    bg_grid_counts: Optional[Sequence[Sequence[int]]],
    glass_grid_counts: Optional[Sequence[Sequence[int]]] = None,
) -> Optional[float]:
    """Compute pixel-weighted mean of v(x, y) over a patch's sampled glass bins."""
    cnts_src = glass_grid_counts if glass_grid_counts is not None else bg_grid_counts
    if cnts_src is None:
        return None
    cnts = np.asarray(cnts_src, dtype=np.float64)
    total = float(cnts.sum())
    if total <= 0:
        return None
    g = cnts.shape[0]
    centers = (np.arange(g, dtype=np.float64) + 0.5) / g * 2.0 - 1.0
    xs_g, ys_g = np.meshgrid(centers, centers)
    v_grid = _evaluate_flat_field_points(coefs, xs_g.ravel(), ys_g.ravel()).reshape(g, g)
    return float((v_grid * cnts).sum() / total)


# --------------------------------------------------------------------------------------
# Clean-Glass Background Isolation
# --------------------------------------------------------------------------------------
def measure_patch_background(
    patch_rgb: np.ndarray,
    intensity: np.ndarray,
    polygons: Optional[Sequence[Tuple[int, np.ndarray]]] = None,
    glass_max_od: float = 0.08,
    glass_max_saturation: float = 0.12,
    glass_max_local_std: float = 4.0,
    glass_quantile: Union[float, str] = 0.80,
    smooth_window: int = 5,
    black_level: float = 0.0,
    grid_size: int = 16,
) -> Dict[str, Any]:
    """Isolate clean-glass background pixels in a patch and summarize their intensity distribution.

    Physical criteria:
      1. Outside all annotated cell/nuclear polygons (if provided).
      2. Non-saturated (`RGB < 255`) to reject specular glare / sensor clipping (unless the
         entire patch is heavily overexposed).
      3. White-point-compensated low chromaticity: normalizes RGB by the 99.5th non-saturated
         percentile per channel so microscopes with warm/yellow halogen lamps are treated
         equally to white-balanced WSI scanners, while colored Pap stains (hematoxylin, OG-6,
         EA) are excluded.
      4. Spatially smooth (`local_std <= glass_max_local_std`) to reject unsegmented cell
         borders, mucus strands, erythrocytes, neutrophils, and Becke refraction fringes.
      5. Within Beer-Lambert clear-glass transmittance (`-log10(I / I_top) <= glass_max_od`)
         on `inten_net = max(I - black_level, 1)` when `black_level > 0`.
    """
    h, w = intensity.shape[:2]
    total_px = h * w
    inten_f = intensity.astype(np.float64)
    z_off = float(black_level or 0.0)
    inten_net = np.maximum(inten_f - z_off, 1.0) if abs(z_off) > 1e-9 else inten_f
    raw_p99 = float(np.percentile(inten_f, 99))

    occupied = np.zeros((h, w), dtype=bool)
    if polygons:
        for _, poly in polygons:
            if len(poly) >= 3:
                occupied |= polygon2mask((h, w), poly[:, ::-1])

    sat255_mask = (patch_rgb >= 255).any(axis=2)
    sat255_frac = float(sat255_mask.mean())
    qc_flags: List[str] = []
    if sat255_frac > 0.05:
        qc_flags.append("high_saturation_255")

    # Exclude clipped 255 pixels unless >50% of non-occupied pixels are clipped
    free = ~occupied
    nonsat = free & (~sat255_mask)
    if nonsat.sum() < max(100, int(0.10 * free.sum())):
        nonsat = free
        if sat255_frac > 0.25:
            qc_flags.append("overexposed_fallback")

    # White-point estimation on non-saturated free pixels (handles warm/cool lamp casts)
    wp = []
    for c in range(3):
        ch_vals = patch_rgb[..., c][nonsat]
        wp.append(float(np.percentile(ch_vals, 99.5)) if len(ch_vals) else 254.0)
    wp_arr = np.maximum(np.asarray(wp, dtype=np.float64), 1.0)

    rgb_norm = patch_rgb.astype(np.float64) / wp_arr[None, None, :]
    mx = rgb_norm.max(axis=2)
    mn = rgb_norm.min(axis=2)
    wb_sat = (mx - mn) / np.maximum(mx, 1e-6)

    # Local spatial roughness in intensity channel
    mean_i = ndi.uniform_filter(inten_f, size=smooth_window)
    mean_i2 = ndi.uniform_filter(inten_f * inten_f, size=smooth_window)
    local_std = np.sqrt(np.maximum(mean_i2 - mean_i * mean_i, 0.0))

    free_vals = inten_net[nonsat]
    i_top = float(np.percentile(free_vals, 99.5)) if len(free_vals) else raw_p99
    min_i_glass = i_top * (10.0 ** (-glass_max_od))

    smooth_neutral = nonsat & (wb_sat <= glass_max_saturation) & (local_std <= glass_max_local_std)
    glass_mask = smooth_neutral & (inten_net >= min_i_glass)
    # Wider shading mask (down to 0.50 * i_top) so darkened vignetting corners still contribute to flat-field
    vignette_mask = smooth_neutral & (inten_net >= 0.50 * i_top)
    n_glass = int(glass_mask.sum())
    glass_frac = float(n_glass / max(total_px, 1))

    hist = np.zeros(256, dtype=np.int64)
    if n_glass > 0:
        g_vals = inten_net[glass_mask]
        hist = np.bincount(np.clip(np.rint(g_vals).astype(np.int64), 0, 255), minlength=256)
        if glass_quantile == "mode":
            clean_i0 = _histogram_kde_mode(hist, bandwidth=1.5, min_bin=1, max_bin=254)
        elif glass_quantile == "median":
            clean_i0 = float(np.median(g_vals))
        else:
            clean_i0 = float(np.percentile(g_vals, float(glass_quantile) * 100.0))
        glass_std = float(_robust_mad(g_vals))
        local_noise_std = float(np.median(local_std[glass_mask]))
        od_glass = np.maximum(0.0, -np.log10(np.clip(g_vals.astype(float), 1.0, None) / max(clean_i0, 1.0)))
        bg_od_p95 = float(np.percentile(od_glass, 95))
        bg_grid_norm, bg_grid_counts = _compute_clean_glass_grid(
            inten_net, vignette_mask, clean_i0, grid_size=grid_size
        )
        _, glass_grid_counts = _compute_clean_glass_grid(
            inten_net, glass_mask, clean_i0, grid_size=grid_size
        )
    else:
        clean_i0 = None
        glass_std = None
        local_noise_std = float("nan")
        bg_od_p95 = None
        bg_grid_norm = None
        bg_grid_counts = None
        glass_grid_counts = None

    return {
        "raw_p99": raw_p99,
        "clean_glass_i0": clean_i0,
        "clean_glass_px": n_glass,
        "clean_glass_fraction": glass_frac,
        "clean_glass_std": glass_std,
        "local_noise_std": local_noise_std,
        "bg_od_p95": bg_od_p95,
        "saturated_fraction": sat255_frac,
        "white_point_rgb": (round(wp[0], 2), round(wp[1], 2), round(wp[2], 2)),
        "histogram": hist,
        "bg_grid_norm": bg_grid_norm,
        "bg_grid_counts": bg_grid_counts,
        "glass_grid_counts": glass_grid_counts,
        "qc_flags": qc_flags,
    }


# --------------------------------------------------------------------------------------
# Two-Pass WSI Calibrator
# --------------------------------------------------------------------------------------
class SlideCalibrator:
    """Estimate WSI-level background (I0) and internal reference cell ("célula média").

    Designed for broad multi-center deployment across locked-exposure WSI scanners and
    variable-exposure microscope cameras, conventional smears and liquid-based preparations,
    with or without spatial calibration (`mpp`).
    """

    def __init__(
        self,
        *,
        i0_mode: str = "auto",
        glass_max_od: float = 0.08,
        glass_max_saturation: float = 0.12,
        glass_max_local_std: float = 4.0,
        glass_quantile: Union[float, str] = 0.80,
        min_glass_px: int = 200,
        min_glass_fraction: float = 0.05,
        ref_glass_fraction: float = 0.10,
        sigma0_glass: float = 2.0,
        specimen_type: Optional[str] = None,
        prior: Optional[LabPrior] = None,
        nuc_area_um2_bounds: Optional[Tuple[float, float]] = (18.0, 68.0),
        min_nuc_solidity: float = 0.92,
        exclude_halo: bool = False,
        halo_thr: float = 0.90,
        mad_z: float = 3.0,
        esacp_min_cells: int = 30,
        min_cells_unshrunk: int = 2,
        allow_superficial_fallback: bool = True,
        n_bootstrap: int = 400,
        random_state: int = 42,
        estimate_flat_field: bool = True,
        flat_field_min_patches: int = 3,
        flat_field_min_coverage: float = 0.25,
        flat_field_min_range: float = 0.015,
        black_level: Optional[float] = None,
        use_normalized_entropy: bool = True,
    ):
        if i0_mode not in ("auto", "slide", "patch"):
            raise ValueError(f"unknown i0_mode {i0_mode!r}; use 'auto', 'slide', or 'patch'")
        self.i0_mode = i0_mode
        self.glass_max_od = float(glass_max_od)
        self.glass_max_saturation = float(glass_max_saturation)
        self.glass_max_local_std = float(glass_max_local_std)
        self.glass_quantile = glass_quantile
        self.min_glass_px = int(min_glass_px)
        self.min_glass_fraction = float(min_glass_fraction)
        self.ref_glass_fraction = float(ref_glass_fraction)
        self.sigma0_glass = float(sigma0_glass)
        self.specimen_type = specimen_type
        self.prior = prior
        self.nuc_area_um2_bounds = tuple(nuc_area_um2_bounds) if nuc_area_um2_bounds is not None else None
        self.min_nuc_solidity = float(min_nuc_solidity)
        self.exclude_halo = bool(exclude_halo)
        self.halo_thr = float(halo_thr)
        self.mad_z = float(mad_z)
        self.esacp_min_cells = int(esacp_min_cells)
        self.min_cells_unshrunk = int(min_cells_unshrunk)
        self.allow_superficial_fallback = bool(allow_superficial_fallback)
        self.n_bootstrap = int(n_bootstrap)
        self.random_state = int(random_state)
        self.estimate_flat_field = bool(estimate_flat_field)
        self.flat_field_min_patches = int(flat_field_min_patches)
        self.flat_field_min_coverage = float(flat_field_min_coverage)
        self.flat_field_min_range = float(flat_field_min_range)
        self.black_level = float(black_level) if black_level is not None else None
        self.use_normalized_entropy = bool(use_normalized_entropy)

    def _config_dict(self) -> Dict[str, Any]:
        return {
            "i0_mode": self.i0_mode,
            "glass_max_od": self.glass_max_od,
            "glass_max_saturation": self.glass_max_saturation,
            "glass_max_local_std": self.glass_max_local_std,
            "glass_quantile": self.glass_quantile,
            "min_glass_px": self.min_glass_px,
            "min_glass_fraction": self.min_glass_fraction,
            "ref_glass_fraction": self.ref_glass_fraction,
            "sigma0_glass": self.sigma0_glass,
            "nuc_area_um2_bounds": list(self.nuc_area_um2_bounds) if self.nuc_area_um2_bounds else None,
            "min_nuc_solidity": self.min_nuc_solidity,
            "exclude_halo": self.exclude_halo,
            "halo_thr": self.halo_thr,
            "mad_z": self.mad_z,
            "esacp_min_cells": self.esacp_min_cells,
            "min_cells_unshrunk": self.min_cells_unshrunk,
            "allow_superficial_fallback": self.allow_superficial_fallback,
            "estimate_flat_field": self.estimate_flat_field,
            "flat_field_min_patches": self.flat_field_min_patches,
            "flat_field_min_coverage": self.flat_field_min_coverage,
            "flat_field_min_range": self.flat_field_min_range,
            "black_level": self.black_level,
            "use_normalized_entropy": self.use_normalized_entropy,
        }

    @staticmethod
    def _cytoplasm_only_mean_intensity(cel: Any) -> float:
        """Mean intensity of non-nuclear cytoplasmic pixels (for Cyto_OD_ref)."""
        if cel.cell_mask is None:
            return float("nan")
        cyto_m = cel.cell_mask.copy()
        for nm in cel.nuc_masks:
            cyto_m &= ~nm
        if not cyto_m.any():
            return float("nan")
        return float(np.clip(cel.intensity[cyto_m].astype(float), 1.0, None).mean())

    def _resolved_black_level(self) -> float:
        if self.black_level is not None:
            return float(self.black_level)
        if self.prior is not None and getattr(self.prior, "black_level", None):
            return float(self.prior.black_level)
        return 0.0

    def summarize_patch(
        self,
        pt: Any,
        patch_id: Optional[str] = None,
        cells_and_orphans: Optional[Tuple[List[Any], Any]] = None,
    ) -> Dict[str, Any]:
        """Extract a compact (~2 KB) sufficient-statistics summary from one `Patch` for Pass 1.

        Allows distributed/streaming WSI pipelines to process tiles in parallel without keeping
        full RGB arrays in memory, then call `fit_summaries(summaries, slide_id=...)`.
        """
        pid = patch_id or Path(pt.image_path).stem or "patch"
        z_off = self._resolved_black_level()
        bg_info = measure_patch_background(
            patch_rgb=pt.patch,
            intensity=pt.intensity,
            polygons=pt.polygons,
            glass_max_od=self.glass_max_od,
            glass_max_saturation=self.glass_max_saturation,
            glass_max_local_std=self.glass_max_local_std,
            glass_quantile=self.glass_quantile,
            black_level=z_off,
        )
        if abs(z_off) > 1e-9:
            inten_net = np.maximum(pt.intensity.astype(np.float32) - z_off, 1.0)
            z_off_applied = z_off if cells_and_orphans is None else 0.0
            cells, orphans = cells_and_orphans if cells_and_orphans is not None else pt.build_cells(intensity=inten_net)
        else:
            z_off_applied = 0.0
            cells, orphans = cells_and_orphans if cells_and_orphans is not None else pt.build_cells()
        n_nuclei = sum(c.num_nucleos() for c in cells) + (
            orphans.num_nucleos() if orphans is not None else 0
        )

        i0_tmp = bg_info["clean_glass_i0"] or bg_info["raw_p99"]
        pw = float(max(getattr(pt, "width", pt.intensity.shape[1]), 1))
        ph = float(max(getattr(pt, "height", pt.intensity.shape[0]), 1))

        inter_cands: List[Dict[str, Any]] = []
        sup_cands: List[Dict[str, Any]] = []
        for c_idx, cel in enumerate(cells, start=1):
            if cel.num_nucleos() != 1 or not cel.is_high_confidence():
                continue
            if cel.flags.get("border"):
                continue
            sn = float(cel.nuc_solidity(0))
            if sn < self.min_nuc_solidity:
                continue
            mat = cel.cell_maturity()
            if mat not in ("intermediaria", "superficial"):
                continue
            an = float(cel.nuc_area(0))
            ac = float(cel.area())
            nc = float(cel.nc_ratio())
            if not (np.isfinite(an) and np.isfinite(ac) and np.isfinite(nc)):
                continue

            nuc_prop = cel.nuc_props[0]
            i_nuc = getattr(nuc_prop, "intensity_mean", None)
            if i_nuc is None:
                i_nuc = nuc_prop.mean_intensity
            i_nuc = float(max(1.0, i_nuc))
            if self.use_normalized_entropy and i0_tmp and i0_tmp > 0:
                ent = float(cel.chromatin_entropy(0, i0=i0_tmp))
            else:
                ent = float(cel.chromatin_entropy(0))
            i_cyto = self._cytoplasm_only_mean_intensity(cel)
            centroid = cel.nuc_polygons[0].mean(axis=0)
            cx_norm = float(np.clip((centroid[0] / max(pw - 1.0, 1.0)) * 2.0 - 1.0, -1.0, 1.0))
            cy_norm = float(np.clip((centroid[1] / max(ph - 1.0, 1.0)) * 2.0 - 1.0, -1.0, 1.0))

            if self.exclude_halo:
                hal = cel.perinuclear_halo(i0_tmp, 0)
                if np.isfinite(hal) and hal < self.halo_thr:
                    continue

            rec = {
                "patch_id": pid,
                "cell_idx": c_idx,
                "maturity": mat,
                "a_nuc": an,
                "a_cel": ac,
                "nc": nc,
                "solidity": sn,
                "i_nuc": i_nuc,
                "i_cyto": i_cyto,
                "z_off_applied": float(z_off_applied),
                "entropy": ent,
                "cx_norm": cx_norm,
                "cy_norm": cy_norm,
            }
            if mat == "intermediaria":
                if pt.mpp and pt.mpp > 0 and self.nuc_area_um2_bounds is not None:
                    lo_a, hi_a = self.nuc_area_um2_bounds
                    if not (lo_a <= an <= hi_a):
                        continue
                inter_cands.append(rec)
            elif mat == "superficial" and self.allow_superficial_fallback:
                if pt.mpp and pt.mpp > 0 and not (12.0 <= an <= 55.0):
                    continue
                sup_cands.append(rec)

        return {
            "patch_id": pid,
            "mpp": float(pt.mpp),
            "intensity_channel": pt.intensity_channel,
            "bg_info": bg_info,
            "n_nuclei": n_nuclei,
            "intermediate_candidates": inter_cands,
            "superficial_candidates": sup_cands,
        }

    def fit(
        self,
        patches: Iterable[Any],
        slide_id: str = "WSI_SLIDE_01",
        mpp: Optional[float] = None,
        intensity_channel: str = "red",
        quality_checks: Any = True,
    ) -> SlideCalibration:
        """Run Pass 1 across all patches of a WSI and return a `SlideCalibration` artifact.

        `patches` may be an iterable of `extract.Patch` instances OR `(image_path, label_path)`
        tuples (streamed one at a time for low memory usage on large WSIs).
        """
        from extract import Patch

        summaries: List[Dict[str, Any]] = []
        seen_pids = set()
        for idx, item in enumerate(patches, start=1):
            if isinstance(item, Patch):
                pt = item
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                img_p, lbl_p = item[0], item[1]
                coords = item[2] if len(item) >= 3 else (0, 0)
                use_mpp = 0.0 if mpp is None else mpp
                pt = Patch(
                    image_path=img_p,
                    label_path=lbl_p,
                    coords=coords,
                    mpp=use_mpp,
                    quality_checks=quality_checks,
                    intensity_channel=intensity_channel,
                    warn_no_mpp=False,
                )
            else:
                raise TypeError("Each item in `patches` must be a Patch or (image_path, label_path) tuple")

            pid = Path(pt.image_path).stem or f"patch_{idx:04d}"
            if pid in seen_pids:
                pid = f"{pid}_{idx:04d}"
            seen_pids.add(pid)
            summaries.append(self.summarize_patch(pt, patch_id=pid))

        return self.fit_summaries(summaries, slide_id=slide_id, mpp=mpp, intensity_channel=intensity_channel)

    def fit_summaries(
        self,
        summaries: Sequence[Dict[str, Any]],
        slide_id: str = "WSI_SLIDE_01",
        mpp: Optional[float] = None,
        intensity_channel: str = "red",
    ) -> SlideCalibration:
        """Fit a `SlideCalibration` from pre-extracted `summarize_patch()` dicts."""
        if not summaries:
            raise ValueError("SlideCalibrator.fit() requires at least 1 patch")

        patch_bg_raw: List[Tuple[str, Dict[str, Any]]] = []
        raw_candidates: List[Dict[str, Any]] = []
        superficial_candidates: List[Dict[str, Any]] = []
        slide_mpp: Optional[float] = mpp
        slide_channel: Optional[str] = None
        n_patches = 0
        n_total_nuclei = 0
        seen_pids = set()

        for idx, s in enumerate(summaries, start=1):
            ch = s["intensity_channel"]
            if slide_channel is None:
                slide_channel = ch
            elif ch != slide_channel:
                raise ValueError(
                    f"All patches in a slide calibration must share the same intensity_channel "
                    f"({slide_channel!r} vs {ch!r})"
                )
            s_mpp = float(s["mpp"])
            if slide_mpp is None:
                slide_mpp = s_mpp
            elif (slide_mpp == 0) != (s_mpp == 0) or (
                slide_mpp > 0 and abs(s_mpp - slide_mpp) / slide_mpp > 0.01
            ):
                raise ValueError(f"Inconsistent mpp across patches in slide ({slide_mpp} vs {s_mpp})")

            pid = str(s["patch_id"])
            if pid in seen_pids:
                pid = f"{pid}_{idx:04d}"
            seen_pids.add(pid)

            patch_bg_raw.append((pid, s["bg_info"]))
            n_patches += 1
            n_total_nuclei += int(s["n_nuclei"])
            for r in s["intermediate_candidates"]:
                rc = dict(r)
                rc["patch_id"] = pid
                raw_candidates.append(rc)
            for r in s["superficial_candidates"]:
                rc = dict(r)
                rc["patch_id"] = pid
                superficial_candidates.append(rc)

        resolved_mpp = float(slide_mpp or 0.0)
        resolved_channel = slide_channel or intensity_channel
        prior = self.prior or LabPrior.bethesda_default(
            specimen_type=self.specimen_type,
            mpp=resolved_mpp,
            intensity_channel=resolved_channel,
        )
        z_off = self._resolved_black_level()
        slide_qc_flags: List[str] = []
        if abs(z_off) > 1e-9:
            slide_qc_flags.append("black_level_applied")
        if resolved_mpp == 0.0:
            slide_qc_flags.append("no_mpp_scale_uncalibrated")

        # ------------------------------------------------------------------
        # Step 0: Fit Slide-Level Spatial Flat-Field Shading Map v(x, y)
        # ------------------------------------------------------------------
        reliable = [
            (pid, info)
            for pid, info in patch_bg_raw
            if info["clean_glass_i0"] is not None
            and info["clean_glass_px"] >= self.min_glass_px
            and info["clean_glass_fraction"] >= self.min_glass_fraction
        ]
        pool_for_slide = reliable if reliable else [
            (pid, info)
            for pid, info in patch_bg_raw
            if info["clean_glass_i0"] is not None and info["clean_glass_px"] >= max(20, self.min_glass_px // 4)
        ]

        flat_field_coefs: Optional[List[float]] = None
        if self.estimate_flat_field and pool_for_slide:
            ff_grids, ff_cnts = [], []
            for _, info in pool_for_slide:
                gv = info.get("bg_grid_norm")
                gc = info.get("bg_grid_counts")
                if gv is not None and gc is not None:
                    ff_grids.append(gv)
                    ff_cnts.append(gc)
            min_cov = self.flat_field_min_coverage if len(ff_grids) >= self.flat_field_min_patches else 0.55
            if ff_grids and (len(ff_grids) >= self.flat_field_min_patches or n_patches == 1):
                flat_field_coefs = _fit_flat_field_surface(
                    ff_grids,
                    ff_cnts,
                    min_coverage=min_cov,
                    min_range=self.flat_field_min_range,
                )
        if flat_field_coefs is not None:
            slide_qc_flags.append("flat_field_applied")

        # ------------------------------------------------------------------
        # Step 1: Solve Slide & Patch Hierarchical Clean-Glass Background I0
        # (expressed in the flat-field & black-level corrected intensity frame)
        # ------------------------------------------------------------------
        def _corr_bg_entry(info: Dict[str, Any]) -> Tuple[Optional[float], np.ndarray]:
            i0_raw = info["clean_glass_i0"]
            hist_raw = info["histogram"]
            if i0_raw is None or flat_field_coefs is None:
                return i0_raw, hist_raw
            v_bar = _weighted_grid_flat_field_mean(
                flat_field_coefs,
                info.get("bg_grid_counts"),
                info.get("glass_grid_counts"),
            )
            if v_bar is None or v_bar <= 0.2:
                return i0_raw, hist_raw
            i0_corr = float(np.clip(i0_raw / v_bar, 1.0, 255.0))
            bins_mapped = np.clip(np.rint(np.arange(256, dtype=float) / v_bar).astype(int), 0, 255)
            hist_corr = np.bincount(bins_mapped, weights=hist_raw.astype(float), minlength=256)
            return i0_corr, hist_corr

        corr_pool_stats = [(pid, info, *_corr_bg_entry(info)) for pid, info in pool_for_slide]

        if corr_pool_stats:
            slide_hist = np.sum([hc for _, _, _, hc in corr_pool_stats], axis=0)
            if self.glass_quantile == "mode":
                i0_slide = _histogram_kde_mode(slide_hist, bandwidth=1.5, min_bin=1, max_bin=254)
            elif self.glass_quantile == "median":
                i0_slide = _histogram_quantile(slide_hist, 0.50, min_bin=1, max_bin=254)
            else:
                i0_slide = _histogram_quantile(slide_hist, float(self.glass_quantile), min_bin=1, max_bin=254)
            patch_i0s = np.array([ic for _, _, ic, _ in corr_pool_stats if ic is not None], dtype=float)
            tau_slide = _robust_mad(patch_i0s) if len(patch_i0s) >= 2 else 0.0
            noise_vals = [info["local_noise_std"] for _, info, _, _ in corr_pool_stats if np.isfinite(info["local_noise_std"])]
            bg_noise_std = float(np.median(noise_vals)) if noise_vals else 0.0
            od95_vals = [info["bg_od_p95"] for _, info, _, _ in corr_pool_stats if info["bg_od_p95"] is not None]
            bg_od_p95 = float(np.median(od95_vals)) if od95_vals else 0.02
        else:
            # Extreme fallback: slide has zero clean glass anywhere
            i0_slide = prior.i0_prior if prior.i0_prior is not None else float(
                np.median([max(info["raw_p99"] - z_off, 1.0) for _, info in patch_bg_raw])
            )
            tau_slide = 0.0
            bg_noise_std = 0.0
            bg_od_p95 = 0.05

        patch_backgrounds: Dict[str, PatchBackgroundStats] = {}
        for pid, info in patch_bg_raw:
            flags = list(info["qc_flags"])
            i0_hat, _ = _corr_bg_entry(info)
            n_px = info["clean_glass_px"]
            frac = info["clean_glass_fraction"]

            if i0_hat is None or n_px < self.min_glass_px:
                flags.append("low_background")
                w_k = 0.0
                i0_cal = float(i0_slide)
            else:
                if frac < self.min_glass_fraction:
                    flags.append("sparse_background")
                if tau_slide > 0.5 and abs(i0_hat - i0_slide) > 3.5 * max(tau_slide, 2.0):
                    flags.append("i0_patch_outlier")

                if self.i0_mode == "slide":
                    w_k = 0.0
                elif self.i0_mode == "patch":
                    w_k = 1.0 if frac >= self.min_glass_fraction else float(frac / max(self.min_glass_fraction, 1e-6))
                else:
                    # Empirical Bayes ("auto")
                    if n_patches == 1:
                        w_k = 1.0 if frac >= self.min_glass_fraction else float(frac / max(self.min_glass_fraction, 1e-6))
                    else:
                        nu2 = (self.sigma0_glass ** 2) / max(frac / max(self.ref_glass_fraction, 1e-6), 1e-6)
                        tau2 = tau_slide ** 2
                        w_k = float(tau2 / (tau2 + nu2)) if (tau2 + nu2) > 0 else 0.0
                i0_cal = float(w_k * i0_hat + (1.0 - w_k) * i0_slide)

            patch_backgrounds[pid] = PatchBackgroundStats(
                patch_id=pid,
                raw_p99=float(info["raw_p99"]),
                clean_glass_i0=float(i0_hat) if i0_hat is not None else None,
                calibrated_i0=i0_cal,
                shrinkage_weight=round(float(w_k), 4),
                clean_glass_fraction=round(float(frac), 4),
                clean_glass_px=int(n_px),
                clean_glass_std=round(float(info["clean_glass_std"]), 3) if info["clean_glass_std"] is not None else None,
                saturated_fraction=round(float(info["saturated_fraction"]), 4),
                bg_od_p95=round(float(info["bg_od_p95"]), 4) if info["bg_od_p95"] is not None else None,
                white_point_rgb=info["white_point_rgb"],
                qc_flags=flags,
            )

        # ------------------------------------------------------------------
        # Step 2: Compute Photometrics on Candidate Reference Cells using I0_k
        # and flat-field / black-level correction at each cell's spatial position
        # ------------------------------------------------------------------
        for pool in (raw_candidates, superficial_candidates):
            for rec in pool:
                i0_k = patch_backgrounds[rec["patch_id"]].calibrated_i0
                if flat_field_coefs is not None and "cx_norm" in rec and "cy_norm" in rec:
                    v_cell = float(_evaluate_flat_field_points(flat_field_coefs, [rec["cx_norm"]], [rec["cy_norm"]])[0])
                else:
                    v_cell = 1.0
                z_rem = z_off - float(rec.get("z_off_applied", z_off))
                i_nuc_corr = max(1.0, (float(rec["i_nuc"]) - z_rem) / max(v_cell, 0.2))
                rec["od_nuc"] = float(max(0.0, -math.log10(min(i_nuc_corr, i0_k) / max(i0_k, 1.0))))
                if np.isfinite(rec["i_cyto"]) and rec["i_cyto"] > 0:
                    i_cyto_corr = max(1.0, (float(rec["i_cyto"]) - z_rem) / max(v_cell, 0.2))
                    rec["od_cyto"] = float(max(0.0, -math.log10(min(i_cyto_corr, i0_k) / max(i0_k, 1.0))))
                else:
                    rec["od_cyto"] = float("nan")

        # Scale-free joint area outlier filter on intermediate candidates
        n_raw_cand = len(raw_candidates)
        if resolved_mpp == 0.0:
            # Hardened mpp == 0 guard: superficial cross-anchor + half-sample mode + asymmetric right cut
            work_cands = list(raw_candidates)
            sup_areas_all = np.sort([r["a_nuc"] for r in superficial_candidates if np.isfinite(r["a_nuc"]) and r["a_nuc"] > 0])
            if len(sup_areas_all) >= 2 and work_cands:
                a_sup_med = float(np.median(sup_areas_all[: max(2, int(math.ceil(0.75 * len(sup_areas_all))))]))
                anchored = [r for r in work_cands if 0.55 * a_sup_med <= r["a_nuc"] <= 2.35 * a_sup_med]
                if len(sup_areas_all) >= 3 and len(anchored) < 2 and len(anchored) < len(work_cands):
                    # Majority of N/C<=0.08 candidates are oversized vs superficial baseline -> reject lesion mix
                    work_cands = anchored
                    slide_qc_flags.append("mpp0_superficial_mismatch_rejected")
                elif len(anchored) >= max(2, len(work_cands) // 4):
                    work_cands = anchored

            if len(work_cands) >= 3:
                logs_w = np.log(np.maximum([r["a_nuc"] for r in work_cands], 1e-9))
                mode_l = _half_sample_mode(logs_w)
                core = logs_w[np.abs(logs_w - mode_l) <= 0.40]
                mad_core = _robust_mad(core) if len(core) >= 3 else 0.18
                sigma_core = float(np.clip(mad_core, 0.14, 0.28))
                lo_l = mode_l - 2.2 * sigma_core
                hi_l = mode_l + min(0.50, 1.8 * sigma_core)
                inlier_candidates = [
                    r for r, lg in zip(work_cands, logs_w) if lo_l <= lg <= hi_l
                ]
                if len(inlier_candidates) < max(2, len(work_cands) // 4):
                    inlier_candidates = list(work_cands)
                elif len(inlier_candidates) < len(raw_candidates) * 0.65:
                    slide_qc_flags.append("mpp0_heavy_right_tail_trimmed")
            else:
                inlier_candidates = list(work_cands)
        elif n_raw_cand >= 4:
            areas = np.array([r["a_nuc"] for r in raw_candidates], dtype=float)
            logs = np.log(np.maximum(areas, 1e-9))
            # Anchor on lower-75% when n >= 6 to prevent a large fraction of giant-cytoplasm LSIL from pulling median
            anchor_sub = np.sort(logs)[: max(4, int(math.ceil(0.75 * len(logs))))] if len(logs) >= 6 else logs
            med_l = float(np.median(anchor_sub))
            mad_l = max(_robust_mad(anchor_sub), 0.10)
            inlier_candidates = [
                r for r, lg in zip(raw_candidates, logs) if abs(lg - med_l) <= self.mad_z * mad_l
            ]
            if len(inlier_candidates) < max(2, n_raw_cand // 3):
                inlier_candidates = list(raw_candidates)
        else:
            inlier_candidates = list(raw_candidates)

        reference_keys = [f"{r['patch_id']}:C{r['cell_idx']}" for r in inlier_candidates]

        # ------------------------------------------------------------------
        # Step 3: Estimate Each Attribute of the Reference Cell with EB Shrinkage
        # ------------------------------------------------------------------
        rng = np.random.default_rng(self.random_state)
        metric_specs = (
            ("a_ref", "a_nuc", prior.a_ref, False),
            ("od_ref", "od_nuc", prior.od_ref, True),
            ("e_ref", "entropy", prior.e_ref, True),
            ("ac_ref", "a_cel", prior.ac_ref, False),
            ("nc_ref", "nc", prior.nc_ref, False),
            ("cyto_od_ref", "od_cyto", prior.cyto_od_ref, True),
        )

        ref_estimates: Dict[str, ReferenceMetricEstimate] = {}
        for metric_name, field_key, prior_val, can_use_sup in metric_specs:
            vals = np.array(
                [r[field_key] for r in inlier_candidates if np.isfinite(r[field_key]) and r[field_key] > 0],
                dtype=float,
            )
            used_superficial = False
            if len(vals) < self.min_cells_unshrunk and can_use_sup and len(superficial_candidates) >= self.min_cells_unshrunk:
                sup_vals = np.array(
                    [r[field_key] for r in superficial_candidates if np.isfinite(r[field_key]) and r[field_key] > 0],
                    dtype=float,
                )
                if len(sup_vals) >= self.min_cells_unshrunk:
                    vals = sup_vals
                    used_superficial = True

            inliers, n_out = _log_mad_inliers(vals, mad_z=self.mad_z)
            # Combine area filter outliers count for a_ref transparency
            if metric_name == "a_ref" and not used_superficial:
                n_out += max(0, n_raw_cand - len(inlier_candidates))

            n_in = len(inliers)
            if n_in > 0:
                raw_med = float(np.median(inliers))
                pop_mean = float(np.mean(inliers))
                pop_cv = float(np.std(inliers, ddof=1) / pop_mean) if n_in >= 2 and pop_mean > 0 else None
                rob_cv = float(_robust_mad(inliers) / raw_med) if n_in >= 2 and raw_med > 0 else None
                ci_lo, ci_hi, est_cv = _bootstrap_median_ci(inliers, n_bootstrap=self.n_bootstrap, rng=rng)
            else:
                raw_med = None
                pop_cv, rob_cv, est_cv = None, None, None
                ci_lo, ci_hi = None, None

            # Empirical Bayes log-space shrinkage
            tau_p = float(prior.tau_log.get(metric_name, 0.25))
            if n_in >= self.esacp_min_cells and raw_med is not None and not used_superficial:
                final_val = raw_med
                w_ref = 1.0
                source = "slide"
            elif n_in > 0 and raw_med is not None:
                if prior_val is not None and prior_val > 0:
                    sigma_log = max(_robust_mad(np.log(inliers)) if n_in >= 3 else 0.25, 0.08)
                    se_log2 = (1.5708 * (sigma_log ** 2)) / max(n_in, 1)
                    if used_superficial:
                        # Extra bias uncertainty when borrowing superficial cells for OD/entropy
                        se_log2 += 0.12 ** 2
                    w_ref = float((tau_p ** 2) / (tau_p ** 2 + se_log2))
                    final_val = float(math.exp(w_ref * math.log(raw_med) + (1.0 - w_ref) * math.log(prior_val)))
                    source = "superficial_shrunk" if used_superficial else "slide_shrunk"
                elif n_in >= self.min_cells_unshrunk:
                    final_val = raw_med
                    w_ref = 1.0
                    source = "superficial_fallback" if used_superficial else "slide_unshrunk"
                else:
                    final_val = None
                    w_ref = 0.0
                    source = "none"
            else:
                if prior_val is not None and prior_val > 0:
                    final_val = float(prior_val)
                    w_ref = 0.0
                    source = "prior"
                else:
                    final_val = None
                    w_ref = 0.0
                    source = "none"

            ref_estimates[metric_name] = ReferenceMetricEstimate(
                value=round(final_val, 6) if final_val is not None else None,
                raw_median=round(raw_med, 6) if raw_med is not None else None,
                prior_value=round(float(prior_val), 6) if prior_val is not None else None,
                shrinkage_weight=round(float(w_ref), 4),
                n=int(n_in),
                n_outliers_removed=int(n_out),
                population_cv=round(pop_cv, 4) if pop_cv is not None else None,
                robust_cv=round(rob_cv, 4) if rob_cv is not None else None,
                estimator_cv=round(est_cv, 4) if est_cv is not None else None,
                ci95=(round(ci_lo, 6) if ci_lo is not None else None, round(ci_hi, 6) if ci_hi is not None else None),
                source=source,
            )

        # ESACP Consensus Quality Control summary
        a_est = ref_estimates["a_ref"]
        od_est = ref_estimates["od_ref"]
        n_ref_final = int(len(inlier_candidates))
        n30_ok = bool(n_ref_final >= self.esacp_min_cells)
        prec_cvs = [e.estimator_cv for e in (a_est, od_est) if e.estimator_cv is not None]
        cv5_ok = bool(prec_cvs and all(cv <= 0.06 for cv in prec_cvs))
        if n30_ok and cv5_ok:
            qc_status = "PASS"
        elif n_ref_final >= self.min_cells_unshrunk:
            qc_status = "WARN_LOW_N"
        else:
            qc_status = "FALLBACK"

        esacp_qc = {
            "n_reference_cells": n_ref_final,
            "esacp_target_n": self.esacp_min_cells,
            "n_min_30_met": n30_ok,
            "precision_cv_le_6pct_met": cv5_ok,
            "a_ref_estimator_cv": a_est.estimator_cv,
            "od_ref_estimator_cv": od_est.estimator_cv,
            "status": qc_status,
            "qc_flags": list(slide_qc_flags),
        }

        return SlideCalibration(
            slide_id=str(slide_id),
            mpp=resolved_mpp,
            intensity_channel=resolved_channel,
            specimen_type=self.specimen_type,
            i0_mode=self.i0_mode,
            i0_slide=round(float(i0_slide), 4),
            i0_between_patch_std=round(float(tau_slide), 4),
            bg_od_p95=round(float(bg_od_p95), 4),
            bg_noise_std=round(float(bg_noise_std), 4),
            n_patches=n_patches,
            n_total_nuclei=n_total_nuclei,
            n_ref_candidates_raw=n_raw_cand,
            n_ref_inliers=n_ref_final,
            esacp_qc=esacp_qc,
            reference_cell=ref_estimates,
            patch_backgrounds=patch_backgrounds,
            reference_keys=reference_keys,
            calibrator_config=self._config_dict(),
            black_level=round(float(z_off), 4),
            flat_field_coefs=flat_field_coefs,
            qc_flags=slide_qc_flags,
        )
