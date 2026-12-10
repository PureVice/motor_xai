import json
import math
import os
import sys
import warnings
import numpy as np
from scipy import ndimage as ndi
from sklearn.cluster import DBSCAN
from skimage.draw import polygon2mask
from skimage.measure import regionprops
from skimage.feature import graycomatrix
from skimage.morphology import disk, dilation
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
from PIL import Image

class Patch:
    """
    Class to represent a patch, with all the features that need to be extracted for each cell
    """
    # default thresholds of the optional per-cell quality checks (see build_cells / quality_checks):
    #   border:     margin in pixels; a cytoplasm closer than this to the patch edge is flagged
    #   overlap:    fraction of the cytoplasm area shared with another cytoplasm; flagged if >= value
    #   assignment: minimum fraction of a nucleus' vertices inside its cytoplasm; flagged if < value
    QUALITY_DEFAULTS = {"border": 5, "overlap": 0.2, "assignment": 0.7}

    # channels accepted by `intensity_channel` ("gray" = ITU-R BT.601 luminance)
    INTENSITY_CHANNELS = {"red": 0, "green": 1, "blue": 2, "gray": None}

    def __init__(self, image_path, label_path, coords, mpp=0, confidence=1, quality_checks=None,
                 intensity_channel="red", warn_no_mpp=True):
        """
        Args:
            image_path: path to the image of the patch (loaded as an RGB numpy array in self.patch)
            label_path: path to the label file
            coords: The coordinates of the patch (x, y)
            mpp: micrometers per pixel
            confidence: confidence of the segmentation of the WHOLE patch (a single value shared
                by all its cells, not per instance). Either a number in [0, 1] or a callable
                `f(patch) -> float`, evaluated once after the image is loaded, so the source
                (a file, the segmenter output, an image metric, ...) can be plugged in without
                changing this class. Default 1 (= no information, nothing is penalized).
            quality_checks: optional per-cell quality flags computed from the masks (see
                build_cells). None/False = disabled (default, the code works without them);
                True = all checks with QUALITY_DEFAULTS; a list/set of names = those checks
                with the default thresholds; a dict {name: threshold} = those checks with
                custom thresholds (threshold None = default). Names: 'border', 'overlap',
                'assignment'.
            intensity_channel: image channel used as "intensity" for the optical density, the
                chromatin entropy, the perinuclear halo and I0: "red" (default, channel 0),
                "green", "blue" or "gray" (BT.601 luminance). Changing it changes OD-based
                values, so I0 must be estimated with the same channel (estimate_i0 does).
            warn_no_mpp: emit a UserWarning when mpp == 0 (areas/perimeters stay in pixels and
                the absolute µm thresholds of the rule engine cannot be applied). Set False
                when working in pixels on purpose.
        """
        self.coords = coords
        self.label_path = label_path
        self.image_path = image_path
        # loads the image and gets its width and height
        self.patch = np.array(Image.open(image_path).convert("RGB"))
        self.height, self.width = self.patch.shape[:2]
        if not mpp and warn_no_mpp:
            warnings.warn("mpp not provided (mpp=0): measurements are in pixels and µm-based "
                          "thresholds (e.g. the 35 µm² A_ref fallback) cannot be applied; D1 "
                          "returns nan unless a_ref is given.", UserWarning, stacklevel=2)
        if intensity_channel not in self.INTENSITY_CHANNELS:
            raise ValueError(f"unknown intensity_channel {intensity_channel!r}; "
                             f"use one of {list(self.INTENSITY_CHANNELS)}")
        self.intensity_channel = intensity_channel
        ch = self.INTENSITY_CHANNELS[intensity_channel]
        if ch is not None:
            self.intensity = self.patch[:, :, ch]
        else:
            rgb = self.patch.astype(float)
            self.intensity = np.rint(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1]
                                     + 0.114 * rgb[..., 2]).astype(np.uint8)
        self.mpp = mpp
        self.polygons = self.load_polygons(label_path, self.width, self.height)
        self.quality_checks = self._resolve_checks(quality_checks)
        self.confidence = float(confidence(self) if callable(confidence) else confidence)

    @classmethod
    def _resolve_checks(cls, quality_checks):
        """Normalize the quality_checks argument into a {name: threshold} dict."""
        if not quality_checks:
            return {}
        if quality_checks is True:
            return dict(cls.QUALITY_DEFAULTS)
        if not isinstance(quality_checks, dict):
            quality_checks = {name: None for name in quality_checks}
        unknown = set(quality_checks) - set(cls.QUALITY_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown quality checks {sorted(unknown)}; "
                             f"use {sorted(cls.QUALITY_DEFAULTS)}")
        return {name: cls.QUALITY_DEFAULTS[name] if thr is None else thr
                for name, thr in quality_checks.items()}

    def is_high_confidence(self, threshold=None):
        """True if the patch-level segmentation confidence reaches the threshold
        (None uses Cel.CONFIDENCE_THRESHOLD). Use it to discard a whole patch (P10 / R7)."""
        if threshold is None:
            threshold = Cel.CONFIDENCE_THRESHOLD
        return bool(self.confidence >= threshold)

    def load_polygons(self, label_path, width, height):
        """Read polygons from a text file and return a list of (class, polygon) tuples.

        Args:
            label_path: path to the label file
            width: width of the image
            height: height of the image 
        
        Returns:
            polygons: list of (class, polygon) tuples
            It includes polygons from all cells in the patch
        """
        polygons = []
        for line in Path(label_path).read_text().splitlines():
            values = line.split()
            if len(values) < 7:  # class + at least 3 points
                continue
            cls = int(values[0])
            pts = np.array(values[1:], dtype=float).reshape(-1, 2) # array of shape (n_points, 2)
            # rescale coords to image size
            pts[:, 0] *= width # x coordinates
            pts[:, 1] *= height # y coordinates
            polygons.append((cls, pts))

        return polygons

    @staticmethod
    def _poly_area(pts):
        """Polygon area (shoelace formula)."""
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

    @staticmethod
    def _local_mask(poly):
        """Rasterize a polygon only inside its own bounding box.

        Returns (mask, x0, y0), where (x0, y0) is the pixel of the mask's top-left corner.
        """
        x0, y0 = int(np.floor(poly[:, 0].min())), int(np.floor(poly[:, 1].min()))
        x1, y1 = int(np.ceil(poly[:, 0].max())) + 1, int(np.ceil(poly[:, 1].max())) + 1
        local = (poly - [x0, y0])[:, ::-1]  # polygon2mask expects (row, col)
        return polygon2mask((y1 - y0, x1 - x0), local), x0, y0

    def _overlap_fractions(self, cytos):
        """For each cytoplasm, the largest fraction of its area shared with another one."""
        masks = [self._local_mask(c) for c in cytos]
        result = [0.0] * len(cytos)
        for i, (mi, xi, yi) in enumerate(masks):
            area_i = mi.sum()
            if area_i == 0:
                continue
            for j, (mj, xj, yj) in enumerate(masks):
                if i == j:
                    continue
                # intersection of the two bounding boxes (in patch pixel coordinates)
                x_lo, x_hi = max(xi, xj), min(xi + mi.shape[1], xj + mj.shape[1])
                y_lo, y_hi = max(yi, yj), min(yi + mi.shape[0], yj + mj.shape[0])
                if x_lo >= x_hi or y_lo >= y_hi:
                    continue
                inter = (mi[y_lo - yi:y_hi - yi, x_lo - xi:x_hi - xi] &
                         mj[y_lo - yj:y_hi - yj, x_lo - xj:x_hi - xj]).sum()
                result[i] = max(result[i], inter / area_i)
        return result

    def _quality_flags(self, j, cytos, owned_fracs, overlaps):
        """Compute the enabled quality checks of cytoplasm j.

        Returns (flags, values): flags[name] is True when the check is triggered (suspicious
        cell), values[name] is the measured quantity behind it.
        """
        flags, values = {}, {}
        for name, thr in self.quality_checks.items():
            if name == "border":
                x, y = cytos[j][:, 0], cytos[j][:, 1]
                values[name] = float(min(x.min(), y.min(), self.width - x.max(), self.height - y.max()))
                flags[name] = values[name] <= thr
            elif name == "overlap":
                values[name] = float(overlaps[j])
                flags[name] = values[name] >= thr
            elif name == "assignment":
                # worst-assigned nucleus; a cytoplasm without nuclei has nothing to check
                values[name] = float(min(owned_fracs[j])) if owned_fracs[j] else 1.0
                flags[name] = values[name] < thr
        return flags, values

    def build_cells(self, intensity=None):
        """Assign every nucleus (class 1) to the cytoplasm (class 0) that contains it.

        A nucleus belongs to a cytoplasm when at least half of its vertices lie inside
        that cytoplasm polygon. A cytoplasm can hold any number of nuclei. If the
        cytoplasms overlap and several contain the nucleus, a one-to-one pass runs first (each cytoplasm gets at most one nucleus; best pairs first:
        largest fraction inside, then the cytoplasm whose centroid is closest to the nucleus,
        relative to its size, then the smallest cytoplasm), so a cell does not steal its
        neighbour's nucleus; leftover nuclei then go to their best candidate (multinucleation).

        Every Cel inherits the patch-level confidence (self.confidence). If the patch was
        created with quality_checks, each cytoplasm Cel also gets the per-cell flags
        (Cel.flags / Cel.flag_values); without them both are empty.

        Returns:
            cells: list of Cel, one per cytoplasm (with zero or more nuclei)
            orphans: Cel with cell_polygon=None holding the nuclei that are not inside
                any cytoplasm, or None if there are none
        """
        cytos = [p for c, p in self.polygons if c == 0]
        nucs = [p for c, p in self.polygons if c == 1]
        paths = [MplPath(c) for c in cytos]
        areas = [self._poly_area(c) for c in cytos]
        centers = [c.mean(axis=0) for c in cytos]

        # candidate (nucleus, cytoplasm) pairs: the cytoplasm must hold >= half of the nucleus
        # vertices. dist = distance nucleus -> cytoplasm centroid normalized by the cytoplasm size
        cand = [[] for _ in nucs]
        for i, nuc in enumerate(nucs):
            for j, path in enumerate(paths):
                frac = path.contains_points(nuc).mean()
                if frac >= 0.5:
                    dist = np.hypot(*(nuc.mean(axis=0) - centers[j])) / np.sqrt(max(areas[j], 1e-9))
                    cand[i].append((frac, -dist, -areas[j], j))

        # pass 1 (one-to-one): with overlapping cells a nucleus is often fully inside the neighbour
        # cytoplasm too; giving each cytoplasm at most one nucleus first (best pairs first: larger
        # fraction, then closer to the centroid) prevents a cell from "stealing" its neighbour nucleus
        assign = [None] * len(nucs)
        taken = set()
        pairs = sorted(((key, i) for i, keys in enumerate(cand) for key in keys), reverse=True)
        for key, i in pairs:
            j = key[3]
            if assign[i] is None and j not in taken:
                assign[i] = key
                taken.add(j)
        # pass 2: leftover nuclei go to their best candidate (multinucleated cells stay possible)
        for i, keys in enumerate(cand):
            if assign[i] is None and keys:
                assign[i] = max(keys)

        owned = [[] for _ in cytos]
        owned_fracs = [[] for _ in cytos]  # fraction of each owned nucleus inside its cytoplasm
        orphan_nucs = []
        for nuc, key in zip(nucs, assign):
            if key is None:
                orphan_nucs.append(nuc)
            else:
                owned[key[3]].append(nuc)
                owned_fracs[key[3]].append(key[0])

        overlaps = self._overlap_fractions(cytos) if "overlap" in self.quality_checks else None

        eff_intensity = self.intensity if intensity is None else intensity
        cells = []
        for j, (cyto, own) in enumerate(zip(cytos, owned)):
            flags, values = self._quality_flags(j, cytos, owned_fracs, overlaps)
            cel = Cel(self.patch, self.coords, cyto, own, confidence=self.confidence, mpp=self.mpp,
                      flags=flags, flag_values=values, intensity=eff_intensity)
            if cel.cell_props:
                cells.append(cel)
        orphans = (Cel(self.patch, self.coords, None, orphan_nucs, confidence=self.confidence, mpp=self.mpp,
                       intensity=eff_intensity)
                   if orphan_nucs else None)
        return cells, orphans

    def collect(self, i0=None, a_ref=None, od_ref=None, e_ref=None, calibration=None):
        """Run the whole analysis of the patch and return the records used by the plots.

        This is the main entry point to get the morphometric parameters of every
        cytoplasm and nucleus in the patch. It calls build_cells() (which assigns
        each nucleus to the cytoplasm that contains it), numbers the structures and
        computes the parameters of each one through the Cel methods. Plain dicts are
        returned so they can be fed straight to a table, a DataFrame or a plot, e.g.
        pandas.DataFrame(nuc_rows).

        Numbering follows the order of the labels file: cytoplasms are C1..Cn and
        nuclei are N1..Nk, numbered cytoplasm by cytoplasm (all nuclei of C1, then of
        C2, ...) and, at the end, the nuclei that are not inside any cytoplasm.
        Cytoplasms with an empty mask are skipped (and so are not numbered).

        Args:
            i0: background intensity (clean slide), used to compute optical density.
                If None and `calibration` is provided, resolved via `calibration.get_i0(self)`.
                If still None, 'od', 'cv_od', 'iod', and 'h_rel' keys are not created.
            a_ref: reference nuclear area in µm² (or px² if mpp == 0). If None, uses
                `calibration.a_ref` when provided, else Bethesda fallback 35 µm² when mpp != 0.
            od_ref: reference optical density for D3 (H_rel).
            e_ref: reference chromatin entropy for D5 (E_rel).
            calibration: optional `calibration.SlideCalibration` instance providing WSI-level
                background intensity I0 and reference cell parameters (a_ref, od_ref, e_ref).

        Returns:
            cells: list of Cel, one per cytoplasm, in the same order as cyto_rows
            orphans: Cel with cell_polygon=None holding the nuclei outside any
                cytoplasm, or None if there are none
            cyto_rows: list of dicts, one per cytoplasm
            nuc_rows: list of dicts, one per nucleus
        """
        entropy_i0 = None
        if calibration is not None:
            if i0 is None:
                i0 = calibration.get_i0(self)
            if a_ref is None:
                a_ref = calibration.a_ref
            if od_ref is None:
                od_ref = calibration.od_ref
            if e_ref is None:
                e_ref = calibration.e_ref
            eff_intensity = calibration.correct_intensity(self.intensity)
            cells, orphans = self.build_cells(intensity=eff_intensity)
            if i0 is not None and i0 > 0:
                entropy_i0 = float(i0)
        else:
            cells, orphans = self.build_cells()
        cyto_rows, nuc_rows = [], []

        # creating rows (dictionaries) for each nucleus with their features
        def nuc_row(cel, i, cell_id):
            row = dict(id=f"N{len(nuc_rows) + 1}", cell=cell_id, poly=cel.nuc_polygons[i],
                       area=cel.nuc_area(i), perim=cel.nuc_perimeter(i),
                       solidity=cel.nuc_solidity(i), ratio=cel.major_minor_axis_ratio(i),
                       circularity=cel.nuc_circularity(i), irregularity=cel.nuc_irregularity(i),
                       a_rel=cel.nuc_relative_size(a_ref=a_ref, idx=i))
            row["confidence"] = cel.confidence
            row["flags"] = cel.triggered_flags()
            row["high_conf"] = cel.is_high_confidence()
            row["entropy"] = cel.chromatin_entropy(idx=i, i0=entropy_i0)  # M4 (nan below min area)
            row["maturity"] = cel.cell_maturity()
            row["centroid"] = cel.nuc_polygons[i].mean(axis=0)  # (x, y) in pixels
            # optical density and derived photometrics only if i0 is not None
            if i0 is not None:
                row["od"] = cel.optical_density(i0, i)
                row["cv_od"] = cel.cv_od(i0, i)
                row["iod"] = cel.optical_mass_proxy(i0, i)
                row["halo"] = cel.perinuclear_halo(i0, i)
                if od_ref is not None:
                    row["h_rel"] = cel.nuc_relative_hyperchromasia(od_ref, i0, i)
            if e_ref is not None:
                row["e_rel"] = cel.chromatin_relative_heterogeneity(e_ref, idx=i, i0=entropy_i0)
            return row

        # creating rows (dictionaries) for each cytoplasm with their features
        for n, cel in enumerate(cells, start=1):
            # this will be used to create a table with the features of each cytoplasm
            # including its area, solidity, and number of nuclei
            cid = f"C{n}"
            cyto_rows.append(dict(id=cid, poly=cel.cell_polygon, area=cel.area(),
                                  solidity=cel.cell_solidity(), n_nuc=cel.num_nucleos(),
                                  n_nuc_w=cel.num_nucleos_weighted(),
                                  confidence=cel.confidence, flags=cel.triggered_flags(),
                                  high_conf=cel.is_high_confidence(),
                                  ecc=cel.cell_eccentricity(), nc=cel.nc_ratio(),
                                  irregularity=cel.cell_irregularity(),
                                  maturity=cel.cell_maturity()))
            for i in range(cel.num_nucleos()):
                nuc_rows.append(nuc_row(cel, i, cid))
        if orphans is not None:
            for i in range(orphans.num_nucleos()):
                nuc_rows.append(nuc_row(orphans, i, "-"))
        return cells, orphans, cyto_rows, nuc_rows

    # cell types used as the internal "ruler" (Bethesda): normal intermediate/superficial squamous
    REFERENCE_MATURITY = ("intermediaria", "superficial")
    FALLBACK_A_REF_UM2 = 35.0

    def estimate_reference(self, i0=None, nuc_rows=None, min_cells=3, maturity=None, calibration=None):
        """Estimate the intra-patch reference (P2): medians of A_ref, OD_ref and E_ref.

        Uses only nuclei that are inside a cytoplasm, whose cell is high confidence and
        mature (intermediate/superficial, i.e. the normal "ruler" of Bethesda), and that
        are mononucleated. Each median is computed over the nuclei that have a valid value.
        When an optional WSI-level `calibration` (`SlideCalibration`) is passed, returns
        its slide-calibrated reference dictionary directly.

        Args:
            i0: background intensity; without it OD_ref is None.
            nuc_rows: rows from collect(); computed if None.
            min_cells: minimum number of reference nuclei for a median to be trusted.
            maturity: cell types accepted as reference (default REFERENCE_MATURITY).
            calibration: optional `SlideCalibration` providing WSI-level reference values.

        Returns:
            dict with a_ref, od_ref, e_ref (None when unavailable), n_ref (nuclei used) and
            source per value ('patch' or 'fallback'/'none', or slide source when calibrated).
            a_ref falls back to 35 µm² if mpp != 0; od_ref and e_ref have no safe constant,
            so they stay None (D3/D5 become nan and the dependent rules are not fired).
        """
        if calibration is not None:
            return calibration.to_ref_dict()
        if nuc_rows is None:
            _, _, _, nuc_rows = self.collect(i0)
        maturity = self.REFERENCE_MATURITY if maturity is None else maturity
        n_nuc = {}
        for r in nuc_rows:
            n_nuc[r["cell"]] = n_nuc.get(r["cell"], 0) + 1
        pool = [r for r in nuc_rows
                if r["cell"] != "-" and r["high_conf"] and r["maturity"] in maturity
                and n_nuc[r["cell"]] == 1]

        def median(key):
            vals = np.array([r[key] for r in pool if key in r and np.isfinite(r[key])], dtype=float)
            return (float(np.median(vals)), len(vals)) if len(vals) >= min_cells else (None, len(vals))

        ref = {"n_ref": len(pool), "source": {}}
        for name, key in (("a_ref", "area"), ("od_ref", "od"), ("e_ref", "entropy")):
            val, n = median(key)
            ref[name] = val
            ref["source"][name] = "patch" if val is not None else "none"
            ref[f"n_{name}"] = n
        if ref["a_ref"] is None and self.mpp != 0:
            ref["a_ref"] = self.FALLBACK_A_REF_UM2
            ref["source"]["a_ref"] = "fallback"
        return ref

    # default parameters for patch-level aggregation (P1..P10) and motor_xai export
    PATCH_DEFAULTS = {
        "eps_um": 30.0,             # P5: DBSCAN radius between nuclear centroids (µm)
        "eps_px_fallback": 60.0,    # P5: fallback radius in pixels when mpp == 0
        "min_samples": 2,           # P5: minimum nuclei per cluster
        "hcg_n_min": 3,             # P7: minimum nuclei for a hyperchromatic crowded group (HCG)
        "hcg_h_rel": 1.30,          # P7: median H_rel threshold for HCG
        "dirty_od": 0.12,           # P9: minimum OD of dirty background pixels
        "dirty_texture": 6.0,       # P9: minimum local std of dirty background pixels
        "dirty_window": 7,          # P9: window size (px) for local std
        "dirty_fraction_thr": 0.15, # P9: dirty fraction threshold to flag tumor diathesis
        "low_solidity": 0.85,       # P10: cell solidity below which a cytoplasm is counted as low-solidity
        "sharpness_ref": 50.0,      # P10: Laplacian variance mapped to sharpness 1.0
        "min_quality": 0.5,         # P10: quality score below which the patch is flagged inconclusive
        "overlap_3d_thr": 0.30,     # P6: nuclear overlap ratio threshold for 3D overlapping cluster
        "halo_thr": 0.90,           # D7: Hal = OD_ring / OD_perif below which perinuclear halo is True
    }

    def estimate_i0(self, percentile=99, calibration=None):
        """Estimate background intensity I0 from the given percentile of self.intensity,
        or resolve the calibrated WSI/patch clean-glass I0 if `calibration` is provided."""
        if calibration is not None:
            return float(calibration.get_i0(self))
        return float(np.percentile(self.intensity, percentile))

    def _clusters(self, centroids, cfg=None):
        """P5: DBSCAN over nuclear centroids. Returns cluster labels (-1 = isolated)."""
        cfg = self.PATCH_DEFAULTS if cfg is None else {**self.PATCH_DEFAULTS, **cfg}
        if len(centroids) == 0:
            return np.array([], dtype=int)
        eps_px = cfg["eps_um"] / self.mpp if self.mpp else cfg["eps_px_fallback"]
        return DBSCAN(eps=eps_px, min_samples=cfg["min_samples"]).fit_predict(np.asarray(centroids, dtype=float))

    @staticmethod
    def _nuclear_overlap(masks):
        """P6: sum of pairwise nuclear intersections / sum of nuclear areas."""
        if not masks:
            return 0.0
        count = np.zeros(masks[0].shape, dtype=np.int32)
        for m in masks:
            count += m
        total = float(sum(m.sum() for m in masks))
        inter = float((count * (count - 1) // 2).sum())
        return inter / total if total else 0.0

    def _dirty_background(self, cells, orphans, i0, cfg=None, calibration=None):
        """P9: fraction of non-cellular pixels with high OD and granular texture."""
        if i0 is None:
            return float("nan")
        cfg = self.PATCH_DEFAULTS if cfg is None else {**self.PATCH_DEFAULTS, **cfg}
        occupied = np.zeros((self.height, self.width), dtype=bool)
        for cel in list(cells) + ([orphans] if orphans is not None else []):
            if cel.cell_mask is not None:
                occupied |= cel.cell_mask
            for m in cel.nuc_masks:
                occupied |= m
        bg = ~occupied
        if not bg.any():
            return float("nan")
        i0_eff = max(float(i0), 1.0)
        if calibration is not None:
            gray = np.asarray(calibration.correct_intensity(self.intensity), dtype=float)
            gray_tex = gray * (255.0 / i0_eff)
            bg_od_p95 = float(getattr(calibration, "bg_od_p95", 0.0) or 0.0)
            bg_noise_std = float(getattr(calibration, "bg_noise_std", 0.0) or 0.0)
            noise_scaled = bg_noise_std * (255.0 / max(float(getattr(calibration, "i0_slide", i0_eff)), 1.0))
            thr_od = max(float(cfg["dirty_od"]), 2.5 * bg_od_p95)
            thr_tex = max(float(cfg["dirty_texture"]), 2.5 * noise_scaled)
        else:
            gray = self.intensity.astype(float)
            gray_tex = gray
            thr_od = float(cfg["dirty_od"])
            thr_tex = float(cfg["dirty_texture"])
        od = np.maximum(0.0, -np.log10(np.clip(gray, 1.0, i0_eff) / i0_eff))
        w = cfg["dirty_window"]
        local_std = np.sqrt(np.clip(ndi.uniform_filter(gray_tex ** 2, w) - ndi.uniform_filter(gray_tex, w) ** 2, 0, None))
        dirty = (od >= thr_od) & (local_std >= thr_tex) & bg
        return float(dirty.sum() / bg.sum())

    def _quality(self, cyto_rows, cfg=None, i0=None, calibration=None):
        """P10: composite quality in [0, 1] from clumps, low cell solidity, confidence, sharpness."""
        cfg = self.PATCH_DEFAULTS if cfg is None else {**self.PATCH_DEFAULTS, **cfg}
        n = len(cyto_rows)
        overlaps = self._overlap_fractions([r["poly"] for r in cyto_rows]) if n else []
        clump = float(np.mean([o >= self.QUALITY_DEFAULTS["overlap"] for o in overlaps])) if n else 1.0
        low_sol = float(np.mean([r["solidity"] < cfg["low_solidity"] for r in cyto_rows])) if n else 1.0
        if calibration is not None:
            eff = np.asarray(calibration.correct_intensity(self.intensity), dtype=float)
            i0_eff = max(float(i0 if i0 is not None else calibration.get_i0(self)), 1.0)
            gray = eff * (255.0 / i0_eff)
            sharp_var = float(ndi.laplace(gray).var())
            mpp_scale = min(2.0, max(0.25, (float(self.mpp) / 0.25) ** 2)) if (self.mpp and self.mpp > 0) else 1.0
            sharp_ref = float(cfg["sharpness_ref"]) * mpp_scale
        else:
            gray = self.patch.astype(float).mean(axis=2)
            sharp_var = float(ndi.laplace(gray).var())
            sharp_ref = float(cfg["sharpness_ref"])
        sharp = min(1.0, sharp_var / max(sharp_ref, 1e-6))
        score = float(np.mean([1 - clump, 1 - low_sol, self.confidence, sharp])) if n else 0.0
        return {
            "score": score,
            "clump_fraction": clump,
            "low_solidity_fraction": low_sol,
            "mean_confidence": float(self.confidence),
            "sharpness_var": sharp_var,
            "sharpness": sharp,
        }

    def patch_metrics(self, i0=None, cells=None, orphans=None, cyto_rows=None, nuc_rows=None, ref=None, config=None, calibration=None):
        """Compute patch-level parameters P1..P10 directly from the patch.

        Args:
            i0: background intensity (estimated with estimate_i0() or `calibration` if None)
            cells, orphans, cyto_rows, nuc_rows, ref: pre-computed outputs of collect() and
                estimate_reference() (computed automatically if None)
            config: optional dict overriding PATCH_DEFAULTS
            calibration: optional `SlideCalibration` providing WSI-level I0 and P2 reference

        Returns:
            dict with keys P1..P10 and 'cluster_labels' (DBSCAN label per nucleus in nuc_rows).
        """
        cfg = self.PATCH_DEFAULTS if config is None else {**self.PATCH_DEFAULTS, **config}
        if i0 is None:
            i0 = self.estimate_i0(calibration=calibration)
        if nuc_rows is None or cyto_rows is None or cells is None:
            cells, orphans, cyto_rows, nuc_rows = self.collect(i0, calibration=calibration)
            ref = self.estimate_reference(i0, nuc_rows=nuc_rows, calibration=calibration) if ref is None else ref
            for r in nuc_rows:
                if ref.get("a_ref"):
                    r["a_rel"] = r["area"] / ref["a_ref"]
                if ref.get("od_ref") and "od" in r:
                    r["h_rel"] = r["od"] / ref["od_ref"]
                if ref.get("e_ref") and np.isfinite(r.get("entropy", float("nan"))):
                    r["e_rel"] = r["entropy"] / ref["e_ref"]
        elif ref is None:
            ref = self.estimate_reference(i0, nuc_rows=nuc_rows, calibration=calibration)
            if calibration is not None:
                for r in nuc_rows:
                    if ref.get("a_ref") and ("a_rel" not in r or not np.isfinite(r["a_rel"])):
                        r["a_rel"] = r["area"] / ref["a_ref"]
                    if ref.get("od_ref") and "od" in r and ("h_rel" not in r or not np.isfinite(r["h_rel"])):
                        r["h_rel"] = r["od"] / ref["od_ref"]
                    if ref.get("e_ref") and np.isfinite(r.get("entropy", float("nan"))) and ("e_rel" not in r or not np.isfinite(r["e_rel"])):
                        r["e_rel"] = r["entropy"] / ref["e_ref"]

        all_props, all_masks = [], []
        for cel in list(cells) + ([orphans] if orphans is not None else []):
            all_props.extend(cel.nuc_props)
            all_masks.extend(cel.nuc_masks)

        areas = np.array([r["area"] for r in nuc_rows], dtype=float)
        centroids = [r["centroid"] for r in nuc_rows]
        labels = self._clusters(centroids, cfg)
        P = {}

        # P1: cellular density (cells / mm²)
        area_mm2 = self.width * self.height * (self.mpp ** 2) / 1e6 if self.mpp else float("nan")
        P["P1"] = {
            "n_cells": len(cyto_rows),
            "patch_area_mm2": area_mm2,
            "density_per_mm2": len(cyto_rows) / area_mm2 if self.mpp else float("nan"),
        }

        # P2: intra-patch reference
        P["P2"] = ref

        # P3: anisonucleosis
        if len(areas):
            p10, p90 = np.percentile(areas, [10, 90])
            P["P3"] = {
                "cv_area": float(areas.std() / areas.mean()) if areas.mean() else float("nan"),
                "p90_p10": float(p90 / p10) if p10 > 0 else float("nan"),
            }
        else:
            P["P3"] = {"cv_area": float("nan"), "p90_p10": float("nan")}

        # P5: spatial clustering (DBSCAN)
        clusters = {}
        for lab in sorted(set(labels.tolist()) - {-1}):
            idx = np.flatnonzero(labels == lab)
            clusters[f"K{lab + 1}"] = [nuc_rows[i]["id"] for i in idx]
        biggest = max((len(v) for v in clusters.values()), default=0)
        P["P5"] = {
            "n_clusters": len(clusters),
            "largest_cluster": biggest,
            "clustered_fraction": float((labels >= 0).mean()) if len(labels) else 0.0,
            "clusters": clusters,
        }

        # P6: nuclear overlap
        P["P6"] = {"overlap": self._nuclear_overlap(all_masks)}

        # P7: hyperchromatic crowded groups (HCG)
        cyto_by_id = {r["id"]: r for r in cyto_rows}
        hcg = []
        for cid, members in clusters.items():
            idx = [i for i, r in enumerate(nuc_rows) if r["id"] in set(members)]
            h_vals = [nuc_rows[i].get("h_rel", float("nan")) for i in idx]
            h_finite = [v for v in h_vals if v is not None and np.isfinite(v)]
            h_med = float(np.median(h_finite)) if h_finite else float("nan")
            if len(idx) >= cfg["hcg_n_min"] and np.isfinite(h_med) and h_med >= cfg["hcg_h_rel"]:
                g_areas = np.array([nuc_rows[i]["area"] for i in idx], dtype=float)
                nc_vals = [
                    cyto_by_id[nuc_rows[i]["cell"]]["nc"]
                    for i in idx
                    if nuc_rows[i]["cell"] in cyto_by_id and np.isfinite(cyto_by_id[nuc_rows[i]["cell"]]["nc"])
                ]
                hcg.append({
                    "cluster": cid,
                    "n": len(idx),
                    "nuc_ids": members,
                    "median_h_rel": h_med,
                    "median_nc": float(np.median(nc_vals)) if nc_vals else float("nan"),
                    "cv_area": float(g_areas.std() / g_areas.mean()) if g_areas.mean() else float("nan"),
                })
        P["P7"] = {"count": len(hcg), "groups": hcg}

        # P8: glandular architecture (orientation coherence & cluster aspect ratio)
        if all_props:
            theta = np.array([p.orientation for p in all_props])
            coherence = float(np.abs(np.mean(np.exp(2j * theta))))
        else:
            coherence = float("nan")
        aspect = float("nan")
        if clusters:
            big = max(clusters.values(), key=len)
            pts = np.array([r["centroid"] for r in nuc_rows if r["id"] in set(big)])
            if len(pts) >= 3:
                ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))
                aspect = float(np.sqrt(ev[1] / ev[0])) if ev[0] > 0 else float("inf")
        P["P8"] = {"orientation_coherence": coherence, "largest_cluster_aspect": aspect}

        # P9: dirty background / tumor diathesis
        P["P9"] = {"dirty_fraction": self._dirty_background(cells, orphans, i0, cfg, calibration=calibration)}

        # P10: patch quality score
        P["P10"] = self._quality(cyto_rows, cfg, i0=i0, calibration=calibration)
        P["cluster_labels"] = labels
        return P

    def to_json(
        self,
        save_path=None,
        i0=None,
        slide_id=None,
        patch_id=None,
        squamous_cellularity_count=5000,
        obscuration_percentage=None,
        transformation_zone_cells_count=10,
        specimen_type=None,
        detected_organisms=None,
        reactive_changes=None,
        config=None,
        indent=2,
        calibration=None,
        **slide_kwargs,
    ):
        """Build a JSON dictionary with all extracted information in the exact format
        expected by motor_xai (SlideInputData), and optionally save it to disk.

        Each cytoplasm with >= 1 nucleus is exported as one CellInstance (aggregating its
        nuclei when multinucleated), and each orphan nucleus (outside any cytoplasm) is
        exported as a CellInstance without cytoplasm. Spatial clusters found by DBSCAN (P5)
        are exported as ClusterInstance items with P6..P10 descriptors.

        Args:
            save_path: optional file path to write the JSON string
            i0: background intensity (if None, estimated via estimate_i0(calibration=calibration))
            slide_id: slide identifier (defaults to calibration.slide_id if calibrated, else image stem)
            patch_id: patch identifier (defaults to image stem)
            squamous_cellularity_count: estimated slide squamous cellularity (default 5000)
            obscuration_percentage: slide obscuration % in [0, 100] (if None, derived from P9 dirty_fraction)
            transformation_zone_cells_count: endocervical/metaplastic cell count (default 10)
            specimen_type: optional 'CONVENTIONAL' or 'LIQUID_BASED'
            detected_organisms: optional list of strings
            reactive_changes: optional list of strings
            config: optional dict overriding PATCH_DEFAULTS
            indent: JSON indentation when saving to save_path
            calibration: optional `SlideCalibration` providing WSI-level I0 and reference cell
            **slide_kwargs: any additional SlideInputData fields (e.g., patient_age, is_atrophic)

        Returns:
            dict conforming to motor_xai.schemas.models.SlideInputData
        """
        cfg = self.PATCH_DEFAULTS if config is None else {**self.PATCH_DEFAULTS, **config}
        if i0 is None:
            i0 = self.estimate_i0(calibration=calibration)
        if patch_id is None:
            patch_id = Path(self.image_path).stem
        if slide_id is None:
            slide_id = calibration.slide_id if calibration is not None else patch_id
        if specimen_type is None and calibration is not None and calibration.specimen_type is not None:
            specimen_type = calibration.specimen_type

        # 1. Run collection once, then estimate reference (P2) and populate relative metrics
        cells, orphans, cyto_rows, nuc_rows = self.collect(i0, calibration=calibration)
        ref = self.estimate_reference(i0, nuc_rows=nuc_rows, calibration=calibration)

        # Fallback to pixel-scale or Bethesda reference if needed so D1/D3/D5 are always populated
        a_ref = ref["a_ref"]
        od_ref = ref["od_ref"]
        e_ref = ref["e_ref"]
        if a_ref is None and nuc_rows:
            a_ref = float(np.median([r["area"] for r in nuc_rows]))
        if od_ref is None and nuc_rows:
            ods = [r["od"] for r in nuc_rows if "od" in r and np.isfinite(r["od"]) and r["od"] > 0]
            od_ref = float(np.median(ods)) if ods else None
        if e_ref is None and nuc_rows:
            ents = [r["entropy"] for r in nuc_rows if "entropy" in r and np.isfinite(r["entropy"]) and r["entropy"] > 0]
            e_ref = float(np.median(ents)) if ents else None

        for r in nuc_rows:
            if a_ref and a_ref > 0:
                r["a_rel"] = r["area"] / a_ref
            if od_ref and od_ref > 0 and "od" in r:
                r["h_rel"] = r["od"] / od_ref
            if e_ref and e_ref > 0 and np.isfinite(r.get("entropy", float("nan"))):
                r["e_rel"] = r["entropy"] / e_ref

        P = self.patch_metrics(
            i0=i0, cells=cells, orphans=orphans, cyto_rows=cyto_rows, nuc_rows=nuc_rows,
            ref=ref, config=cfg, calibration=calibration,
        )

        x_off = float(self.coords[0]) if self.coords is not None else 0.0
        y_off = float(self.coords[1]) if self.coords is not None else 0.0

        def poly_bbox(poly):
            return {
                "ymin": round(float(poly[:, 1].min() + y_off), 2),
                "xmin": round(float(poly[:, 0].min() + x_off), 2),
                "ymax": round(float(poly[:, 1].max() + y_off), 2),
                "xmax": round(float(poly[:, 0].max() + x_off), 2),
            }

        entropy_i0 = float(i0) if (calibration is not None and i0 is not None and i0 > 0) else None

        def force_entropy(cel, idx):
            ent = cel.chromatin_entropy(idx=idx, force=True, i0=entropy_i0)
            val = ent[0] if isinstance(ent, tuple) else ent
            return float(val) if np.isfinite(val) and val >= 0 else 2.5

        nucs_by_cell = {}
        for r in nuc_rows:
            nucs_by_cell.setdefault(r["cell"], []).append(r)

        cell_instances = []

        # 2. Build 1 CellInstance per cytoplasm that has >= 1 nucleus
        for n, cel in enumerate(cells, start=1):
            k = cel.num_nucleos()
            if k == 0:
                continue
            cid = f"{patch_id}_C{n}"
            c_nucs = nucs_by_cell.get(f"C{n}", [])

            nuc_areas = [r["area"] for r in c_nucs]
            nuc_solidities = [r["solidity"] for r in c_nucs]
            nuc_ods = [max(0.0, float(r["od"])) for r in c_nucs]
            nuc_cv_ods = [
                max(0.0, float(r["cv_od"]))
                for r in c_nucs
                if "cv_od" in r and np.isfinite(r["cv_od"])
            ]
            nuc_ents = [force_entropy(cel, i) for i in range(k)]
            nuc_circs = [r["circularity"] for r in c_nucs]
            nuc_ratios = [r["ratio"] for r in c_nucs]
            nuc_halos = [r["halo"] for r in c_nucs]

            # Mean nuclear area keeps (area_nuclear * num_nuclei) / area_cell == sum(nuc_areas) / area_cell
            an = float(max(1e-3, np.mean(nuc_areas)))
            sn = float(np.clip(np.mean(nuc_solidities), 0.0, 1.0))
            od_mean = float(max(0.0, np.mean(nuc_ods)))
            cv_od_val = round(float(max(0.0, np.mean(nuc_cv_ods))), 4) if nuc_cv_ods else None
            ent_mean = float(max(0.0, np.mean(nuc_ents)))
            ac = float(max(an, cel.area()))
            acyto = float(max(0.0, ac - sum(nuc_areas)))
            sc = float(np.clip(cel.cell_solidity(), 0.0, 1.0))
            ecc = cel.cell_eccentricity()
            ecc_val = round(float(np.clip(ecc, 0.0, 1.0)), 4) if np.isfinite(ecc) else None

            finite_circs = [c for c in nuc_circs if np.isfinite(c)]
            circ_val = round(float(np.clip(np.mean(finite_circs), 0.0, 1.0)), 4) if finite_circs else 0.90

            finite_ratios = [r for r in nuc_ratios if np.isfinite(r)]
            aspect_val = round(float(max(1.0, np.mean(finite_ratios))), 4) if finite_ratios else 1.0

            finite_halos = [h for h in nuc_halos if np.isfinite(h)]
            halo_ratio = round(float(np.mean(finite_halos)), 4) if finite_halos else None
            has_halo = bool(halo_ratio is not None and halo_ratio < cfg["halo_thr"])

            nc_val = round(float(np.clip(cel.nc_ratio(), 0.0, 1.0)), 4)
            ic_val = round(float(np.clip(1.0 - sn, 0.0, 1.0)), 4)
            icel_val = round(float(np.clip(1.0 - sc, 0.0, 1.0)), 4)
            iod_val = round(float(an * od_mean), 2)

            a_rel = round(float(an / a_ref), 3) if (a_ref is not None and a_ref > 0) else None
            h_rel = round(float(od_mean / od_ref), 3) if (od_ref is not None and od_ref > 0) else None
            e_rel = round(float(ent_mean / e_ref), 3) if (e_ref is not None and e_ref > 0) else None

            raw_mat = cel.cell_maturity()
            maturity_str = "intermediária" if raw_mat == "intermediaria" else raw_mat
            high_conf = bool(cel.is_high_confidence())

            if calibration is not None:
                excl_halo = bool(calibration.calibrator_config.get("exclude_halo", False))
                is_ref = bool(
                    (not excl_halo or not has_halo)
                    and calibration.is_calibrated_reference_cell(
                        patch_id=patch_id,
                        cell_idx=n,
                        high_conf=high_conf,
                        num_nuclei=k,
                        nuc_solidity=sn,
                        maturity=raw_mat,
                        area_nuclear=an,
                        area_cell=ac,
                        nc_ratio=nc_val,
                    )
                )
            else:
                is_ref = bool(
                    high_conf
                    and k == 1
                    and not has_halo
                    and sn >= 0.92
                    and (
                        (raw_mat in self.REFERENCE_MATURITY and nc_val <= 0.25)
                        or (self.mpp != 0 and ac >= 200.0 and nc_val <= 0.22 and 15.0 <= an <= 65.0)
                    )
                )
            if is_ref:
                annot = "intermediate_squamous"
            elif (
                calibration is not None
                and self.mpp
                and self.mpp > 0
                and high_conf
                and k == 1
                and sn >= 0.90
                and raw_mat == "parabasal"
                and 0.08 < nc_val <= 0.25
                and a_ref is not None
                and a_ref > 0
                and an <= 1.45 * a_ref
            ):
                annot = "parabasal"
            else:
                annot = None

            cell_instances.append({
                "instance_id": cid,
                "patch_id": patch_id,
                "bbox": poly_bbox(cel.cell_polygon),
                "cell_type_annotation": annot,
                "is_reference_candidate": is_ref,
                "area_nuclear": round(an, 2),
                "solidity": round(sn, 4),
                "optical_density_mean": round(od_mean, 4),
                "chromatin_entropy": round(ent_mean, 4),
                "cv_od": cv_od_val,
                "area_cell": round(ac, 2),
                "area_cytoplasmic": round(acyto, 2),
                "num_nuclei": int(k),
                "eccentricity_cell": ecc_val,
                "solidity_cell": round(sc, 4),
                "ratio_area_normalized": a_rel,
                "nc_ratio": nc_val,
                "ratio_od_normalized": h_rel,
                "irregularity_contour": ic_val,
                "circularity": circ_val,
                "aspect_ratio": aspect_val,
                "ratio_entropy_normalized": e_rel,
                "cellular_maturity": maturity_str,
                "has_perinuclear_halo": has_halo,
                "perinuclear_halo_ratio": halo_ratio,
                "iod": iod_val,
                "irregularity_contour_cell": icel_val,
                "is_binucleated": bool(k >= 2),
                "is_well_preserved": high_conf,
                "is_poorly_preserved": not high_conf,
                "confidence": round(float(np.clip(cel.confidence, 0.0, 1.0)), 4),
            })

        # 3. Build 1 CellInstance per orphan nucleus (outside any cytoplasm)
        if orphans is not None:
            for i in range(orphans.num_nucleos()):
                oid = f"{patch_id}_ORPHAN_N{i + 1}"
                an = float(max(1e-3, orphans.nuc_area(i)))
                sn = float(np.clip(orphans.nuc_solidity(i), 0.0, 1.0))
                od_mean = float(max(0.0, orphans.optical_density(i0, i)))
                cv_od_raw = orphans.cv_od(i0, i)
                cv_od_val = round(float(max(0.0, cv_od_raw)), 4) if np.isfinite(cv_od_raw) else None
                ent_mean = force_entropy(orphans, i)
                circ = orphans.nuc_circularity(i)
                circ_val = round(float(np.clip(circ, 0.0, 1.0)), 4) if np.isfinite(circ) else 0.90
                ratio = orphans.major_minor_axis_ratio(i)
                aspect_val = round(float(max(1.0, ratio)), 4) if np.isfinite(ratio) else 1.0
                ic_val = round(float(np.clip(1.0 - sn, 0.0, 1.0)), 4)
                iod_val = round(float(an * od_mean), 2)
                a_rel = round(float(an / a_ref), 3) if (a_ref is not None and a_ref > 0) else None
                h_rel = round(float(od_mean / od_ref), 3) if (od_ref is not None and od_ref > 0) else None
                e_rel = round(float(ent_mean / e_ref), 3) if (e_ref is not None and e_ref > 0) else None
                high_conf = bool(orphans.is_high_confidence())

                cell_instances.append({
                    "instance_id": oid,
                    "patch_id": patch_id,
                    "bbox": poly_bbox(orphans.nuc_polygons[i]),
                    "cell_type_annotation": None,
                    "is_reference_candidate": False,
                    "area_nuclear": round(an, 2),
                    "solidity": round(sn, 4),
                    "optical_density_mean": round(od_mean, 4),
                    "chromatin_entropy": round(ent_mean, 4),
                    "cv_od": cv_od_val,
                    "area_cell": None,
                    "area_cytoplasmic": None,
                    "num_nuclei": 1,
                    "eccentricity_cell": None,
                    "solidity_cell": 0.95,
                    "ratio_area_normalized": a_rel,
                    "nc_ratio": None,
                    "ratio_od_normalized": h_rel,
                    "irregularity_contour": ic_val,
                    "circularity": circ_val,
                    "aspect_ratio": aspect_val,
                    "ratio_entropy_normalized": e_rel,
                    "cellular_maturity": "indefinido",
                    "has_perinuclear_halo": False,
                    "perinuclear_halo_ratio": None,
                    "iod": iod_val,
                    "irregularity_contour_cell": 0.05,
                    "is_binucleated": False,
                    "is_well_preserved": high_conf,
                    "is_poorly_preserved": not high_conf,
                    "confidence": round(float(np.clip(orphans.confidence, 0.0, 1.0)), 4),
                })

        # 4. Build ClusterInstance items from P5..P10
        all_props, all_masks = [], []
        for cel in list(cells) + ([orphans] if orphans is not None else []):
            all_props.extend(cel.nuc_props)
            all_masks.extend(cel.nuc_masks)
        hcg_by_cid = {g["cluster"]: g for g in P["P7"]["groups"]}
        dirty_frac = P["P9"]["dirty_fraction"]
        has_diathesis = bool(np.isfinite(dirty_frac) and dirty_frac >= cfg["dirty_fraction_thr"])
        q_score = round(float(np.clip(P["P10"]["score"], 0.0, 1.0)), 4)
        is_inconclusive = bool(q_score < cfg["min_quality"] or not self.is_high_confidence())

        cluster_instances = []
        for cid, member_ids in P["P5"]["clusters"].items():
            idx = [i for i, r in enumerate(nuc_rows) if r["id"] in set(member_ids)]
            if len(idx) < 2:
                continue
            member_polys = [nuc_rows[i]["poly"] for i in idx]
            stacked = np.vstack(member_polys)
            c_masks = [all_masks[i] for i in idx if i < len(all_masks)]
            c_overlap = round(float(np.clip(self._nuclear_overlap(c_masks), 0.0, 1.0)), 4)
            is_hcg = cid in hcg_by_cid
            ratios = [nuc_rows[i]["ratio"] for i in idx if np.isfinite(nuc_rows[i]["ratio"])]
            elong = round(float(max(1.0, np.median(ratios))), 4) if ratios else 1.0
            ods = [max(0.0, float(nuc_rows[i]["od"])) for i in idx if "od" in nuc_rows[i] and np.isfinite(nuc_rows[i]["od"])]
            od_cluster = round(float(np.mean(ods)), 4) if ods else 1.0
            cluster_thetas = [
                float(all_props[i].orientation)
                for i in idx
                if i < len(all_props) and np.isfinite(all_props[i].orientation)
            ]
            if len(cluster_thetas) >= 3:
                cluster_coherence = float(np.abs(np.mean(np.exp(2j * np.asarray(cluster_thetas, dtype=float)))))
            else:
                cluster_coherence = 0.0
            has_palisading = bool(len(idx) >= 3 and elong >= 1.50 and cluster_coherence >= 0.65)

            cluster_instances.append({
                "cluster_id": f"{patch_id}_{cid}",
                "patch_id": patch_id,
                "bbox": poly_bbox(stacked),
                "num_cells": len(idx),
                "is_3d_overlapping": bool(c_overlap >= cfg["overlap_3d_thr"]),
                "nuclear_overlapping_ratio": c_overlap,
                "is_hyperchromatic_crowded_group": bool(is_hcg),
                "loss_of_honeycomb": bool(is_hcg and c_overlap >= cfg["overlap_3d_thr"]),
                "has_feathering": False,
                "has_rosettes": False,
                "has_palisading": has_palisading,
                "nuclear_elongation_ratio": elong,
                "has_dirty_background_diathesis": has_diathesis,
                "patch_quality_score": q_score,
                "is_inconclusive": is_inconclusive,
                "has_mitoses": False,
                "has_apoptotic_bodies": False,
                "optical_density_mean": od_cluster,
                "is_well_preserved": bool(self.is_high_confidence() and not is_inconclusive),
                "is_poorly_preserved": bool(not self.is_high_confidence() or is_inconclusive),
                "confidence": round(float(np.clip(self.confidence, 0.0, 1.0)), 4),
            })

        if obscuration_percentage is None:
            obscuration_percentage = round(float(np.clip(dirty_frac * 100.0, 0.0, 100.0)), 2) if np.isfinite(dirty_frac) else 0.0

        payload = {
            "slide_id": str(slide_id),
            "specimen_type": specimen_type,
            "squamous_cellularity_count": int(squamous_cellularity_count),
            "obscuration_percentage": float(obscuration_percentage),
            "transformation_zone_cells_count": int(transformation_zone_cells_count),
            "has_tumor_diathesis": has_diathesis,
            "detected_organisms": list(detected_organisms) if detected_organisms else [],
            "reactive_changes": list(reactive_changes) if reactive_changes else [],
            "cells": cell_instances,
            "clusters": cluster_instances,
        }
        if calibration is not None:
            if self.mpp and self.mpp > 0:
                payload["microns_per_pixel"] = float(self.mpp)
            payload.update(
                _build_calibration_handshake_fields(
                    calibration=calibration,
                    mpp=self.mpp,
                    patch_keys=(patch_id, str(self.image_path), Path(self.image_path).name, Path(self.image_path).stem),
                )
            )
        payload.update(slide_kwargs)

        if save_path is not None:
            out = Path(save_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=indent, ensure_ascii=False), encoding="utf-8")

        return payload

    def evaluate_bethesda(
        self,
        config_path=None,
        save_input_json=None,
        save_report_json=None,
        engine_dir=None,
        **to_json_kwargs,
    ):
        """Convert this patch to SlideInputData JSON and optionally run an external engine_pipeline.

        Args:
            config_path: path to thresholds.yaml (defaults to <engine_pipeline>/config/thresholds.yaml)
            save_input_json: optional path to save the intermediate morphometry JSON (SlideInputData)
            save_report_json: optional path to save the final BethesdaDiagnosticReport JSON
            engine_dir: optional path to the external engine_pipeline directory
            **to_json_kwargs: forwarded to self.to_json()

        Returns:
            BethesdaDiagnosticReport returned by engine_pipeline
        """
        payload = self.to_json(save_path=save_input_json, **to_json_kwargs)
        return run_motor_xai(
            payload,
            config_path=config_path,
            save_report_json=save_report_json,
            engine_dir=engine_dir,
        )

    def plot_segmentation(self, save_path=None, fill_alpha=0.25, i0=None, dpi=200):
        """Plot the patch with the segmentation and two tables of morphometric parameters.

        Cytoplasms are labelled C1, C2, ... and nuclei N1, N2, ... on the image.
        One table lists the cytoplasms and another lists the nuclei, with the
        cytoplasm each nucleus belongs to ('-' for nuclei outside any cytoplasm,
        drawn dashed).

        Args:
            save_path: where to save the figure (not saved if None)
            fill_alpha: transparency of the polygon fill
            i0: background intensity, used to compute the optical density (skipped if None)
            dpi: resolution of the saved figure

        Returns:
            fig: the matplotlib figure
        """
        colors = {0: "lime", 1: "magenta"}
        unit = "µm" if self.mpp != 0 else "px"
        _, _, cyto_rows, nuc_rows = self.collect(i0)

        cyto_header = ["cytoplasm", f"area\n({unit}²)", "solidity", "# nuclei"]
        cyto_cells = [[r["id"], f"{r['area']:.1f}", f"{r['solidity']:.2f}", str(r["n_nuc"])]
                      for r in cyto_rows]
        nuc_header = ["nucleus", "cytoplasm", f"area\n({unit}²)", f"perim\n({unit})",
                      "solidity", "axis\nratio"] + (["OD"] if i0 is not None else [])
        nuc_cells = []
        for r in nuc_rows:
            row = [r["id"], r["cell"], f"{r['area']:.1f}", f"{r['perim']:.1f}",
                   f"{r['solidity']:.2f}", f"{r['ratio']:.2f}"]
            if i0 is not None:
                row.append(f"{r['od']:.2f}")
            nuc_cells.append(row)

        fig_w, row_h = 22, 0.32
        img_h = fig_w * self.height / self.width
        max_rows = max(len(cyto_cells), len(nuc_cells)) + 2
        fig = plt.figure(figsize=(fig_w, img_h + row_h * max_rows + 1.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[img_h, row_h * max_rows], hspace=0.05)
        ax = fig.add_subplot(gs[0, :])
        ax.imshow(self.patch)

        for r in cyto_rows:
            ax.add_patch(Polygon(r["poly"], closed=True, fill=True, facecolor=colors[0],
                                 alpha=fill_alpha, edgecolor="none"))
            ax.add_patch(Polygon(r["poly"], closed=True, fill=False,
                                 edgecolor=colors[0], linewidth=1.2))
            cx, cy = r["poly"].mean(axis=0)
            ax.text(cx, cy, r["id"], fontsize=10, color="white", ha="center", va="center",
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.7,
                              edgecolor="none"))
        for r in nuc_rows:
            orphan = r["cell"] == "-"
            ax.add_patch(Polygon(r["poly"], closed=True, fill=not orphan, facecolor=colors[1],
                                 alpha=fill_alpha, edgecolor="none"))
            ax.add_patch(Polygon(r["poly"], closed=True, fill=False, edgecolor=colors[1],
                                 linewidth=1.2, linestyle="--" if orphan else "-"))
            cx, cy = r["poly"].mean(axis=0)
            ax.text(cx, cy - 8, r["id"], fontsize=7, color="black", ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.8,
                              edgecolor=colors[1], linewidth=0.5))
        ax.set_title(f"{Path(self.image_path).name} — {len(cyto_rows)} cytoplasms, "
                     f"{len(nuc_rows)} nuclei")
        ax.axis("off")

        def draw_table(sub, cell_text, header, title):
            sub.axis("off")
            sub.set_title(title)
            if not cell_text:
                return
            frac = (len(cell_text) + 1.8) / max_rows
            table = sub.table(cellText=cell_text, colLabels=header, cellLoc="center",
                              bbox=[0, 1 - frac, 1, frac])
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            for j in range(len(header)):
                table[0, j].set_facecolor("#dddddd")

        draw_table(fig.add_subplot(gs[1, 0]), cyto_cells, cyto_header, "Cytoplasms")
        draw_table(fig.add_subplot(gs[1, 1]), nuc_cells, nuc_header, "Nuclei")

        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        return fig

    def plot_interactive(self, save_path=None, i0=None, show=False):
        """Interactive (zoom/pan) version of the plot, with the parameters shown on hover.

        Hover over a cytoplasm or a nucleus to see its morphometric parameters.
        Needs plotly.

        Args:
            save_path: where to save the HTML file (not saved if None)
            i0: background intensity, used to compute the optical density (skipped if None)
            show: open the figure in the browser

        Returns:
            fig: the plotly figure
        """
        import plotly.express as px
        import plotly.graph_objects as go

        unit = "µm" if self.mpp != 0 else "px"
        _, _, cyto_rows, nuc_rows = self.collect(i0)

        fig = px.imshow(self.patch, binary_string=True)
        fig.update_traces(hoverinfo="skip")

        def add(rows, text_fn, color, name, dash=None):
            for k, r in enumerate(rows):
                closed = np.vstack([r["poly"], r["poly"][:1]])
                fig.add_trace(go.Scatter(
                    x=closed[:, 0], y=closed[:, 1], mode="lines", fill="toself",
                    fillcolor=color.replace("1)", "0.2)"), line=dict(color=color, width=1.5,
                                                                       dash=dash),
                    hoveron="fills+points", text=text_fn(r), hoverinfo="text",
                    name=name, legendgroup=name, showlegend=(k == 0)))

        def cyto_text(r):
            return (f"<b>{r['id']}</b><br>area: {r['area']:.1f} {unit}²<br>"
                    f"solidity: {r['solidity']:.2f}<br># nuclei: {r['n_nuc']}")

        def nuc_text(r):
            t = (f"<b>{r['id']}</b> (cytoplasm {r['cell']})<br>area: {r['area']:.1f} {unit}²<br>"
                 f"perimeter: {r['perim']:.1f} {unit}<br>solidity: {r['solidity']:.2f}<br>"
                 f"axis ratio: {r['ratio']:.2f}")
            return t + (f"<br>OD: {r['od']:.2f}" if "od" in r else "")

        add(cyto_rows, cyto_text, "rgba(0,255,0,1)", "cytoplasm")
        add([r for r in nuc_rows if r["cell"] != "-"], nuc_text, "rgba(255,0,255,1)", "nucleus")
        add([r for r in nuc_rows if r["cell"] == "-"], nuc_text, "rgba(255,0,255,1)",
            "nucleus (no cytoplasm)", dash="dash")

        # id labels
        for rows, color in ((cyto_rows, "white"), (nuc_rows, "yellow")):
            cents = np.array([r["poly"].mean(axis=0) for r in rows]) if rows else np.empty((0, 2))
            fig.add_trace(go.Scatter(
                x=cents[:, 0], y=cents[:, 1], mode="text", text=[r["id"] for r in rows],
                textfont=dict(color=color, size=11 if color == "white" else 9),
                hoverinfo="skip", showlegend=False))

        fig.update_layout(title=f"{Path(self.image_path).name} — {len(cyto_rows)} cytoplasms, "
                                f"{len(nuc_rows)} nuclei",
                          height=900, margin=dict(l=0, r=0, t=40, b=0),
                          xaxis=dict(visible=False), yaxis=dict(visible=False),
                          legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.7)"),
                          dragmode="pan")
        config = dict(scrollZoom=True, displaylogo=False)  # mouse wheel zooms, drag pans
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.write_html(str(save_path), include_plotlyjs=True, config=config)
        if show:
            fig.show(config=config)
        return fig
    
class Cel: 
    """
    Class to represent a cell, with all the features that need to be extracted for each cell
    """
    # patch-level confidence from which a cell is considered "high confidence" (initial value,
    # configurable: change the class attribute or pass `threshold` to is_high_confidence)
    CONFIDENCE_THRESHOLD = 0.7

    def __init__(self, patch, coords, cell_polygon, nuc_polygons, confidence=1, mpp=0,
                 flags=None, flag_values=None, intensity=None):
        """
        Args:
            patch: The patch of the cell
            coords: The coordinates of the cell
            cell_polygon: The polygon of the cytoplasm (None for a group of nuclei
                that do not belong to any cytoplasm)
            nuc_polygons: List of polygons of the nuclei inside the cytoplasm
                (a single polygon is also accepted)
            confidence: segmentation confidence of the PATCH the cell comes from (a single value
                shared by all its cells; there is no per-instance confidence). Patch.build_cells
                fills it in.
            mpp: micrometers per pixel
            flags: optional {check_name: bool} per-cell quality flags (True = suspicious), computed
                by Patch when it has quality_checks. None = no checks.
            flag_values: optional {check_name: float} measured quantity behind each flag
            intensity: optional 2D intensity image (same shape as the patch) used for OD, entropy
                and halo. None = channel 0 (red) of the patch, as before. Patch passes its own.
        """
        self.patch = patch
        self.intensity = intensity if intensity is not None else patch[:, :, 0]
        self.coords = coords
        self.cell_polygon = cell_polygon
        self.confidence = confidence
        self.flags = dict(flags) if flags else {}
        self.flag_values = dict(flag_values) if flag_values else {}
        self.mpp = mpp

        if isinstance(nuc_polygons, np.ndarray) and nuc_polygons.ndim == 2:
            nuc_polygons = [nuc_polygons]

        # creating masks from polygons and getting properties
        # polygons are (x, y) = (col, row); polygon2mask expects (row, col) and a 2D shape
        shape = self.patch.shape[:2]
        if self.cell_polygon is not None:
            self.cell_mask = polygon2mask(shape, self.cell_polygon[:, ::-1])
            self.cell_props = regionprops(self.cell_mask.astype(int))
        else:
            self.cell_mask = None
            self.cell_props = []

        # one regionprops per nucleus (degenerate polygons with an empty mask are dropped)
        self.nuc_polygons = []
        self.nuc_props = []
        self.nuc_masks = []
        for poly in nuc_polygons:
            nuc_mask = polygon2mask(shape, poly[:, ::-1])
            props = regionprops(nuc_mask.astype(int), intensity_image=self.intensity)
            if props:
                self.nuc_polygons.append(poly)
                self.nuc_props.append(props[0])
                self.nuc_masks.append(nuc_mask)


    def area(self):
        """
        Calculate the area of the cytoplasm (assumed to include its nuclei)

        Area = Cyto Area pixels * (µm/pixel)^2
        """
        return self.cell_props[0].area * (self.mpp ** 2) if self.mpp != 0 else self.cell_props[0].area # converting to µm^2 if mpp is known

    def nuc_area(self, idx=0):
        """
        Calculate the area of the nucleus idx

        Area = Nuc Area pixels * (µm/pixel)^2
        """
        return self.nuc_props[idx].area * (self.mpp ** 2) if self.mpp != 0 else self.nuc_props[idx].area # converting to µm^2 if mpp is known


    def nuc_solidity(self, idx=0):
        """
        Calculate the solidity of the nucleus idx

        Solidity = Nuc Area / Convex Hull Area
        """
        return self.nuc_props[idx].solidity 

    def cell_solidity(self):
        """
        Calculate the solidity of the cell

        Solidity = Cell Area / Convex Hull Area

        Pure value (not weighted). The patch-level confidence and the per-cell quality flags
        are exposed separately (self.confidence, triggered_flags(), is_high_confidence()).
        """
        return self.cell_props[0].solidity

    def triggered_flags(self):
        """
        Names of the per-cell quality checks that were triggered (suspicious cell)

        Empty list if none was triggered or if no quality_checks were enabled in the Patch.
        Measured values are in self.flag_values.
        """
        return [name for name, hit in self.flags.items() if hit]

    def is_high_confidence(self, threshold=None, use_flags=True):
        """
        True if the cell is reliable enough to trigger rules

        high confidence = patch-level confidence >= threshold AND (if use_flags) no per-cell
        quality flag triggered.

        threshold: None uses Cel.CONFIDENCE_THRESHOLD (default 0.7, configurable).
        use_flags: False ignores the per-cell flags and uses only the patch confidence.
            Without quality_checks in the Patch there are no flags, so both are equivalent.

        Measures that depend on the cytoplasm (M5, M6, M8, D2, D7, D10) should only be
        used by the rules when this is True. They are NOT weighted by the confidence:
        the value is returned pure and the confidence/flags travel alongside it.
        """
        if threshold is None:
            threshold = self.CONFIDENCE_THRESHOLD
        if self.confidence < threshold:
            return False
        return not (use_flags and self.triggered_flags())

    def cell_eccentricity(self):
        """
        Calculate the eccentricity of the cell (M7)

        e = sqrt(1 - (b/a)^2), a and b being the semi-axes of the equivalent ellipse
        """
        return self.cell_props[0].eccentricity if self.cell_props else float("nan")

    def nc_ratio(self):
        """
        Calculate the nucleus/cytoplasm ratio (D2)

        N/C = sum(nuclei areas) / cell area (cell area includes the nuclei)

        Dimensionless (mpp cancels out). nan if the cell has no cytoplasm.
        """
        if not self.cell_props:
            return float("nan")
        return sum(self.nuc_area(i) for i in range(len(self.nuc_props))) / self.area()

    def cell_irregularity(self):
        """
        Calculate the irregularity of the cell contour (D10)

        I_cel = 1 - Cell Solidity (pure value; check is_high_confidence() before using it in rules)
        """
        return 1 - self.cell_solidity() if self.cell_props else float("nan")

    # default classification thresholds for cell maturity (D6)
    # Superficial: large cell (>= 1200 µm²), small nucleus (N/C <= 0.03)
    # Intermediária: medium-large cell (>= 600 µm²), normal nucleus (N/C <= 0.08)
    # Parabasal: smaller cell (>= 200 µm²), moderate N/C (N/C <= 0.25)
    # Basal: small cell (< 200 µm²), high N/C (> 0.25)
    MATURITY_THRESHOLDS = {
        "superficial": {"max_nc": 0.03, "min_area": 1200.0},
        "intermediaria": {"max_nc": 0.08, "min_area": 600.0},
        "parabasal": {"max_nc": 0.25, "min_area": 200.0},
    }

    def cell_maturity(self, thresholds=None):
        """
        Classify functional cellular maturity (D6) into:
        'superficial', 'intermediaria', 'parabasal', or 'basal'.

        f(Ac, N/C) contextualizes whether a high N/C is normal (parabasal/basal)
        or abnormal (mature squamous cells).

        If mpp == 0, area is in pixels, so the classification relies purely on the
        dimensionless N/C ratio.
        """
        if self.cell_polygon is None or not self.cell_props:
            return "indefinido"

        nc = self.nc_ratio()
        if np.isnan(nc):
            return "indefinido"

        th = self.MATURITY_THRESHOLDS if thresholds is None else thresholds
        t_sup = th["superficial"]
        t_int = th["intermediaria"]
        t_pb = th["parabasal"]

        if self.mpp != 0:
            ac = self.area()
            if nc <= t_sup["max_nc"] and ac >= t_sup["min_area"]:
                return "superficial"
            elif nc <= t_int["max_nc"] and ac >= t_int["min_area"]:
                return "intermediaria"
            elif nc <= t_pb["max_nc"] and ac >= t_pb["min_area"]:
                return "parabasal"
            else:
                return "basal"
        else:
            # dimensionless fallback based on N/C alone when spatial calibration is absent
            if nc <= t_sup["max_nc"]:
                return "superficial"
            elif nc <= t_int["max_nc"]:
                return "intermediaria"
            elif nc <= t_pb["max_nc"]:
                return "parabasal"
            else:
                return "basal"

    def nuc_perimeter(self, idx=0, method="polygon"):
        """
        Calculate the perimeter of the nucleus idx

        method:
            "polygon": Euclidean perimeter computed from the polygon vertices
                (avoids pixel-counting aliasing/overestimation as required by Section 2).
            "regionprops": perimeter from skimage.measure.regionprops (pixel contour).

        Perimeter = Nuc Perimeter pixels * µm/pixel (or pixels if mpp == 0)
        """
        if method == "polygon":
            poly = self.nuc_polygons[idx]
            if len(poly) < 2:
                return 0.0
            diffs = poly - np.roll(poly, -1, axis=0)
            perim = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        elif method == "regionprops":
            perim = float(self.nuc_props[idx].perimeter)
        else:
            raise ValueError(f"unknown method {method!r}; use 'polygon' or 'regionprops'")

        return perim * self.mpp if self.mpp != 0 else perim

    def nuc_circularity(self, idx=0, perim_method="polygon"):
        """
        Calculate the circularity of the nucleus idx (auxiliary D4)

        Circularity = 4 * pi * Area / (Perimeter^2)

        A perfect circle has circularity = 1.0; lower values indicate elongation
        or irregular, indented contours.
        """
        p = self.nuc_perimeter(idx, method=perim_method)
        if p <= 0:
            return float("nan")
        return float((4 * np.pi * self.nuc_area(idx)) / (p ** 2))

    def nuc_irregularity(self, idx=0):
        """
        Calculate the primary contour irregularity of the nucleus idx (D4)

        I_c = 1 - Nuclear Solidity

        Higher values indicate notches, indentations, or grooves.
        """
        return 1.0 - self.nuc_solidity(idx)

    def nuc_relative_size(self, a_ref=None, idx=0):
        """
        Calculate the relative nuclear size (D1)

        A_rel = nuc_area / A_ref

        a_ref: reference nuclear area in µm² (or px² if mpp == 0). If None and mpp != 0,
            defaults to 35.0 µm² (standard Bethesda fallback for normal intermediate squamous cells).
            If None and mpp == 0, returns nan because 35 µm² cannot be compared without calibration.
        """
        if a_ref is None:
            if self.mpp != 0:
                a_ref = 35.0
            else:
                return float("nan")
        if a_ref <= 0:
            return float("nan")
        return self.nuc_area(idx) / a_ref

    def nuc_relative_hyperchromasia(self, od_ref, i0, idx=0):
        """
        Calculate the relative hyperchromasia of the nucleus idx (D3)

        H_rel = OD_n / OD_ref

        od_ref: reference optical density (typically median of intermediate cells in patch)
        i0: background intensity of the slide
        """
        if od_ref is None or od_ref <= 0:
            return float("nan")
        return self.optical_density(i0, idx) / od_ref

    def chromatin_relative_heterogeneity(self, e_ref, idx=0, method="histogram", levels=32, min_area=None, force=False, i0=None):
        """
        Calculate the relative chromatin heterogeneity of the nucleus idx (D5)

        E_rel = E_n / E_ref

        e_ref: reference chromatin entropy (typically median of intermediate cells in patch)
        i0: optional background intensity for exposure-invariant normalized transmittance entropy
        Returns float, or tuple (E_rel, confidence) if chromatin_entropy was forced with low confidence.
        """
        if e_ref is None or e_ref <= 0:
            return float("nan")
        ent = self.chromatin_entropy(idx=idx, method=method, levels=levels, min_area=min_area, force=force, i0=i0)
        if isinstance(ent, tuple):
            val, conf = ent
            return (val / e_ref, conf)
        if np.isnan(ent):
            return float("nan")
        return ent / e_ref

    def major_minor_axis_ratio(self, idx=0):
        """
        Calculate the ratio of the major axis to the minor axis of the nucleus idx

        Ratio = Major Axis / Minor Axis
        """
        minor = self.nuc_props[idx].axis_minor_length
        return self.nuc_props[idx].axis_major_length / minor if minor else float("nan")


    def optical_density(self, i0, idx=0):
        """
        Calculate the optical density of the nucleus idx

        Optical Density = -log10(I / I0)

        Where I is the avg intensity of the nucleus and I0 is the intensity of the background

        i0 is passed as argument and must be calibrated with the slide 
        """
        i0_eff = max(float(i0), 1.0)
        i = getattr(self.nuc_props[idx], "intensity_mean", None)
        if i is None:
            i = self.nuc_props[idx].mean_intensity
        val = float(np.clip(i, 1.0, i0_eff))
        return float(max(0.0, -np.log10(val / i0_eff)))

    def cv_od(self, i0, idx=0):
        """
        Calculate the coefficient of variation of the optical density of the nucleus idx

        CV_OD = std(OD) / mean(OD), over the pixels inside the nuclear mask

        Complements the chromatin entropy for small nuclei. nan if the mean OD is 0.
        """
        i0_eff = max(float(i0), 1.0)
        props = self.nuc_props[idx]
        values = np.clip(props.image_intensity[props.image].astype(float), 1.0, i0_eff)  # avoid log(0) or negative OD
        od = np.maximum(0.0, -np.log10(values / i0_eff))
        mean = od.mean()
        return float(od.std() / mean) if mean > 1e-12 else float("nan")

    def optical_mass_proxy(self, i0, idx=0):
        """
        Calculate the optical mass proxy of the nucleus idx (D8)

        IOD_p = Nuc Area * Optical Density

        Do not interpret as stoichiometric DNA content.
        """
        return self.nuc_area(idx) * self.optical_density(i0, idx)

    def perinuclear_halo(self, i0, idx=0, radius_um=3.0, radius_px=None):
        """
        Calculate the perinuclear halo ratio (D7)

        Hal = OD_anel / OD_cito_periferico

        Where:
            OD_anel: mean optical density of the ring around the nucleus
                (obtained by morphological dilation of the nuclear mask by radius r,
                excluding the nucleus itself, restricted to the cytoplasm).
            OD_cito_periferico: mean optical density of the peripheral cytoplasm
                (cytoplasm excluding the nucleus and the dilated ring).

        In true halos (koilocytosis in HPV/LSIL), the perinuclear zone is clear
        (higher intensity, lower OD), resulting in Hal < 1.0.

        Args:
            i0: background intensity of the slide (clean background).
            idx: index of the nucleus.
            radius_um: dilation radius in micrometers (default 3.0 µm). Ignored if
                radius_px is explicitly provided or if mpp == 0.
            radius_px: explicit dilation radius in pixels. If None, derived from
                radius_um / mpp (fallback: 5 pixels if mpp == 0).

        Returns:
            Hal: float ratio, or nan if no cytoplasm, or if the ring / peripheral
                cytoplasm is empty.
        """
        if self.cell_mask is None or idx >= len(self.nuc_masks):
            return float("nan")

        # determine radius in pixels
        if radius_px is None:
            if self.mpp != 0:
                radius_px = max(1, int(round(radius_um / self.mpp)))
            else:
                radius_px = 5
        else:
            radius_px = max(1, int(round(radius_px)))

        # crop to the cell bbox expanded by the radius: nucleus pixels farther than radius_px from the cell cannot reach it, so the result is identical to the full-image computation but much faster
        r0, c0, r1, c1 = self.cell_props[0].bbox
        r0, c0 = max(0, r0 - radius_px), max(0, c0 - radius_px)
        r1, c1 = min(self.cell_mask.shape[0], r1 + radius_px), min(self.cell_mask.shape[1], c1 + radius_px)
        crop = (slice(r0, r1), slice(c0, c1))
        nuc_m = self.nuc_masks[idx][crop]
        cell_m = self.cell_mask[crop]
        dilated = dilation(nuc_m, disk(radius_px))

        ring_mask = (dilated & ~nuc_m) & cell_m
        perif_mask = cell_m & ~dilated

        if not np.any(ring_mask) or not np.any(perif_mask):
            return float("nan")

        i0_eff = max(float(i0), 1.0)
        intensity = self.intensity[crop].astype(float)
        # avoid log10(0) and negative pixel OD above I0
        ring_vals = np.clip(intensity[ring_mask], 1.0, i0_eff)
        perif_vals = np.clip(intensity[perif_mask], 1.0, i0_eff)

        od_ring = float(np.maximum(0.0, -np.log10(ring_vals / i0_eff)).mean())
        od_perif = float(np.maximum(0.0, -np.log10(perif_vals / i0_eff)).mean())

        if od_perif <= 1e-12:
            return float("nan")
        return float(od_ring / od_perif)

    # minimum nucleus area (pixels) per chromatin_entropy method; the GLCM is sparser, so it needs more pixels
    MIN_AREA_ENTROPY = {"histogram": 100, "glcm": 200}

    def chromatin_entropy(self, idx=0, method="histogram", levels=32, min_area=None, force=False, i0=None):
        """
        Calculate the chromatin entropy of the nucleus idx (Shannon, in bits)

        Entropy = -sum(P * log2(P))

        method:
            "histogram": P(i) = fraction of nucleus pixels in intensity bin i
                (intensity distribution only; stable, cheap, no spatial information).
            "glcm": P(i,j) = normalized gray-level co-occurrence matrix restricted
                to the nuclear mask (distance 1, angles 0/45/90/135, symmetric),
                capturing the spatial texture of the chromatin.

        levels: number of gray levels used to quantize intensities
            (maximum entropy = log2(levels) for the histogram, 2*log2(levels) for the GLCM).
        min_area: minimum nucleus area (in pixels, independent of mpp). None uses the
            per-method default in MIN_AREA_ENTROPY (histogram=100, glcm=200). Below it the
            estimate is too sparse/biased and nan is returned (unless force=True).
        force: if True, compute even when area < min_area. In that case the PURE entropy is
            returned together with its confidence as a tuple (entropy, confidence), where
            confidence = area / min_area in [0, 1) (linear heuristic, not a calibrated
            probability; small nuclei bias the entropy downwards). The value is NOT multiplied
            by the confidence. When area >= min_area (confidence 1) a plain float is returned.
            So the return type is a float, or a tuple only for forced low-confidence results.
        i0: optional background intensity. When provided (> 0), quantizes normalized
            transmittance T = I / I0 into [0, 1) across `levels` bins so chromatin entropy is
            invariant to microscope exposure/gain; when None, uses raw 0-255 quantization.
        """
        if method not in ("histogram", "glcm"):
            raise ValueError(f"unknown method {method!r}; use 'histogram' or 'glcm'")
        if min_area is None:
            min_area = self.MIN_AREA_ENTROPY[method]

        props = self.nuc_props[idx]
        confidence = 1.0
        if props.area < min_area:
            if not force:
                return float("nan")
            confidence = props.area / min_area

        if i0 is not None and i0 > 0:
            # quantize normalized transmittance T = I / I0 into `levels` bins in [0, 1)
            q = np.clip((props.image_intensity.astype(float) / float(i0)) * levels, 0, levels - 1).astype(np.intp)
        else:
            # quantize raw 0-255 intensities into `levels` bins (legacy fixed scale)
            q = np.clip(props.image_intensity.astype(float) * levels / 256.0, 0, levels - 1).astype(np.intp)
        mask = props.image  # True only inside the nucleus (bounding box minus background)

        if method == "histogram":
            counts = np.bincount(q[mask], minlength=levels).astype(float)
        else:
            # extra level `levels` marks pixels outside the nucleus; pairs involving it are discarded
            qm = np.where(mask, q, levels).astype(np.uint8)
            glcm = graycomatrix(qm, distances=[1],
                                angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                                levels=levels + 1, symmetric=True, normed=False)
            counts = glcm[:levels, :levels].sum(axis=(2, 3)).astype(float)

        total = counts.sum()
        if total == 0:
            return float("nan")
        p = counts[counts > 0] / total
        entropy = float(-np.sum(p * np.log2(p)))
        return entropy if confidence >= 1.0 else (entropy, float(confidence))
    
    def num_nucleos(self):
        """
        Calculate the number of nuclei in the cell

        be aware of superposed nuclei 
        """
        return len(self.nuc_polygons)

    def num_nucleos_weighted(self):
        """
        Calculate the confidence-weighted number of nuclei in the cell (M6 weighted)

        M6_w = num_nucleos * confidence

        The patch-level segmentation confidence is shared by all the cells, so the weighted
        count is the "effective" number of nuclei: 2 nuclei with confidence 0.5 count as 1.0.
        It is a side value; num_nucleos() keeps the pure count (see the confidence option C).
        """
        return self.num_nucleos() * self.confidence


# --------------------------------------------------------------------------------------
# Standalone SlideInputData JSON contract validation & optional engine_pipeline bridge
# --------------------------------------------------------------------------------------
def _build_calibration_handshake_fields(calibration, mpp, patch_keys=None):
    """Build explicit WSI calibration handshake metadata for SlideInputData JSON."""
    unit = "um2" if (mpp and mpp > 0) else "px2"
    out = {
        "calibration_source": "external_wsi",
        "measurement_unit": unit,
        "rule_profile": "upstream_calibrated",
    }
    for attr_name, json_key in (
        ("a_ref", "reference_a_um2"),
        ("od_ref", "reference_od"),
        ("e_ref", "reference_entropy"),
    ):
        val = getattr(calibration, attr_name, None)
        if val is not None and np.isfinite(val) and float(val) > 0:
            out[json_key] = round(float(val), 4)

    ref_count = getattr(calibration, "n_ref_inliers", None)
    if ref_count is not None and int(ref_count) >= 0:
        out["reference_cells_count"] = int(ref_count)

    qc_flags = []
    seen = set()
    for flag in getattr(calibration, "qc_flags", []) or []:
        f_str = str(flag)
        if f_str not in seen:
            seen.add(f_str)
            qc_flags.append(f_str)

    patch_bgs = getattr(calibration, "patch_backgrounds", None) or {}
    if patch_keys is None:
        bg_iter = patch_bgs.values()
    else:
        bg_iter = [patch_bgs[k] for k in patch_keys if k in patch_bgs]
    for bg in bg_iter:
        for flag in getattr(bg, "qc_flags", []) or []:
            f_str = str(flag)
            if f_str not in seen:
                seen.add(f_str)
                qc_flags.append(f_str)

    out["calibration_qc_flags"] = qc_flags
    return out


def validate_slide_input_payload(payload):
    """Validate a SlideInputData JSON dict locally without requiring engine_pipeline.

    Returns a list of error strings (empty list means the payload conforms to the
    SlideInputData JSON contract produced by `Patch.to_json()` / `patches_to_json()`).
    """
    errors = []
    if not isinstance(payload, dict):
        return ["payload must be a dict"]

    def _is_finite_num(val):
        return isinstance(val, (int, float, np.number)) and not isinstance(val, bool) and math.isfinite(float(val))

    if not isinstance(payload.get("slide_id"), str) or not payload["slide_id"].strip():
        errors.append("slide_id must be a non-empty string")

    for int_key in ("squamous_cellularity_count", "transformation_zone_cells_count"):
        val = payload.get(int_key)
        if not isinstance(val, (int, np.integer)) or isinstance(val, bool) or int(val) < 0:
            errors.append(f"{int_key} must be a non-negative integer")

    obsc = payload.get("obscuration_percentage")
    if not _is_finite_num(obsc) or not (0.0 <= float(obsc) <= 100.0):
        errors.append("obscuration_percentage must be a finite number in [0, 100]")

    for list_key in ("cells", "clusters"):
        if not isinstance(payload.get(list_key), list):
            errors.append(f"{list_key} must be a list")

    # Optional WSI calibration handshake fields
    mpp_val = payload.get("microns_per_pixel")
    if mpp_val is not None and (not _is_finite_num(mpp_val) or float(mpp_val) <= 0):
        errors.append("microns_per_pixel must be > 0 when provided")

    unit_val = payload.get("measurement_unit")
    if unit_val is not None and unit_val not in ("um2", "px2"):
        errors.append("measurement_unit must be 'um2' or 'px2' when provided")

    for str_opt in ("rule_profile", "calibration_source"):
        s_val = payload.get(str_opt)
        if s_val is not None and (not isinstance(s_val, str) or not s_val.strip()):
            errors.append(f"{str_opt} must be a non-empty string when provided")

    for pos_opt in ("reference_a_um2", "reference_od", "reference_entropy"):
        p_val = payload.get(pos_opt)
        if p_val is not None and (not _is_finite_num(p_val) or float(p_val) <= 0):
            errors.append(f"{pos_opt} must be a finite number > 0 when provided")

    ref_cnt = payload.get("reference_cells_count")
    if ref_cnt is not None and (
        not isinstance(ref_cnt, (int, np.integer)) or isinstance(ref_cnt, bool) or int(ref_cnt) < 0
    ):
        errors.append("reference_cells_count must be an integer >= 0 when provided")

    qc_flags = payload.get("calibration_qc_flags")
    if qc_flags is not None and (
        not isinstance(qc_flags, list) or not all(isinstance(f, str) for f in qc_flags)
    ):
        errors.append("calibration_qc_flags must be a list of strings when provided")

    if errors:
        return errors

    for idx, cell in enumerate(payload["cells"]):
        prefix = f"cells[{idx}]"
        if not isinstance(cell, dict):
            errors.append(f"{prefix} must be a dict")
            continue
        for str_key in ("instance_id", "patch_id"):
            if not isinstance(cell.get(str_key), str) or not cell[str_key]:
                errors.append(f"{prefix}.{str_key} must be a non-empty string")
        bb = cell.get("bbox")
        if not isinstance(bb, dict) or not all(_is_finite_num(bb.get(k)) for k in ("ymin", "xmin", "ymax", "xmax")):
            errors.append(f"{prefix}.bbox must contain finite ymin, xmin, ymax, xmax")
        elif float(bb["ymin"]) > float(bb["ymax"]) or float(bb["xmin"]) > float(bb["xmax"]):
            errors.append(f"{prefix}.bbox has inverted bounds")
        if not _is_finite_num(cell.get("area_nuclear")) or float(cell["area_nuclear"]) <= 0:
            errors.append(f"{prefix}.area_nuclear must be > 0")
        ac = cell.get("area_cell")
        if ac is not None and (not _is_finite_num(ac) or float(ac) <= 0):
            errors.append(f"{prefix}.area_cell must be > 0 when provided")
        if not _is_finite_num(cell.get("solidity")) or not (0.0 < float(cell["solidity"]) <= 1.0001):
            errors.append(f"{prefix}.solidity must be in (0, 1]")
        if not _is_finite_num(cell.get("optical_density_mean")) or float(cell["optical_density_mean"]) < 0:
            errors.append(f"{prefix}.optical_density_mean must be >= 0")
        nn = cell.get("num_nuclei")
        if not isinstance(nn, (int, np.integer)) or isinstance(nn, bool) or int(nn) < 1:
            errors.append(f"{prefix}.num_nuclei must be an integer >= 1")
        for opt_num in (
            "chromatin_entropy",
            "cv_od",
            "nc_ratio",
            "ratio_area_normalized",
            "ratio_od_normalized",
            "ratio_entropy_normalized",
            "iod",
            "solidity_cell",
            "irregularity_contour",
        ):
            val = cell.get(opt_num)
            if val is not None and not _is_finite_num(val):
                errors.append(f"{prefix}.{opt_num} must be finite when provided")
        cv_val = cell.get("cv_od")
        if cv_val is not None and _is_finite_num(cv_val) and float(cv_val) < 0:
            errors.append(f"{prefix}.cv_od must be >= 0 when provided")

    for idx, cl in enumerate(payload["clusters"]):
        prefix = f"clusters[{idx}]"
        if not isinstance(cl, dict):
            errors.append(f"{prefix} must be a dict")
            continue
        for str_key in ("cluster_id", "patch_id"):
            if not isinstance(cl.get(str_key), str) or not cl[str_key]:
                errors.append(f"{prefix}.{str_key} must be a non-empty string")
        bb = cl.get("bbox")
        if not isinstance(bb, dict) or not all(_is_finite_num(bb.get(k)) for k in ("ymin", "xmin", "ymax", "xmax")):
            errors.append(f"{prefix}.bbox must contain finite ymin, xmin, ymax, xmax")
        nc = cl.get("num_cells")
        if nc is not None and (not isinstance(nc, (int, np.integer)) or isinstance(nc, bool) or int(nc) < 2):
            errors.append(f"{prefix}.num_cells must be an integer >= 2 when provided")

    return errors


def resolve_motor_xai_dir(engine_dir=None):
    """Resolve an optional external engine_pipeline / motor_xai directory.

    Search order:
      1. Explicit ``engine_dir`` argument
      2. Environment variables ``ENGINE_PIPELINE_DIR`` or ``MOTOR_XAI_DIR``
         (set to empty string ``""`` to disable auto-discovery / force standalone mode)
      3. Sibling ``../engine_pipeline`` directory
      4. Legacy nested ``./motor_xai`` directory

    Returns the resolved ``Path`` when ``engine/rules_engine.py`` exists, or ``None``.
    """
    candidates = []
    if engine_dir is not None:
        candidates.append(Path(engine_dir))
    else:
        for env_var in ("ENGINE_PIPELINE_DIR", "MOTOR_XAI_DIR"):
            val = os.environ.get(env_var)
            if val is not None:
                if val.strip() == "":
                    return None
                candidates.append(Path(val))
        here = Path(__file__).resolve().parent
        candidates.append(here.parent / "engine_pipeline")
        candidates.append(here / "motor_xai")

    for cand in candidates:
        resolved = cand.expanduser().resolve()
        if (resolved / "engine" / "rules_engine.py").is_file():
            return resolved
    return None


MOTOR_XAI_DIR = resolve_motor_xai_dir() or (Path(__file__).resolve().parent.parent / "engine_pipeline")


def get_motor_xai_engine(config_path=None, engine_dir=None):
    """Load and return BethesdaDeterministicRuleEngine from an optional engine_pipeline checkout."""
    resolved_dir = resolve_motor_xai_dir(engine_dir=engine_dir)
    if resolved_dir is None:
        raise FileNotFoundError(
            "O módulo opcional 'engine_pipeline' (motor_xai) não foi encontrado. "
            "segmentation_pipeline funciona de forma independente gerando JSONs via Patch.to_json() / "
            "patches_to_json(). Para executar o motor de regras diretamente, defina a variável de "
            "ambiente ENGINE_PIPELINE_DIR ou passe engine_dir='/caminho/para/engine_pipeline'."
        )
    if str(resolved_dir) not in sys.path:
        sys.path.insert(0, str(resolved_dir))
    from engine.rules_engine import BethesdaDeterministicRuleEngine

    if config_path is None:
        config_path = resolved_dir / "config" / "thresholds.yaml"
    return BethesdaDeterministicRuleEngine(config_path)


def run_motor_xai(slide_input, config_path=None, save_report_json=None, indent=2, engine_dir=None):
    """Run external engine_pipeline's BethesdaDeterministicRuleEngine on a SlideInputData dict or JSON file.

    Args:
        slide_input: dict (from Patch.to_json or patches_to_json) or path to a JSON file
        config_path: path to thresholds.yaml (defaults to <engine_pipeline>/config/thresholds.yaml)
        save_report_json: optional path to write the canonical BethesdaDiagnosticReport JSON
        indent: JSON indentation when saving
        engine_dir: optional path to the external engine_pipeline directory

    Returns:
        BethesdaDiagnosticReport instance
    """
    if isinstance(slide_input, (str, Path)):
        slide_input = json.loads(Path(slide_input).read_text(encoding="utf-8"))

    engine = get_motor_xai_engine(config_path=config_path, engine_dir=engine_dir)
    report = engine.evaluate_slide(slide_input)

    if save_report_json is not None:
        report_dict = report.model_dump() if hasattr(report, "model_dump") else report.dict()
        out = Path(save_report_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report_dict, indent=indent, ensure_ascii=False), encoding="utf-8")

    return report


def patches_to_json(
    patches,
    save_path=None,
    slide_id="WSI_SLIDE_01",
    squamous_cellularity_count=5000,
    obscuration_percentage=None,
    transformation_zone_cells_count=10,
    specimen_type=None,
    detected_organisms=None,
    reactive_changes=None,
    indent=2,
    calibration=None,
    calibrate=False,
    calibrator_kwargs=None,
    **slide_kwargs,
):
    """Combine multiple Patch objects from a slide into a single motor_xai SlideInputData JSON.

    Args:
        patches: sequence of `Patch` objects belonging to the same slide
        save_path: optional path to save the combined JSON
        slide_id: slide identifier
        calibration: optional pre-fitted `SlideCalibration` instance (opt-in)
        calibrate: if True and `calibration` is None, automatically runs Pass-1 WSI calibration
            via `SlideCalibrator(**(calibrator_kwargs or {})).fit(patches, slide_id=slide_id)`
            before serializing each patch in Pass 2 (default False = legacy per-patch behavior)
        calibrator_kwargs: optional kwargs forwarded to `SlideCalibrator` when `calibrate=True`
    """
    patches_list = list(patches)
    if calibration is None and calibrate and patches_list:
        from calibration import SlideCalibrator

        cal_kw = dict(calibrator_kwargs or {})
        if specimen_type is not None:
            cal_kw.setdefault("specimen_type", specimen_type)
        calibration = SlideCalibrator(**cal_kw).fit(patches_list, slide_id=slide_id)

    all_cells = []
    all_clusters = []
    obsc_vals = []
    has_diathesis = False

    for idx, pt in enumerate(patches_list, start=1):
        pid = Path(pt.image_path).stem or f"patch_{idx:02d}"
        p_json = pt.to_json(
            patch_id=pid,
            slide_id=slide_id,
            specimen_type=specimen_type,
            calibration=calibration,
        )
        all_cells.extend(p_json["cells"])
        all_clusters.extend(p_json["clusters"])
        obsc_vals.append(p_json["obscuration_percentage"])
        has_diathesis = has_diathesis or bool(p_json.get("has_tumor_diathesis", False))

    if obscuration_percentage is None:
        obscuration_percentage = round(float(np.mean(obsc_vals)), 2) if obsc_vals else 0.0

    payload = {
        "slide_id": str(slide_id),
        "specimen_type": specimen_type,
        "squamous_cellularity_count": int(squamous_cellularity_count),
        "obscuration_percentage": float(obscuration_percentage),
        "transformation_zone_cells_count": int(transformation_zone_cells_count),
        "has_tumor_diathesis": has_diathesis,
        "detected_organisms": list(detected_organisms) if detected_organisms else [],
        "reactive_changes": list(reactive_changes) if reactive_changes else [],
        "cells": all_cells,
        "clusters": all_clusters,
    }
    if calibration is not None:
        mpp_val = patches_list[0].mpp if patches_list else 0
        if mpp_val and mpp_val > 0:
            payload["microns_per_pixel"] = float(mpp_val)
        payload.update(_build_calibration_handshake_fields(calibration=calibration, mpp=mpp_val))
    payload.update(slide_kwargs)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=indent, ensure_ascii=False), encoding="utf-8")

    return payload

   

