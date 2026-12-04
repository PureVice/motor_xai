"""Neurosymbolic layer on top of extract.py.

Pipeline (CONTEXT.md, section 6), steps 3-7:

    Patch.collect            -> primitives M1..M8 and derived D1..D8, D10 (per cell/nucleus)
    Patch.estimate_reference -> P2 (A_ref, OD_ref, E_ref)
    fuzzy_degrees            -> D9 (sigmoid membership degrees -> predicates)
    patch_aggregation        -> P1..P10
    symbolic_reasoning       -> R1..R7 + traceable explanation payload

Use `analyze_patch(patch, i0)` to run everything. All thresholds live in DEFAULT_CONFIG and can
be overridden (or loaded from a JSON calibration file with `load_calibration`).
"""
import copy
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from sklearn.cluster import DBSCAN

# --------------------------------------------------------------------------------------
# Configuration (initial values, to be calibrated, e.g. on the CRIC Cervix database)
# --------------------------------------------------------------------------------------
DEFAULT_CONFIG = {
    # D9: mu(x) = 1 / (1 + exp(-(x - t) / s)); a negative s gives a decreasing membership
    "predicates": {
        "a_rel_enlarged":    {"var": "a_rel", "t": 2.5,  "s": 0.15},   # D1
        "a_rel_large":       {"var": "a_rel", "t": 3.0,  "s": 0.15},   # D1
        "nc_raised":         {"var": "nc",    "t": 0.10, "s": 0.03},   # D2
        "nc_marked":         {"var": "nc",    "t": 0.50, "s": 0.08},   # D2
        "hyperchromatic":    {"var": "h_rel", "t": 1.30, "s": 0.10},   # D3
        "irregular_contour": {"var": "ic",    "t": 0.08, "s": 0.02},   # D4
        "coarse_chromatin":  {"var": "e_rel", "t": 1.10, "s": 0.04},   # D5
        "halo":              {"var": "halo",  "t": 0.90, "s": -0.05},  # D7
    },
    "activation": 0.5,          # a predicate/rule is "active" when its degree >= activation
    # P5 / P7
    "eps_um": 30.0,             # DBSCAN radius between nuclear centroids (um)
    "eps_px_fallback": 60.0,    # same, in pixels, when mpp == 0
    "min_samples": 2,
    "hcg_n_min": 3,             # minimum cells of a hyperchromatic clustered group
    "hcg_h_rel": 1.30,          # median H_rel of the group above this value
    # P9 (dirty background): OD and local texture thresholds
    "dirty_od": 0.12,
    "dirty_texture": 6.0,
    "dirty_window": 7,
    # P10 quality
    "low_solidity": 0.85,
    "sharpness_ref": 50.0,      # Laplacian variance mapped to sharpness 1.0
    "min_quality": 0.5,         # R7: below this the patch is inconclusive
    # patch-level rules
    "r5_overlap": 0.05,         # P6 needed for R5
    "r6_dirty": 0.15,           # P9 needed for R6
}


def load_calibration(path, base=None):
    """Load a JSON calibration file and merge it over the defaults (or `base`).

    Dicts are merged recursively, so the file only needs the values to override, e.g.
    {"predicates": {"nc_marked": {"t": 0.6}}, "min_quality": 0.6}.
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG if base is None else base)

    def merge(dst, src):
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                merge(dst[k], v)
            else:
                dst[k] = v
    merge(cfg, json.loads(Path(path).read_text()))
    return cfg


def save_calibration(path, config=None):
    """Write a calibration (default: DEFAULT_CONFIG) as JSON, as a template to edit."""
    Path(path).write_text(json.dumps(DEFAULT_CONFIG if config is None else config, indent=2))


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def estimate_i0(patch, percentile=99):
    """Heuristic background intensity (channel 0) of a patch. Prefer the real value from the slide."""
    return float(np.percentile(patch.patch[:, :, 0], percentile))


def _num(x):
    """float(x) or nan (for None / non-numeric)."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _median(vals):
    vals = np.array([v for v in vals if np.isfinite(v)], dtype=float)
    return float(np.median(vals)) if len(vals) else float("nan")


def sigmoid(x, t, s):
    """D9 membership degree mu(x) = 1 / (1 + exp(-(x - t) / s)); nan if x is nan."""
    if x is None or not np.isfinite(x):
        return float("nan")
    z = np.clip(-(x - t) / s, -50.0, 50.0)
    return float(1.0 / (1.0 + np.exp(z)))


def to_jsonable(obj):
    """Recursively convert numpy types / nan to plain JSON-friendly Python objects."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------------------
# Units: one record per nucleus, joined with the data of its cytoplasm
# --------------------------------------------------------------------------------------
def build_units(cyto_rows, nuc_rows):
    """Merge each nucleus row with its cytoplasm row (the unit evaluated by the rules).

    Cytoplasm-dependent variables (N/C, halo, cell size/shape) are only kept when the cell is
    high confidence (regra 4); otherwise they become nan and no rule can use them.
    """
    cytos = {r["id"]: r for r in cyto_rows}
    units = []
    for r in nuc_rows:
        c = cytos.get(r["cell"])
        reliable = bool(c is not None and c["high_conf"])
        units.append({
            "nuc_id": r["id"], "cell_id": r["cell"],
            "centroid": np.asarray(r["centroid"], dtype=float),
            "area": r["area"],
            "a_rel": _num(r.get("a_rel")),
            "h_rel": _num(r.get("h_rel")),
            "ic": _num(r.get("irregularity")),
            "e_rel": _num(r.get("e_rel")),
            "od": _num(r.get("od")),
            "nc": _num(c["nc"]) if reliable else float("nan"),
            "halo": _num(r.get("halo")) if reliable else float("nan"),
            "cell_irregularity": _num(c["irregularity"]) if reliable else float("nan"),
            "cell_area": _num(c["area"]) if reliable else float("nan"),
            "n_nuc": c["n_nuc"] if c is not None else 1,
            "maturity": c["maturity"] if c is not None else "indefinido",
            "reliable": reliable,
            "high_conf": bool(r["high_conf"]),
        })
    return units


# --------------------------------------------------------------------------------------
# D9: fuzzy predicates
# --------------------------------------------------------------------------------------
def fuzzy_degrees(unit, config):
    """Membership degrees of one unit for every predicate (D9).

    Continuous predicates use the sigmoid of the calibration. Cell maturity (D6, categorical)
    gives the crisp predicates `cell_mature` (intermediate/superficial) and `cell_small`
    (parabasal/basal); both are 0 when the maturity is undefined or the cell is unreliable.
    A degree is nan when its variable is unavailable (no reference, no i0, low confidence).
    """
    deg = {}
    for name, p in config["predicates"].items():
        deg[name] = sigmoid(unit[p["var"]], p["t"], p["s"])
    mature = unit["maturity"] in ("intermediaria", "superficial")
    small = unit["maturity"] in ("parabasal", "basal")
    ok = unit["reliable"]
    deg["cell_mature"] = (1.0 if mature else 0.0) if ok else float("nan")
    deg["cell_small"] = (1.0 if small else 0.0) if ok else float("nan")
    return deg


# --------------------------------------------------------------------------------------
# P1..P10: patch aggregation
# --------------------------------------------------------------------------------------
def _eps_px(patch, config):
    return config["eps_um"] / patch.mpp if patch.mpp else config["eps_px_fallback"]


def _clusters(patch, units, config):
    """P5: DBSCAN over nuclear centroids. Returns labels (-1 = isolated) aligned with units."""
    if not units:
        return np.array([], dtype=int)
    pts = np.array([u["centroid"] for u in units])
    return DBSCAN(eps=_eps_px(patch, config), min_samples=config["min_samples"]).fit_predict(pts)


def _all_nuc_props(cells, orphans):
    """Nuclear regionprops/masks in the same order as nuc_rows (cell by cell, then orphans)."""
    props, masks = [], []
    for cel in list(cells) + ([orphans] if orphans is not None else []):
        props += cel.nuc_props
        masks += cel.nuc_masks
    return props, masks


def _nuclear_overlap(masks):
    """P6: sum of pairwise nuclear intersections / sum of nuclear areas."""
    if not masks:
        return 0.0
    count = np.zeros(masks[0].shape, dtype=np.int32)
    for m in masks:
        count += m
    total = float(sum(m.sum() for m in masks))
    inter = float((count * (count - 1) // 2).sum())  # pairs per pixel
    return inter / total if total else 0.0


def _dirty_background(patch, cells, orphans, i0, config):
    """P9: fraction of non-cellular pixels with high OD and granular texture."""
    if i0 is None:
        return float("nan")
    occupied = np.zeros((patch.height, patch.width), dtype=bool)
    for cel in list(cells) + ([orphans] if orphans is not None else []):
        if cel.cell_mask is not None:
            occupied |= cel.cell_mask
        for m in cel.nuc_masks:
            occupied |= m
    bg = ~occupied
    if not bg.any():
        return float("nan")
    gray = patch.patch[:, :, 0].astype(float)
    od = -np.log10(np.clip(gray, 1.0, None) / i0)
    w = config["dirty_window"]
    local_std = np.sqrt(np.clip(ndi.uniform_filter(gray ** 2, w) - ndi.uniform_filter(gray, w) ** 2, 0, None))
    dirty = (od >= config["dirty_od"]) & (local_std >= config["dirty_texture"]) & bg
    return float(dirty.sum() / bg.sum())


def _quality(patch, cyto_rows, config):
    """P10: composite quality in [0, 1] from clumps, low cell solidity, confidence, sharpness."""
    n = len(cyto_rows)
    overlaps = patch._overlap_fractions([r["poly"] for r in cyto_rows]) if n else []
    clump = float(np.mean([o >= patch.QUALITY_DEFAULTS["overlap"] for o in overlaps])) if n else 1.0
    low_sol = float(np.mean([r["solidity"] < config["low_solidity"] for r in cyto_rows])) if n else 1.0
    gray = patch.patch.astype(float).mean(axis=2)
    sharp_var = float(ndi.laplace(gray).var())
    sharp = min(1.0, sharp_var / config["sharpness_ref"])
    score = float(np.mean([1 - clump, 1 - low_sol, patch.confidence, sharp])) if n else 0.0
    return {"score": score, "clump_fraction": clump, "low_solidity_fraction": low_sol,
            "mean_confidence": float(patch.confidence), "sharpness_var": sharp_var,
            "sharpness": sharp}


def patch_aggregation(patch, cells, orphans, cyto_rows, units, degrees, labels, i0, config):
    """Compute P1..P10 (P2 is added by analyze_patch). `labels` are the P5 cluster labels."""
    act = config["activation"]
    props, masks = _all_nuc_props(cells, orphans)
    areas = np.array([u["area"] for u in units], dtype=float)
    P = {}

    # P1 density (cells / mm2); needs mpp
    area_mm2 = patch.width * patch.height * patch.mpp ** 2 / 1e6 if patch.mpp else float("nan")
    P["P1"] = {"n_cells": len(cyto_rows), "patch_area_mm2": area_mm2,
               "density_per_mm2": len(cyto_rows) / area_mm2 if patch.mpp else float("nan")}

    # P3 anisonucleosis
    if len(areas):
        p10, p90 = np.percentile(areas, [10, 90])
        P["P3"] = {"cv_area": float(areas.std() / areas.mean()) if areas.mean() else float("nan"),
                   "p90_p10": float(p90 / p10) if p10 > 0 else float("nan")}
    else:
        P["P3"] = {"cv_area": float("nan"), "p90_p10": float("nan")}

    # P4 fraction of nuclei that activate each predicate
    P["P4"] = {}
    for name in config["predicates"].keys() | {"cell_mature", "cell_small"}:
        vals = np.array([d[name] for d in degrees], dtype=float)
        valid = np.isfinite(vals)
        P["P4"][name] = {"fraction": float((vals[valid] >= act).mean()) if valid.any() else float("nan"),
                         "n_valid": int(valid.sum())}

    # P5 clustering
    clusters = {}
    for lab in sorted(set(labels.tolist()) - {-1}):
        idx = np.flatnonzero(labels == lab)
        clusters[f"K{lab + 1}"] = [units[i]["nuc_id"] for i in idx]
    biggest = max((len(v) for v in clusters.values()), default=0)
    P["P5"] = {"n_clusters": len(clusters), "largest_cluster": biggest,
               "clustered_fraction": float((labels >= 0).mean()) if len(labels) else 0.0,
               "clusters": clusters}

    # P6 nuclear overlap
    P["P6"] = {"overlap": _nuclear_overlap(masks)}

    # P7 hyperchromatic clustered groups (HCG)
    hcg = []
    for cid, members in clusters.items():
        idx = [i for i, u in enumerate(units) if u["nuc_id"] in set(members)]
        h_med = _median([units[i]["h_rel"] for i in idx])
        if len(idx) >= config["hcg_n_min"] and np.isfinite(h_med) and h_med >= config["hcg_h_rel"]:
            g_areas = np.array([units[i]["area"] for i in idx], dtype=float)
            hcg.append({"cluster": cid, "n": len(idx), "nuc_ids": members, "median_h_rel": h_med,
                        "median_nc": _median([units[i]["nc"] for i in idx]),
                        "cv_area": float(g_areas.std() / g_areas.mean()) if g_areas.mean() else float("nan")})
    P["P7"] = {"count": len(hcg), "groups": hcg}

    # P8 glandular architecture (optional): orientation coherence + cluster aspect ratio
    if props:
        theta = np.array([p.orientation for p in props])
        coherence = float(np.abs(np.mean(np.exp(2j * theta))))
    else:
        coherence = float("nan")
    aspect = float("nan")
    if clusters:
        big = max(clusters.values(), key=len)
        pts = np.array([u["centroid"] for u in units if u["nuc_id"] in set(big)])
        if len(pts) >= 3:
            ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))
            aspect = float(np.sqrt(ev[1] / ev[0])) if ev[0] > 0 else float("inf")
    P["P8"] = {"orientation_coherence": coherence, "largest_cluster_aspect": aspect}

    # P9 dirty background / diathesis
    P["P9"] = {"dirty_fraction": _dirty_background(patch, cells, orphans, i0, config)}

    # P10 quality
    P["P10"] = _quality(patch, cyto_rows, config)
    return P


# --------------------------------------------------------------------------------------
# R1..R7: symbolic reasoning
# --------------------------------------------------------------------------------------
HYPOTHESES = {
    "R1": ("Compatível com ASC-US", "Aumento nuclear discreto sem outras alterações marcantes."),
    "R2": ("Compatível com LSIL", "Núcleo grande em célula madura."),
    "R3": ("Compatível com HSIL",
           "Núcleo ocupando a maior parte de uma célula pequena com atipia marcada."),
    "R4": ("Compatível com ASC-H", "Sugere HSIL sem evidência nuclear completa."),
    "R5": ("Patch de Alto Grau",
           "Grupo hipercromático aglomerado com células compatíveis com HSIL; revisão prioritária."),
    "R6": ("Suspeita de Invasão",
           "Revisão prioritária (diátese associada a células de alto grau)."),
    "R7": ("Inconclusivo",
           "Patch descartado/inconclusivo por segmentação duvidosa ou artefato."),
}
# severity order used to summarise the patch (highest first)
SEVERITY = ["R6", "R5", "R3", "R4", "R2", "R1"]


def _cell_rules(unit, deg, config):
    """Evaluate R1..R4 on one unit. Returns {rule: {degree, conditions, missing, support}}.

    Conditions are combined with min (fuzzy AND); NOT is 1 - degree. A condition on an
    unavailable (nan) variable cannot be confirmed: it counts as 0 and is listed in `missing`.
    """
    def pos(name):
        return deg[name]

    def neg(name):
        return 1.0 - deg[name] if np.isfinite(deg[name]) else float("nan")

    def evaluate(conds):
        values, missing = {}, []
        for label, v in conds:
            values[label] = v
            if not np.isfinite(v):
                missing.append(label)
        degree = min((0.0 if not np.isfinite(v) else v) for v in values.values())
        return {"degree": float(degree), "conditions": values, "missing": missing}

    out = {}
    out["R1"] = evaluate([("a_rel_enlarged", pos("a_rel_enlarged")), ("NOT a_rel_large", neg("a_rel_large")),
                          ("nc_raised", pos("nc_raised")), ("NOT nc_marked", neg("nc_marked")),
                          ("NOT hyperchromatic", neg("hyperchromatic")),
                          ("NOT irregular_contour", neg("irregular_contour"))])
    out["R2"] = evaluate([("a_rel_large", pos("a_rel_large")), ("cell_mature", pos("cell_mature")),
                          ("NOT nc_marked", neg("nc_marked"))])
    out["R2"]["support"] = {"halo": deg["halo"], "multinucleated": float(unit["n_nuc"] > 1)}
    r3 = [("nc_marked", pos("nc_marked")), ("cell_small", pos("cell_small")),
          ("irregular_contour", pos("irregular_contour")), ("hyperchromatic", pos("hyperchromatic"))]
    # coarse chromatin (D5) is required only when a chromatin reference exists
    skipped = []
    if np.isfinite(deg["coarse_chromatin"]):
        r3.append(("coarse_chromatin", pos("coarse_chromatin")))
    else:
        skipped.append("coarse_chromatin")
    out["R3"] = evaluate(r3)
    out["R3"]["skipped"] = skipped
    out["R4"] = evaluate([("nc_marked", pos("nc_marked")), ("NOT R3", 1.0 - out["R3"]["degree"])])
    return out


def symbolic_reasoning(patch, units, degrees, labels, P, config):
    """Evaluate R1..R7 and build the explanation payload.

    Returns a dict with: status, hypotheses (fired rules, each with the predicates, the exact
    measured values and the ids of the cells/clusters that fired it), suppressed (rules fired
    but overridden by R7) and units (the full trace cell -> measures -> predicates -> rules).
    """
    act = config["activation"]
    unit_trace, fired = [], {r: [] for r in HYPOTHESES}

    for u, d in zip(units, degrees):
        rules = _cell_rules(u, d, config)
        active = [r for r, v in rules.items() if v["degree"] >= act]
        unit_trace.append({
            "nuc_id": u["nuc_id"], "cell_id": u["cell_id"], "high_conf": u["reliable"],
            "measures": {k: u[k] for k in ("a_rel", "nc", "h_rel", "ic", "e_rel", "halo", "maturity", "n_nuc")},
            "predicates": d, "rules": rules, "active_rules": active})
        for r in active:
            fired[r].append(u["nuc_id"])

    def entry(rule, **extra):
        return {"rule": rule, "hypothesis": HYPOTHESES[rule][0], "explanation": HYPOTHESES[rule][1], **extra}

    hyps = []
    for r in ("R1", "R2", "R3", "R4"):
        if not fired[r]:
            continue
        traces = [t for t in unit_trace if t["nuc_id"] in fired[r]]
        hyps.append(entry(
            r, nuc_ids=fired[r], cell_ids=sorted({t["cell_id"] for t in traces if t["cell_id"] != "-"}),
            degree={t["nuc_id"]: t["rules"][r]["degree"] for t in traces},
            predicates={t["nuc_id"]: t["rules"][r]["conditions"] for t in traces},
            values={t["nuc_id"]: t["measures"] for t in traces},
            support={t["nuc_id"]: t["rules"][r].get("support") for t in traces if "support" in t["rules"][r]}))

    # R5: HCG containing R3 cells and high nuclear overlap
    r3_ids = set(fired["R3"])
    r5_groups = [g for g in P["P7"]["groups"] if r3_ids & set(g["nuc_ids"])]
    if r5_groups and P["P6"]["overlap"] >= config["r5_overlap"]:
        hyps.append(entry("R5", clusters=[g["cluster"] for g in r5_groups],
                          nuc_ids=sorted(r3_ids & {n for g in r5_groups for n in g["nuc_ids"]}),
                          values={"P6_overlap": P["P6"]["overlap"], "groups": r5_groups}))

    # R6: R3 + dirty background + isolated high-grade cells
    isolated = [u["nuc_id"] for u, lab in zip(units, labels) if lab == -1 and u["nuc_id"] in r3_ids]
    dirty = P["P9"]["dirty_fraction"]
    if r3_ids and isolated and np.isfinite(dirty) and dirty >= config["r6_dirty"]:
        hyps.append(entry("R6", nuc_ids=isolated, values={"P9_dirty_fraction": dirty,
                                                          "n_high_grade": len(r3_ids)}))

    # R7: low quality -> inconclusive, overrides the others
    q = P["P10"]
    if q["score"] < config["min_quality"] or not patch.is_high_confidence():
        r7 = entry("R7", values={"P10": q, "min_quality": config["min_quality"],
                                 "patch_confidence": patch.confidence})
        return {"status": "inconclusivo", "hypotheses": [r7], "suppressed": hyps, "units": unit_trace}

    order = {r: i for i, r in enumerate(SEVERITY)}
    hyps.sort(key=lambda h: order[h["rule"]])
    status = HYPOTHESES[hyps[0]["rule"]][0] if hyps else "Sem alteração sugestiva"
    return {"status": status, "hypotheses": hyps, "suppressed": [], "units": unit_trace}


# --------------------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------------------
def analyze_patch(patch, i0=None, config=None):
    """Run reference estimation, fuzzy predicates, patch aggregation and symbolic reasoning.

    Args:
        patch: extract.Patch
        i0: background intensity (clean slide). Without it OD-based quantities (D3, D7, P9, OD_ref)
            are unavailable and the rules that depend on them cannot fire.
        config: calibration dict (default DEFAULT_CONFIG; see load_calibration).

    Returns:
        dict with reference (P2), patch (P1..P10), reasoning (status/hypotheses/units), rows
        (cyto_rows, nuc_rows) and the config used. Pass it through `to_jsonable` to serialize.
    """
    config = DEFAULT_CONFIG if config is None else config

    # step 4: reference from a first pass, then a second pass that uses it for D1, D3, D5
    _, _, _, first_rows = patch.collect(i0)
    ref = patch.estimate_reference(i0, nuc_rows=first_rows)
    cells, orphans, cyto_rows, nuc_rows = patch.collect(i0, a_ref=ref["a_ref"], od_ref=ref["od_ref"],
                                                       e_ref=ref["e_ref"])

    # step 5: derived + fuzzy
    units = build_units(cyto_rows, nuc_rows)
    degrees = [fuzzy_degrees(u, config) for u in units]

    # step 6: patch aggregation
    labels = _clusters(patch, units, config)
    P = patch_aggregation(patch, cells, orphans, cyto_rows, units, degrees, labels, i0, config)
    P["P2"] = ref

    # step 7: symbolic reasoning
    reasoning = symbolic_reasoning(patch, units, degrees, labels, P, config)
    return {"reference": ref, "patch": P, "reasoning": reasoning,
            "cyto_rows": cyto_rows, "nuc_rows": nuc_rows, "config": config}


def explain(result):
    """Short human-readable summary of the result of analyze_patch."""
    r = result["reasoning"]
    lines = [f"Resultado do patch: {r['status']}"]
    for h in r["hypotheses"]:
        where = h.get("nuc_ids") or h.get("clusters") or []
        lines.append(f"- {h['rule']} {h['hypothesis']}: {h['explanation']} [{', '.join(map(str, where))}]")
    for h in r["suppressed"]:
        lines.append(f"- (suprimida por R7) {h['rule']} {h['hypothesis']}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    import extract as ex

    ap = argparse.ArgumentParser(description="Análise neurossimbólica de um patch")
    ap.add_argument("image")
    ap.add_argument("label")
    ap.add_argument("--mpp", type=float, default=0)
    ap.add_argument("--i0", type=float, default=None, help="intensidade do fundo (padrão: estimada)")
    ap.add_argument("--calibration", default=None, help="JSON de calibração")
    ap.add_argument("--out", default=None, help="salva o resultado em JSON")
    a = ap.parse_args()

    pt = ex.Patch(a.image, a.label, (0, 0), mpp=a.mpp)
    cfg = load_calibration(a.calibration) if a.calibration else None
    res = analyze_patch(pt, a.i0 if a.i0 is not None else estimate_i0(pt), cfg)
    print(explain(res))
    if a.out:
        slim = {k: res[k] for k in ("reference", "patch", "reasoning")}
        Path(a.out).write_text(json.dumps(to_jsonable(slim), indent=2, ensure_ascii=False))
