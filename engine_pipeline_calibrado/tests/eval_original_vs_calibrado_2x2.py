"""Benchmark 2x2: Motor Original (`engine_pipeline/`) vs. Motor Calibrado (`engine_pipeline_calibrado/`)
com e sem Calibração WSI (`calibration.py` via 10-fold CV sem vazamento) nas 400 lâminas / 3.224 células CRIC,
incluindo cortes clínicos, Macro-3A, testes pareados (bootstrap por slide_id) e invariância Cross-Lab.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ORIG_DIR = REPO_ROOT / "engine_pipeline"
CALIB_DIR = REPO_ROOT / "engine_pipeline_calibrado"

CANONICAL_6 = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
ORD = {c: i for i, c in enumerate(CANONICAL_6)}
MACRO_3A = ["Baixa", "Media", "Alta"]
MAP_3A = {
    "NILM": "Baixa",
    "ASC-US": "Media",
    "LSIL": "Media",
    "ASC-H": "Alta",
    "HSIL": "Alta",
    "CEC": "Alta",
}


def load_engine_from_dir(engine_dir: Path):
    """Carrega BethesdaDeterministicRuleEngine e schemas de forma isolada a partir de `engine_dir`."""
    # Limpa módulos cacheados para garantir isolamento total entre original e clonado
    for mod_name in list(sys.modules.keys()):
        if mod_name == "engine" or mod_name.startswith("engine.") or mod_name == "schemas" or mod_name.startswith("schemas.") or mod_name == "mappings" or mod_name.startswith("mappings."):
            del sys.modules[mod_name]

    # Garante que engine_dir esteja no topo do sys.path
    for p in (str(ORIG_DIR), str(CALIB_DIR)):
        while p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(engine_dir))

    rules_mod = importlib.import_module("engine.rules_engine")
    models_mod = importlib.import_module("schemas.models")
    return (
        rules_mod.BethesdaDeterministicRuleEngine(),
        models_mod.BoundingBox,
        models_mod.CellInstance,
        models_mod.SlideInputData,
    )


def load_joined_cric() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    cells = pd.read_csv(ORIG_DIR / "tests/cric_csv_evaluation/results/cric_filtered_morphometry_cells.csv")
    slides = pd.read_csv(ORIG_DIR / "tests/cric_csv_evaluation/results/cric_400_slides_summary.csv")
    nuc = pd.read_csv(REPO_ROOT / "segmentation_pipeline/resultados_testes/completo_mpp0228/nucleos.csv")
    imgs = pd.read_csv(REPO_ROOT / "segmentation_pipeline/resultados_testes/completo_mpp0228/imagens.csv")

    imgs["slide_id"] = imgs["image"].str.replace(".png", "", regex=False)
    dirty_map = dict(zip(imgs["slide_id"], imgs["dirty_fraction"].fillna(0.0) * 100.0))

    nuc["image_stem"] = nuc["image"].str.replace(".png", "", regex=False)
    nuc_orph_seq = nuc[nuc["is_orphan"]].groupby("image_stem").cumcount() + 1
    nuc["join_key"] = nuc["cell_id_patch"]
    nuc.loc[nuc["is_orphan"], "join_key"] = "ORPHAN_N" + nuc_orph_seq.astype(str)
    cells["join_key"] = cells["instance_id"].apply(
        lambda s: "ORPHAN_" + s.split("_ORPHAN_")[-1] if "_ORPHAN_" in s else s.split("_")[-1]
    )

    nuc_agg = nuc.groupby(["image_stem", "join_key"], as_index=False).agg(
        {
            "nuc_area": "sum",
            "cel_area": "first",
            "nuc_solidity": "mean",
            "nuc_irregularity": "mean",
            "nuc_circularity": "mean",
            "axis_ratio": "max",
            "od": "max",
            "cv_od": "max",
            "iod": "sum",
            "entropy": "max",
            "cel_solidity": "first",
            "cel_irregularity": "first",
            "maturity": "first",
            "is_orphan": "first",
        }
    )
    df = cells.merge(nuc_agg, left_on=["slide_id", "join_key"], right_on=["image_stem", "join_key"], how="left")
    assert int(df["nuc_area"].isna().sum()) == 0, "Join 1-para-1 incompleto!"
    return df, slides, dirty_map


def compute_oof_wsi_references(df: pd.DataFrame, slides: pd.DataFrame) -> Dict[str, Tuple[float, float, float, int]]:
    """Calcula referências WSI puras de intermediárias via 10-fold CV + Empirical Bayes (sem leakage),
    reproduzindo fielmente o critério fisiológico de `calibration.py` (`18..68 um2`, `solidity >= 0.92`).
    """
    summaries: Dict[str, List[Dict[str, float]]] = {}
    for sid, grp in df.groupby("slide_id", sort=False):
        cands = []
        for _, r in grp.iterrows():
            if bool(r["is_orphan"]) or int(r["num_nuclei"]) != 1:
                continue
            if str(r["maturity"]) == "intermediaria" and float(r["nuc_solidity"]) >= 0.92:
                a_um2 = float(r["nuc_area"])
                if 18.0 <= a_um2 <= 68.0:
                    cands.append({"area_um2": a_um2, "od": float(r["od"]), "entropy": float(r["entropy"])})
        summaries[str(sid)] = cands

    gt_map = dict(zip(slides["slide_id"], slides["cric_gt_max_class"]))
    sids = slides["slide_id"].tolist()
    gts = [gt_map[s] for s in sids]

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    fold_ref: Dict[str, Tuple[float, float, float, int]] = {}
    for tr_idx, va_idx in skf.split(sids, gts):
        tr_c = [c for i in tr_idx for c in summaries[sids[i]]]
        va_c = [c for i in va_idx for c in summaries[sids[i]]]
        n = len(va_c)
        w = n / (n + 10.0)
        a_ref = float(np.exp(w * np.log(np.median([c["area_um2"] for c in va_c])) + (1 - w) * np.log(np.median([c["area_um2"] for c in tr_c]))))
        od_ref = float(np.exp(w * np.log(np.median([c["od"] for c in va_c])) + (1 - w) * np.log(np.median([c["od"] for c in tr_c]))))
        e_ref = float(np.exp(w * np.log(np.median([c["entropy"] for c in va_c])) + (1 - w) * np.log(np.median([c["entropy"] for c in tr_c]))))
        for i in va_idx:
            fold_ref[sids[i]] = (a_ref, od_ref, e_ref, n)
    return fold_ref


def run_config(
    engine_dir: Path,
    df: pd.DataFrame,
    slides: pd.DataFrame,
    dirty_map: Dict[str, float],
    fold_ref: Dict[str, Tuple[float, float, float, int]],
    use_wsi_cal: bool,
    area_scale: float = 1.0,
    od_scale: float = 1.0,
) -> Dict[str, Any]:
    eng, BoundingBox, CellInstance, SlideInputData = load_engine_from_dir(engine_dir)
    gt_map = dict(zip(slides["slide_id"], slides["cric_gt_max_class"]))
    cell_gt_map = dict(zip(df["instance_id"].astype(str), df["cric_canonical_class"].astype(str)))

    s_true, s_pred, s_ids = [], [], []
    c_true, c_pred, c_sids = [], [], []

    for sid, grp in df.groupby("slide_id", sort=False):
        sid = str(sid)
        c_list = []
        for _, r in grp.iterrows():
            orph = bool(r["is_orphan"])
            an = float(r["nuc_area"]) * area_scale
            ac = None if orph else float(r["cel_area"]) * area_scale
            nc = None if orph else float(r["nc_ratio"])
            od_val = float(r["od"]) * od_scale
            iod_val = float(r["iod"]) * area_scale * od_scale
            c_list.append(
                CellInstance(
                    instance_id=str(r["instance_id"]),
                    patch_id=sid,
                    bbox=BoundingBox(
                        ymin=float(r["bbox_ymin"]),
                        xmin=float(r["bbox_xmin"]),
                        ymax=float(r["bbox_ymax"]),
                        xmax=float(r["bbox_xmax"]),
                    ),
                    area_nuclear=an,
                    area_cell=ac,
                    nc_ratio=nc,
                    solidity=float(r["nuc_solidity"]),
                    irregularity_contour=float(r["nuc_irregularity"]),
                    solidity_cell=1.0 if orph else float(r["cel_solidity"]),
                    irregularity_contour_cell=0.0 if orph else float(r["cel_irregularity"]),
                    circularity=float(r["nuc_circularity"]),
                    aspect_ratio=float(r["axis_ratio"]),
                    optical_density_mean=od_val,
                    cv_od=float(r["cv_od"]),
                    chromatin_entropy=float(r["entropy"]),
                    iod=iod_val,
                    has_perinuclear_halo=bool(r["has_perinuclear_halo"]),
                    num_nuclei=int(r["num_nuclei"]),
                    cellular_maturity=str(r["maturity"]) if use_wsi_cal else None,
                )
            )

        kw: Dict[str, Any] = dict(
            slide_id=sid,
            cells=c_list,
            squamous_cellularity_count=8000,
            obscuration_percentage=float(dirty_map.get(sid, 0.0)),
            microns_per_pixel=0.228,
            measurement_unit="um2",
            rule_profile="upstream_calibrated",
        )
        if use_wsi_cal:
            ar, odr, er, nref = fold_ref[sid]
            kw.update(
                calibration_source="external_wsi",
                reference_a_um2=round(ar * area_scale, 4),
                reference_od=round(odr * od_scale, 4),
                reference_entropy=round(er, 4),
                reference_cells_count=nref,
            )

        rep = eng.evaluate_slide(SlideInputData(**kw))
        cats = [c for c in rep.interpretation.squamous_findings if c in ORD]
        pred = max(cats, key=lambda x: ORD[x]) if cats else "NILM"
        s_true.append(gt_map[sid])
        s_pred.append(pred)
        s_ids.append(sid)

        # Predição celular Estágio 3 via AuditLog
        c_preds = {c.instance_id: "NILM" for c in c_list}
        has_downgrade = any(rf.rule_id == "R5_HIGH_GRADE_DOWNGRADE_ASCH" for rf in rep.audit_log.rules_fired)
        for rf in rep.audit_log.rules_fired:
            if rf.stage == 2 and rf.target_level == "INSTANCE" and rf.target_id in c_preds:
                rid = rf.rule_id
                if "CEC" in rid:
                    cat = "CEC"
                elif rid in ("R2A_BASAL_HIGH_GRADE_UNEQUIVOCAL", "R2A_BASAL_HIGH_GRADE"):
                    cat = "ASC-H" if has_downgrade else "HSIL"
                elif "ASCH" in rid:
                    cat = "ASC-H"
                elif "LSIL" in rid:
                    cat = "LSIL"
                elif "ASCUS" in rid:
                    cat = "ASC-US"
                else:
                    cat = "NILM"
                if ORD[cat] > ORD[c_preds[rf.target_id]]:
                    c_preds[rf.target_id] = cat
        for cid, cp in c_preds.items():
            c_true.append(cell_gt_map[cid])
            c_pred.append(cp)
            c_sids.append(sid)

    def _cutoff(yt, yp, min_ord):
        t = [1 if ORD[x] >= min_ord else 0 for x in yt]
        p = [1 if ORD[x] >= min_ord else 0 for x in yp]
        tp = sum(1 for a, b in zip(t, p) if a == 1 and b == 1)
        fn = sum(1 for a, b in zip(t, p) if a == 1 and b == 0)
        tn = sum(1 for a, b in zip(t, p) if a == 0 and b == 0)
        fp = sum(1 for a, b in zip(t, p) if a == 0 and b == 1)
        sens = tp / (tp + fn) * 100 if (tp + fn) else 0.0
        spec = tn / (tn + fp) * 100 if (tn + fp) else 0.0
        return {"sens": round(sens, 2), "spec": round(spec, 2), "tp": tp, "fp": fp, "fn": fn, "tn": tn}

    s_true_3a = [MAP_3A[x] for x in s_true]
    s_pred_3a = [MAP_3A[x] for x in s_pred]
    c_true_3a = [MAP_3A[x] for x in c_true]
    c_pred_3a = [MAP_3A[x] for x in c_pred]

    per_slide_f1 = {
        c: round(v * 100, 2)
        for c, v in zip(CANONICAL_6, f1_score(s_true, s_pred, labels=CANONICAL_6, average=None, zero_division=0))
    }
    per_cell_f1 = {
        c: round(v * 100, 2)
        for c, v in zip(CANONICAL_6, f1_score(c_true, c_pred, labels=CANONICAL_6, average=None, zero_division=0))
    }

    return {
        "slide_acc": round(accuracy_score(s_true, s_pred) * 100, 2),
        "slide_bacc": round(balanced_accuracy_score(s_true, s_pred) * 100, 2),
        "slide_mf1": round(f1_score(s_true, s_pred, labels=CANONICAL_6, average="macro", zero_division=0) * 100, 2),
        "slide_qwk": round(cohen_kappa_score(s_true, s_pred, labels=CANONICAL_6, weights="quadratic"), 4),
        "slide_acc_3a": round(accuracy_score(s_true_3a, s_pred_3a) * 100, 2),
        "slide_qwk_3a": round(cohen_kappa_score(s_true_3a, s_pred_3a, labels=MACRO_3A, weights="quadratic"), 4),
        "slide_f1_per_class": per_slide_f1,
        "slide_cutoffs": {
            ">=ASC-US": _cutoff(s_true, s_pred, 1),
            ">=LSIL": _cutoff(s_true, s_pred, 2),
            ">=ASC-H": _cutoff(s_true, s_pred, 3),
            ">=HSIL": _cutoff(s_true, s_pred, 4),
        },
        "cell_acc": round(accuracy_score(c_true, c_pred) * 100, 2),
        "cell_bacc": round(balanced_accuracy_score(c_true, c_pred) * 100, 2),
        "cell_mf1": round(f1_score(c_true, c_pred, labels=CANONICAL_6, average="macro", zero_division=0) * 100, 2),
        "cell_qwk": round(cohen_kappa_score(c_true, c_pred, labels=CANONICAL_6, weights="quadratic"), 4),
        "cell_acc_3a": round(accuracy_score(c_true_3a, c_pred_3a) * 100, 2),
        "cell_qwk_3a": round(cohen_kappa_score(c_true_3a, c_pred_3a, labels=MACRO_3A, weights="quadratic"), 4),
        "cell_f1_per_class": per_cell_f1,
        "cell_cutoffs": {
            ">=ASC-US": _cutoff(c_true, c_pred, 1),
            ">=LSIL": _cutoff(c_true, c_pred, 2),
            ">=ASC-H": _cutoff(c_true, c_pred, 3),
            ">=HSIL": _cutoff(c_true, c_pred, 4),
        },
        "_s_true": s_true,
        "_s_pred": s_pred,
        "_c_true": c_true,
        "_c_pred": c_pred,
        "_c_sids": c_sids,
    }


def paired_cluster_bootstrap(
    yt: List[str],
    yp_a: List[str],
    yp_b: List[str],
    clusters: List[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Bootstrap pareado por cluster slide_id para delta (B - A) em Acc, Macro-F1 e QWK."""
    rng = np.random.default_rng(seed)
    df_tmp = pd.DataFrame({"yt": yt, "a": yp_a, "b": yp_b, "cl": clusters})
    uniq = df_tmp["cl"].unique()
    grouped = {k: v for k, v in df_tmp.groupby("cl")}

    d_acc, d_mf1, d_qwk = [], [], []
    for _ in range(n_boot):
        sample_cls = rng.choice(uniq, size=len(uniq), replace=True)
        sub = pd.concat([grouped[c] for c in sample_cls], ignore_index=True)
        y = sub["yt"].tolist()
        a = sub["a"].tolist()
        b = sub["b"].tolist()
        d_acc.append(accuracy_score(y, b) - accuracy_score(y, a))
        d_mf1.append(
            f1_score(y, b, labels=CANONICAL_6, average="macro", zero_division=0)
            - f1_score(y, a, labels=CANONICAL_6, average="macro", zero_division=0)
        )
        d_qwk.append(
            cohen_kappa_score(y, b, labels=CANONICAL_6, weights="quadratic")
            - cohen_kappa_score(y, a, labels=CANONICAL_6, weights="quadratic")
        )

    def _summ(arr):
        arr = np.asarray(arr)
        p_val = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
        return {
            "delta_mean": round(float(np.mean(arr)), 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
            "p_boot": round(min(p_val, 1.0), 4),
        }

    return {"acc": _summ(d_acc), "mf1": _summ(d_mf1), "qwk": _summ(d_qwk)}


def main():
    df, slides, dirty_map = load_joined_cric()
    fold_ref = compute_oof_wsi_references(df, slides)

    matrix = [
        ("orig_no_cal", "Motor Original | Sem Calibração WSI (CRIC 1.0x)", ORIG_DIR, False, 1.0, 1.0),
        ("orig_wsi_cal", "Motor Original | Com Calibração WSI (CRIC 1.0x)", ORIG_DIR, True, 1.0, 1.0),
        ("calib_no_cal", "Motor Calibrado | Sem Calibração WSI (CRIC 1.0x)", CALIB_DIR, False, 1.0, 1.0),
        ("calib_wsi_cal", "Motor Calibrado | Com Calibração WSI (CRIC 1.0x)", CALIB_DIR, True, 1.0, 1.0),
        # Cross-Lab Domain Shift: Lab Claro (0.55x Área, 0.55x OD)
        ("orig_no_cal_light", "Motor Original | Sem Calibração (Lab Claro 0.55x)", ORIG_DIR, False, 0.55, 0.55),
        ("orig_wsi_light", "Motor Original | Com Calibração WSI (Lab Claro 0.55x)", ORIG_DIR, True, 0.55, 0.55),
        ("calib_wsi_light", "Motor Calibrado | Com Calibração WSI (Lab Claro 0.55x)", CALIB_DIR, True, 0.55, 0.55),
        # Cross-Lab Domain Shift: Lab Escuro (1.80x Área, 1.80x OD)
        ("orig_no_cal_dark", "Motor Original | Sem Calibração (Lab Escuro 1.80x)", ORIG_DIR, False, 1.80, 1.80),
        ("orig_wsi_dark", "Motor Original | Com Calibração WSI (Lab Escuro 1.80x)", ORIG_DIR, True, 1.80, 1.80),
        ("calib_wsi_dark", "Motor Calibrado | Com Calibração WSI (Lab Escuro 1.80x)", CALIB_DIR, True, 1.80, 1.80),
    ]

    out_all: Dict[str, Any] = {}
    raw_preds: Dict[str, Any] = {}

    print("=" * 120)
    print("BENCHMARK 2x2: MOTOR ORIGINAL vs. MOTOR CALIBRADO (CRIC 400 LÂMINAS / 3.224 CÉLULAS + CROSS-LAB)")
    print("=" * 120)
    for key, label, edir, use_cal, a_sc, od_sc in matrix:
        res = run_config(edir, df, slides, dirty_map, fold_ref, use_cal, a_sc, od_sc)
        raw_preds[key] = {
            "s_true": res.pop("_s_true"),
            "s_pred": res.pop("_s_pred"),
            "c_true": res.pop("_c_true"),
            "c_pred": res.pop("_c_pred"),
            "c_sids": res.pop("_c_sids"),
        }
        res["label"] = label
        out_all[key] = res
        print(
            f"{label:56s} | Lâmina: Acc={res['slide_acc']:5.2f}% BAcc={res['slide_bacc']:5.2f}% "
            f"MF1={res['slide_mf1']:5.2f}% QWK={res['slide_qwk']:.4f} 3A={res['slide_acc_3a']:5.2f}% | "
            f"Célula: Acc={res['cell_acc']:5.2f}% MF1={res['cell_mf1']:5.2f}% QWK={res['cell_qwk']:.4f}"
        )

    # Testes pareados bootstrap (B=1000 por slide_id)
    print("\n--- TESTES ESTATÍSTICOS PAREADOS (BOOTSTRAP POR CLUSTER slide_id, B=1000) ---")
    sids_list = slides["slide_id"].tolist()
    stats_out = {
        "slide_calib_wsi_vs_orig_no_cal": paired_cluster_bootstrap(
            raw_preds["orig_no_cal"]["s_true"],
            raw_preds["orig_no_cal"]["s_pred"],
            raw_preds["calib_wsi_cal"]["s_pred"],
            sids_list,
        ),
        "slide_calib_wsi_vs_orig_wsi": paired_cluster_bootstrap(
            raw_preds["orig_wsi_cal"]["s_true"],
            raw_preds["orig_wsi_cal"]["s_pred"],
            raw_preds["calib_wsi_cal"]["s_pred"],
            sids_list,
        ),
        "cell_calib_wsi_vs_orig_no_cal": paired_cluster_bootstrap(
            raw_preds["orig_no_cal"]["c_true"],
            raw_preds["orig_no_cal"]["c_pred"],
            raw_preds["calib_wsi_cal"]["c_pred"],
            raw_preds["orig_no_cal"]["c_sids"],
        ),
        "cell_calib_wsi_vs_orig_wsi": paired_cluster_bootstrap(
            raw_preds["orig_wsi_cal"]["c_true"],
            raw_preds["orig_wsi_cal"]["c_pred"],
            raw_preds["calib_wsi_cal"]["c_pred"],
            raw_preds["orig_wsi_cal"]["c_sids"],
        ),
    }
    for k, v in stats_out.items():
        print(f"  {k:34s}: Acc={v['acc']} | MF1={v['mf1']} | QWK={v['qwk']}")

    save_payload = {"results": out_all, "bootstrap_paired": stats_out}
    out_json = CALIB_DIR / "tests" / "benchmark_2x2_results.json"
    out_json.write_text(json.dumps(save_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSalvo em: {out_json}")


if __name__ == "__main__":
    main()
