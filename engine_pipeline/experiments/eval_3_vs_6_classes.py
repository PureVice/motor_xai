"""
Avaliação Experimental Comparativa: Classificação em 3 Macro-Classes vs. 6 Classes Bethesda
e Arquitetura Hierárquica de 2 Estágios (3 Classes -> Bethesda 6 Classes).

Execução (Windows PowerShell 5.1, dentro de engine_pipeline/):
    $env:PYTHONIOENCODING = "utf-8"
    python experiments/eval_3_vs_6_classes.py

Garantias Metodológicas:
  - Zero Data Leakage: todos os classificadores auxiliares e otimizações de limiares R5
    usam StratifiedGroupKFold(n_splits=5) agrupado por slide_id (lâmina), com predições
    estritamente out-of-fold (OOF) e ajuste de R5 por nested-CV interno ao treino de cada fold.
  - QWK canônico: sempre passa labels=CANONICAL_6 (["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"])
    ou labels=MACRO_3 (["Baixa", "Media", "Alta"]) em sklearn.metrics.cohen_kappa_score(..., weights="quadratic").
  - Somente leitura nos dados de aplicação/resultados; não modifica código de produção.
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# CONSTANTES CANÔNICAS E ESQUEMAS DE MACRO-CLASSES
# ==============================================================================

CANONICAL_6: List[str] = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
ORDINAL_6: Dict[str, int] = {c: i for i, c in enumerate(CANONICAL_6)}

MACRO_3: List[str] = ["Baixa", "Media", "Alta"]
ORDINAL_3: Dict[str, int] = {c: i for i, c in enumerate(MACRO_3)}

# Esquema 3A (Primário — Risco Clínico INCA/ASCCP)
SCHEME_3A: Dict[str, str] = {
    "NILM": "Baixa",
    "ASC-US": "Media",
    "LSIL": "Media",
    "ASC-H": "Alta",
    "HSIL": "Alta",
    "CEC": "Alta",
}

# Esquema 3B (Sensibilidade alternativa)
SCHEME_3B: Dict[str, str] = {
    "NILM": "Baixa",
    "ASC-US": "Baixa",
    "LSIL": "Media",
    "ASC-H": "Media",
    "HSIL": "Alta",
    "CEC": "Alta",
}

MEDIA_3A_CLASSES: List[str] = ["ASC-US", "LSIL"]
ALTA_3A_CLASSES: List[str] = ["ASC-H", "HSIL", "CEC"]

# 9 features do motor disponíveis em cric_filtered_morphometry_cells.csv
F9_COLS: List[str] = [
    "area_nuclear",
    "area_cell",
    "ratio_area_normalized",
    "nc_ratio",
    "ratio_od_normalized",
    "solidity",
    "irregularity_contour",
    "has_perinuclear_halo",
    "num_nuclei",
]

# Features extras de segmentation_pipeline/.../nucleos.csv pareadas 1-para-1
F_EXTRA_NUC_COLS: List[str] = [
    "nuc_perim",
    "nuc_circularity",
    "axis_ratio",
    "od",
    "cv_od",
    "iod",
    "entropy",
    "halo",
    "cel_solidity",
    "cel_irregularity",
    "maturity_ord",
    "is_orphan_num",
]

F_ENR_COLS: List[str] = F9_COLS + F_EXTRA_NUC_COLS

NUC_RAW_FEATURE_COLS: List[str] = [
    "cel_area",
    "nc_ratio",
    "cel_solidity",
    "cel_irregularity",
    "nuc_area",
    "nuc_perim",
    "nuc_solidity",
    "nuc_irregularity",
    "nuc_circularity",
    "axis_ratio",
    "od",
    "cv_od",
    "iod",
    "entropy",
    "halo",
    "maturity_ord",
    "is_orphan_num",
]

MATURITY_MAP: Dict[str, int] = {
    "indefinido": 0,
    "basal": 1,
    "parabasal": 2,
    "intermediaria": 3,
    "superficial": 4,
}

NUC_CLASS_MAP: Dict[str, str] = {
    "Normal": "NILM",
    "Invasive Carcinoma": "CEC",
}

CLINICAL_CUTOFFS: List[Tuple[str, int]] = [
    (">=ASC-US", 1),
    (">=LSIL", 2),
    (">=ASC-H", 3),
    (">=HSIL", 4),
]

RANDOM_SEED = 42


# ==============================================================================
# CARREGAMENTO E AUDITORIA DE INTEGRIDADE DOS DADOS
# ==============================================================================

def load_and_audit_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    engine_root = Path(__file__).resolve().parent.parent
    repo_root = engine_root.parent

    cells_path = engine_root / "tests" / "cric_csv_evaluation" / "results" / "cric_filtered_morphometry_cells.csv"
    slides_path = engine_root / "tests" / "cric_csv_evaluation" / "results" / "cric_400_slides_summary.csv"
    nuc_path = repo_root / "segmentation_pipeline" / "resultados_testes" / "completo_mpp0228" / "nucleos.csv"

    for p in (cells_path, slides_path, nuc_path):
        if not p.exists():
            raise FileNotFoundError(f"Arquivo de dados obrigatório ausente: {p}")

    cells = pd.read_csv(cells_path)
    slides = pd.read_csv(slides_path)
    nuc = pd.read_csv(nuc_path)

    # Normaliza colunas numéricas/booleanas em cells
    cells["has_perinuclear_halo"] = cells["has_perinuclear_halo"].astype(float)
    cells["num_nuclei"] = cells["num_nuclei"].astype(float)

    # Normaliza nucleos.csv
    nuc["canonical_class"] = nuc["bethesda_class"].replace(NUC_CLASS_MAP)
    nuc["maturity_ord"] = nuc["maturity"].map(MATURITY_MAP).fillna(0).astype(float)
    nuc["is_orphan_num"] = nuc["is_orphan"].astype(float)
    nuc["image_stem"] = nuc["image"].str.replace(".png", "", regex=False)

    # Chave 1-para-1 para parear nucleos.csv (3.233 núcleos, inclui binucleadas e órfãos) às 3.224 células
    nuc_orph_seq = nuc[nuc["is_orphan"]].groupby("image_stem").cumcount() + 1
    nuc["join_key"] = nuc["cell_id_patch"]
    nuc.loc[nuc["is_orphan"], "join_key"] = "ORPHAN_N" + nuc_orph_seq.astype(str)

    cells["join_key"] = cells["instance_id"].apply(
        lambda s: "ORPHAN_" + s.split("_ORPHAN_")[-1] if "_ORPHAN_" in s else s.split("_")[-1]
    )

    nuc_agg = (
        nuc.groupby(["image_stem", "join_key"], as_index=False)
        .agg(
            {
                "nuc_area": "sum",
                "nuc_perim": "mean",
                "nuc_solidity": "mean",
                "nuc_irregularity": "mean",
                "nuc_circularity": "mean",
                "axis_ratio": "max",
                "od": "max",
                "cv_od": "max",
                "iod": "sum",
                "entropy": "max",
                "halo": "max",
                "cel_solidity": "first",
                "cel_irregularity": "first",
                "maturity_ord": "first",
                "is_orphan_num": "first",
            }
        )
    )

    cells_enr = cells.merge(
        nuc_agg,
        left_on=["slide_id", "join_key"],
        right_on=["image_stem", "join_key"],
        how="left",
    )
    assert len(cells_enr) == len(cells), "Merge de enriquecimento alterou número de células!"
    unmatched = int(cells_enr["nuc_area"].isna().sum())
    assert unmatched == 0, f"Encontradas {unmatched} células sem pareamento em nucleos.csv!"

    return cells_enr, slides, nuc


def print_data_audit(cells: pd.DataFrame, slides: pd.DataFrame, nuc: pd.DataFrame) -> None:
    print("=" * 110)
    print("  SEÇÃO 0 — INTEGRIDADE DOS DADOS, ENRIQUECIMENTO (nucleos.csv) E AUDITORIA GLANDULAR")
    print("=" * 110)
    print(f"  • Células CRIC filtradas:   N = {len(cells)} células | {cells['slide_id'].nunique()} lâminas únicas")
    print(f"  • Resumo por lâmina CRIC:   N = {len(slides)} lâminas")
    print(f"  • Núcleos segmentação raw:  N = {len(nuc)} núcleos | {nuc['image'].nunique()} imagens")

    # Checagem física do join
    single = cells[cells["num_nuclei"] == 1]
    area_diff = float((single["area_nuclear"] - single["nuc_area"] / (0.228 ** 2)).abs().max())
    sol_diff = float((cells["solidity"] - cells["nuc_solidity"]).abs().max())
    print(f"  • Verificação join 1-to-1:  0 sem par | max |Δ area_nuclear| = {area_diff:.2e} px² | max |Δ solidity| = {sol_diff:.2e}")

    # Checagem de agregação GT e predição do motor
    gt_max_from_cells = cells.groupby("slide_id")["cric_canonical_class"].apply(
        lambda s: max(s, key=lambda c: ORDINAL_6[c])
    )
    s3_max_from_cells = cells.groupby("slide_id")["engine_stage3_cell_class"].apply(
        lambda s: max(s, key=lambda c: ORDINAL_6[c])
    )
    m_gt = slides.set_index("slide_id")["cric_gt_max_class"].loc[gt_max_from_cells.index]
    m_s3 = slides.set_index("slide_id")["engine_predicted_class"].loc[s3_max_from_cells.index]
    print(f"  • Consistência Slide GT == max(Cell GT):      {(m_gt == gt_max_from_cells).sum()}/{len(slides)}")
    print(f"  • Consistência Slide Pred == max(Cell S3):    {(m_s3 == s3_max_from_cells).sum()}/{len(slides)}")

    # Distribuição das 6 classes
    print("\n  [Distribuição Canônica das 6 Classes Bethesda]")
    c_cell = cells["cric_canonical_class"].value_counts().reindex(CANONICAL_6, fill_value=0)
    c_slid = slides["cric_gt_max_class"].value_counts().reindex(CANONICAL_6, fill_value=0)
    c_nuc = nuc["canonical_class"].value_counts().reindex(CANONICAL_6, fill_value=0)
    print(f"  {'Classe':<10} | {'Células (3.224)':>16} | {'Lâminas (400)':>15} | {'Núcleos raw (3.233)':>20}")
    print("  " + "-" * 70)
    for cls in CANONICAL_6:
        print(
            f"  {cls:<10} | {int(c_cell[cls]):>8d} ({c_cell[cls]/len(cells)*100:>5.1f}%) | "
            f"{int(c_slid[cls]):>7d} ({c_slid[cls]/len(slides)*100:>5.1f}%) | "
            f"{int(c_nuc[cls]):>11d} ({c_nuc[cls]/len(nuc)*100:>5.1f}%)"
        )

    # Distribuição nos esquemas 3A e 3B
    print("\n  [Distribuição nos Esquemas de 3 Macro-Classes]")
    for sname, smap in [("Esquema 3A (Baixa={NILM}, Media={ASC-US,LSIL}, Alta={ASC-H,HSIL,CEC})", SCHEME_3A),
                        ("Esquema 3B (Baixa={NILM,ASC-US}, Media={LSIL,ASC-H}, Alta={HSIL,CEC})", SCHEME_3B)]:
        vc_c = cells["cric_canonical_class"].map(smap).value_counts().reindex(MACRO_3, fill_value=0)
        vc_s = slides["cric_gt_max_class"].map(smap).value_counts().reindex(MACRO_3, fill_value=0)
        print(f"  • {sname}")
        print(f"      Células: " + " | ".join(f"{m}={int(vc_c[m])} ({vc_c[m]/len(cells)*100:.1f}%)" for m in MACRO_3))
        print(f"      Lâminas: " + " | ".join(f"{m}={int(vc_s[m])} ({vc_s[m]/len(slides)*100:.1f}%)" for m in MACRO_3))

    # Auditoria explícita de ocorrências glandulares e Regra R3 em cric_400_slides_summary.csv
    gland = slides[slides["engine_predicted_raw_categories"].str.contains("AIS|AGC", na=False)]
    r3_coex = slides[slides["engine_predicted_raw_categories"].str.contains("LSIL;ASC-H", na=False)]
    print(f"\n  [Auditoria de Categorias Brutas do Motor (engine_predicted_raw_categories, N={len(slides)} lâminas)]")
    print(f"  • Ocorrências Glandulares (AIS / AGC): {len(gland)}/{len(slides)} lâminas ({len(gland)/len(slides)*100:.2f}%)")
    for _, row in gland.iterrows():
        print(
            f"      - slide_id={row['slide_id']} | GT_max={row['cric_gt_max_class']} "
            f"(células={row['cric_gt_unique_cell_classes']}) | pred_escamosa={row['engine_predicted_class']} | "
            f"raw='{row['engine_predicted_raw_categories']}'"
        )
    print(f"  • Coexistência Regra R3 (LSIL;ASC-H): {len(r3_coex)}/{len(slides)} lâminas (mapeadas para ASC-H como gravidade máxima em engine_predicted_class; 1 delas também possui AGC).")


# ==============================================================================
# MÉTRICAS E DECOMPOSIÇÃO DE ERROS
# ==============================================================================

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=object)
    y_p = np.asarray(y_pred, dtype=object)
    ord_map = {lbl: i for i, lbl in enumerate(labels)}
    yt_i = np.array([ord_map[v] for v in y_t], dtype=int)
    yp_i = np.array([ord_map[v] for v in y_p], dtype=int)

    n = len(y_t)
    cm = confusion_matrix(y_t, y_p, labels=labels)
    acc = float(accuracy_score(y_t, y_p))
    bacc = float(balanced_accuracy_score(y_t, y_p))
    mf1 = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0))
    wf1 = float(f1_score(y_t, y_p, labels=labels, average="weighted", zero_division=0))
    qwk = float(cohen_kappa_score(y_t, y_p, labels=labels, weights="quadratic"))
    ukappa = float(cohen_kappa_score(y_t, y_p, labels=labels, weights=None))
    mcc = float(matthews_corrcoef(y_t, y_p))
    adj1 = float(np.mean(np.abs(yt_i - yp_i) <= 1))
    undercall = float(np.mean(yp_i < yt_i))
    overcall = float(np.mean(yp_i > yt_i))

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cname in enumerate(labels):
        tp = int(cm[idx, idx])
        fn = int(cm[idx, :].sum() - tp)
        fp = int(cm[:, idx].sum() - tp)
        tn = int(n - tp - fn - fp)
        supp = tp + fn
        pred_cnt = tp + fp
        sens = tp / supp if supp > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / pred_cnt if pred_cnt > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1_c = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
        per_class[cname] = {
            "support": supp,
            "pred": pred_cnt,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "sens": sens,
            "spec": spec,
            "ppv": ppv,
            "npv": npv,
            "f1": f1_c,
        }

    return {
        "n": n,
        "labels": labels,
        "cm": cm,
        "acc": acc,
        "bacc": bacc,
        "macro_f1": mf1,
        "weighted_f1": wf1,
        "qwk": qwk,
        "ukappa": ukappa,
        "mcc": mcc,
        "adj1": adj1,
        "undercall": undercall,
        "overcall": overcall,
        "per_class": per_class,
    }


def compute_clinical_cutoffs(y_true_6: np.ndarray, y_pred_6: np.ndarray) -> List[Dict[str, Any]]:
    yt_i = np.array([ORDINAL_6[v] for v in y_true_6], dtype=int)
    yp_i = np.array([ORDINAL_6[v] for v in y_pred_6], dtype=int)
    out: List[Dict[str, Any]] = []
    for label, thr in CLINICAL_CUTOFFS:
        bt = yt_i >= thr
        bp = yp_i >= thr
        tp = int(np.sum(bt & bp))
        tn = int(np.sum((~bt) & (~bp)))
        fp = int(np.sum((~bt) & bp))
        fn = int(np.sum(bt & (~bp)))
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
        out.append({
            "label": label, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sens": sens, "spec": spec, "ppv": ppv, "npv": npv, "f1": f1,
        })
    return out


def decompose_6_vs_3_errors(
    y_true_6: np.ndarray,
    y_pred_6: np.ndarray,
    scheme_map: Dict[str, str],
) -> Dict[str, Any]:
    n = len(y_true_6)
    yt3 = np.array([scheme_map[v] for v in y_true_6], dtype=object)
    yp3 = np.array([scheme_map[v] for v in y_pred_6], dtype=object)

    exact_6 = int(np.sum(y_true_6 == y_pred_6))
    err_mask = y_true_6 != y_pred_6
    total_err = int(np.sum(err_mask))

    intra_mask = err_mask & (yt3 == yp3)
    inter_mask = err_mask & (yt3 != yp3)

    n_intra = int(np.sum(intra_mask))
    n_inter = int(np.sum(inter_mask))

    intra_pairs = Counter(zip(y_true_6[intra_mask], y_pred_6[intra_mask]))
    inter_macro_pairs = Counter(zip(yt3[inter_mask], yp3[inter_mask]))
    inter_6_pairs = Counter(zip(y_true_6[inter_mask], y_pred_6[inter_mask]))

    n_true_alta = int(np.sum(yt3 == "Alta"))
    fn_alta_baixa = int(np.sum((yt3 == "Alta") & (yp3 == "Baixa")))
    fn_alta_media = int(np.sum((yt3 == "Alta") & (yp3 == "Media")))
    fn_alta_total = fn_alta_baixa + fn_alta_media
    fn_media_baixa = int(np.sum((yt3 == "Media") & (yp3 == "Baixa")))
    fp_baixa_alta = int(np.sum((yt3 == "Baixa") & (yp3 == "Alta")))

    return {
        "n": n,
        "exact_6": exact_6,
        "total_err": total_err,
        "n_intra": n_intra,
        "n_inter": n_inter,
        "pct_intra_of_err": (n_intra / total_err * 100.0) if total_err > 0 else 0.0,
        "pct_inter_of_err": (n_inter / total_err * 100.0) if total_err > 0 else 0.0,
        "intra_rate_total": n_intra / n,
        "inter_rate_total": n_inter / n,
        "intra_pairs": intra_pairs.most_common(),
        "inter_macro_pairs": inter_macro_pairs.most_common(),
        "inter_6_pairs": inter_6_pairs.most_common(),
        "n_true_alta": n_true_alta,
        "fn_alta_baixa": fn_alta_baixa,
        "fn_alta_media": fn_alta_media,
        "fn_alta_total": fn_alta_total,
        "fn_alta_rate": (fn_alta_total / n_true_alta) if n_true_alta > 0 else 0.0,
        "fn_media_baixa": fn_media_baixa,
        "fp_baixa_alta": fp_baixa_alta,
    }


def print_confusion_matrix(m: Dict[str, Any], title: str) -> None:
    labels = m["labels"]
    cm = m["cm"]
    print(f"\n  [{title}]")
    hdr = f"  {'GT \\ Pred':<10} | " + " | ".join(f"{c:>7}" for c in labels) + " |   Total"
    sep = "  " + "-" * (len(hdr) - 2)
    print(sep)
    print(hdr)
    print(sep)
    for i, c in enumerate(labels):
        row = " | ".join(f"{int(cm[i, j]):>7d}" for j in range(len(labels)))
        print(f"  {c:<10} | {row} | {int(cm[i, :].sum()):>7d}")
    print(sep)
    col_sums = " | ".join(f"{int(cm[:, j].sum()):>7d}" for j in range(len(labels)))
    print(f"  {'Total Pred':<10} | {col_sums} | {int(cm.sum()):>7d}")
    print(sep)


def print_per_class_table(m: Dict[str, Any], title: str) -> None:
    print(f"\n  [{title}]")
    hdr = f"  {'Classe':<10} | {'N_real':>6} | {'N_pred':>6} | {'Sens':>7} | {'Espec':>7} | {'VPP':>7} | {'F1':>7}"
    print("  " + "-" * (len(hdr) - 2))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for c in m["labels"]:
        pc = m["per_class"][c]
        print(
            f"  {c:<10} | {pc['support']:>6d} | {pc['pred']:>6d} | "
            f"{pc['sens']*100:>6.2f}% | {pc['spec']*100:>6.2f}% | "
            f"{pc['ppv']*100:>6.2f}% | {pc['f1']*100:>6.2f}%"
        )
    print("  " + "-" * (len(hdr) - 2))


def print_cutoffs_table(cutoffs: List[Dict[str, Any]], title: str) -> None:
    print(f"\n  [{title}]")
    hdr = f"  {'Corte Clínico':<12} | {'TP':>4} | {'FP':>4} | {'FN':>4} | {'TN':>4} | {'Sens':>7} | {'Espec':>7} | {'VPP':>7} | {'VPN':>7} | {'F1':>7}"
    print("  " + "-" * (len(hdr) - 2))
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for bc in cutoffs:
        print(
            f"  {bc['label']:<12} | {bc['tp']:>4d} | {bc['fp']:>4d} | {bc['fn']:>4d} | {bc['tn']:>4d} | "
            f"{bc['sens']*100:>6.2f}% | {bc['spec']*100:>6.2f}% | "
            f"{bc['ppv']*100:>6.2f}% | {bc['npv']*100:>6.2f}% | {bc['f1']*100:>6.2f}%"
        )
    print("  " + "-" * (len(hdr) - 2))


def print_error_decomposition(dec: Dict[str, Any], title: str) -> None:
    print(f"\n  [{title}]")
    print(
        f"  • N={dec['n']} | Acertos 6c={dec['exact_6']} ({dec['exact_6']/dec['n']*100:.2f}%) | "
        f"Erros 6c={dec['total_err']} ({dec['total_err']/dec['n']*100:.2f}%)"
    )
    print(
        f"  • Erros INTRA-GRUPO (mesma macro-classe): {dec['n_intra']}/{dec['total_err']} dos erros "
        f"({dec['pct_intra_of_err']:.2f}%) | {dec['intra_rate_total']*100:.2f}% do total"
    )
    print("      Pares intra-grupo: " + ", ".join(f"{gt}->{pr}:{cnt}" for (gt, pr), cnt in dec["intra_pairs"]))
    print(
        f"  • Erros INTER-GRUPO (mudança macro-risco): {dec['n_inter']}/{dec['total_err']} dos erros "
        f"({dec['pct_inter_of_err']:.2f}%) | {dec['inter_rate_total']*100:.2f}% do total"
    )
    print("      Macro-transições:  " + ", ".join(f"{gt}->{pr}:{cnt}" for (gt, pr), cnt in dec["inter_macro_pairs"]))
    print("      Top pares 6c inter:" + ", ".join(f"{gt}->{pr}:{cnt}" for (gt, pr), cnt in dec["inter_6_pairs"][:10]))
    print(
        f"  • Erros Graves Inter-Grupo: FN Alta={dec['fn_alta_total']}/{dec['n_true_alta']} ({dec['fn_alta_rate']*100:.2f}%) "
        f"[Alta->Baixa={dec['fn_alta_baixa']}, Alta->Media={dec['fn_alta_media']}] | "
        f"FN Media->Baixa={dec['fn_media_baixa']} | FP Baixa->Alta={dec['fp_baixa_alta']}"
    )


# ==============================================================================
# CONSTRUÇÃO DE MODELOS, PROBABILIDADES ALINHADAS E REGRAS DETERMINÍSTICAS
# ==============================================================================

def make_clf(kind: str, balanced: bool = False, max_depth: Optional[int] = None, seed: int = RANDOM_SEED) -> Any:
    cw = "balanced" if balanced else None
    if kind == "DT":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=5, class_weight=cw, random_state=seed)),
        ])
    if kind == "RF":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=max_depth if max_depth is not None else 12,
                min_samples_leaf=3,
                class_weight=cw,
                random_state=seed,
                n_jobs=-1,
            )),
        ])
    if kind == "HGB":
        return HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=max_depth if max_depth is not None else 5,
            max_leaf_nodes=15,
            learning_rate=0.08,
            early_stopping=False,
            class_weight=cw,
            random_state=seed,
        )
    raise ValueError(f"Tipo de classificador desconhecido: {kind}")


def predict_proba_aligned(model: Any, X: pd.DataFrame, target_labels: List[str]) -> np.ndarray:
    probs = model.predict_proba(X)
    classes = list(model.classes_)
    out = np.zeros((len(X), len(target_labels)), dtype=float)
    for j, lbl in enumerate(target_labels):
        if lbl in classes:
            out[:, j] = probs[:, classes.index(lbl)]
    row_sums = out.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return out / row_sums


def extract_tree_rules(model: Any, feature_names: List[str]) -> str:
    clf = model.named_steps["clf"] if isinstance(model, Pipeline) else model
    return export_text(clf, feature_names=feature_names, max_depth=10)


def motor_intra_media_cell(row: pd.Series) -> str:
    """Critério determinístico exato do motor (rules_engine.py L1273-1291) dentro de Media."""
    if row["engine_stage2_cell_class"] in MEDIA_3A_CLASSES:
        return str(row["engine_stage2_cell_class"])
    has_halo_or_multi = bool(row["has_perinuclear_halo"] >= 0.5 or row["num_nuclei"] > 1.5)
    has_hpv = has_halo_or_multi and (row["ratio_od_normalized"] >= 0.60 or row["ratio_area_normalized"] >= 2.60)
    is_lsil = has_hpv or (
        row["ratio_area_normalized"] >= 2.00
        and row["ratio_od_normalized"] >= 0.74
        and (row["irregularity_contour"] >= 0.050 or row["ratio_od_normalized"] >= 0.86)
    )
    return "LSIL" if is_lsil else "ASC-US"


def motor_intra_alta_cell(row: pd.Series) -> str:
    """Critério determinístico exato do motor (rules_engine.py L992-1158) dentro de Alta (Estágio 2)."""
    if row["engine_stage2_cell_class"] in ALTA_3A_CLASSES:
        return str(row["engine_stage2_cell_class"])
    if pd.isna(row["area_cell"]):
        return "ASC-H"
    nc = float(row["nc_ratio"])
    od = float(row["ratio_od_normalized"])
    is_hsil = (
        (nc >= 0.56 and od >= 1.20)
        or (nc >= 0.64 and od >= 1.00)
        or (nc >= 0.50 and od >= 1.45)
    )
    return "HSIL" if is_hsil else "ASC-H"


def apply_motor_r5_on_cells_df(cells_df: pd.DataFrame, cell_preds_6: np.ndarray) -> np.ndarray:
    """Aplica a Regra R5 determinística do motor (Estágio 3: HSIL -> ASC-H se sem célula inequívoca e < 10 HSIL)."""
    out = cell_preds_6.copy()
    for sid, idx in cells_df.groupby("slide_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        hsil_pos = pos[out[pos] == "HSIL"]
        if len(hsil_pos) == 0:
            continue
        sub = cells_df.iloc[hsil_pos]
        n_unequiv = int((
            ((sub["nc_ratio"] >= 0.68) & (sub["ratio_od_normalized"] >= 1.40))
            | ((sub["nc_ratio"] >= 0.62) & (sub["ratio_od_normalized"] >= 1.60))
        ).sum())
        if not (n_unequiv >= 1 or len(hsil_pos) >= 10):
            out[hsil_pos] = "ASC-H"
    return out


# ==============================================================================
# AGREGAÇÃO PARA NÍVEL LÂMINA (R1 MAX_CELL E R5 NESTED-OOF ZERO LEAKAGE)
# ==============================================================================

def aggregate_slide_r1(
    cell_preds: np.ndarray,
    cell_slide_ids: np.ndarray,
    slide_order: List[str],
    labels: List[str],
) -> np.ndarray:
    ord_map = {c: i for i, c in enumerate(labels)}
    df_tmp = pd.DataFrame({"slide_id": cell_slide_ids, "ord": [ord_map[v] for v in cell_preds]})
    max_by_slide = df_tmp.groupby("slide_id")["ord"].max().to_dict()
    return np.array([labels[max_by_slide[s]] for s in slide_order], dtype=object)


def _prepare_slide_prob_stats_3(
    probs_3: np.ndarray,
    cell_slide_ids: np.ndarray,
    slide_order: List[str],
) -> Dict[str, np.ndarray]:
    """Pré-computa estatísticas por lâmina para busca vetorizada R5 em 3 classes."""
    n_s = len(slide_order)
    sid_to_idx = {s: i for i, s in enumerate(slide_order)}
    s_idx = np.array([sid_to_idx[s] for s in cell_slide_ids], dtype=int)

    pA = probs_3[:, 2]
    pMA = probs_3[:, 1] + probs_3[:, 2]

    max_pA = np.zeros(n_s, dtype=float)
    max_pMA = np.zeros(n_s, dtype=float)
    np.maximum.at(max_pA, s_idx, pA)
    np.maximum.at(max_pMA, s_idx, pMA)

    thr_A_list = [0.30, 0.35, 0.40, 0.45, 0.50]
    thr_M_list = [0.30, 0.35, 0.40, 0.45, 0.50]
    cnt_A = {t: np.bincount(s_idx, weights=(pA >= t).astype(float), minlength=n_s) for t in thr_A_list}
    cnt_MA = {t: np.bincount(s_idx, weights=(pMA >= t).astype(float), minlength=n_s) for t in thr_M_list}
    return {"max_pA": max_pA, "max_pMA": max_pMA, "cnt_A": cnt_A, "cnt_MA": cnt_MA}


def _apply_r5_3_params(stats: Dict[str, np.ndarray], params: Tuple[float, float, int, float, float, int]) -> np.ndarray:
    tA1, tAk, kA, tM1, tMk, kM = params
    is_A = stats["max_pA"] >= tA1
    if kA < 99:
        is_A = is_A | (stats["cnt_A"][tAk] >= kA)
    is_M = stats["max_pMA"] >= tM1
    if kM < 99:
        is_M = is_M | (stats["cnt_MA"][tMk] >= kM)
    pred = np.zeros(len(is_A), dtype=int)
    pred[is_M] = 1
    pred[is_A] = 2
    return pred


_W3 = np.array([[(i - j) ** 2 / 4.0 for j in range(3)] for i in range(3)], dtype=float)
_W6 = np.array([[(i - j) ** 2 / 25.0 for j in range(6)] for i in range(6)], dtype=float)


def _fast_qwk_mf1(
    yt: np.ndarray,
    yp: np.ndarray,
    k: int,
    w_mat: np.ndarray,
    f1_classes: Tuple[int, ...],
) -> Tuple[float, float]:
    n = len(yt)
    if n == 0:
        return 0.0, 0.0
    cm = np.bincount(yt * k + yp, minlength=k * k).reshape(k, k)
    ht = cm.sum(axis=1)
    hp = cm.sum(axis=0)
    den = float(np.sum(w_mat * np.outer(ht, hp))) / n
    if den > 0.0:
        qwk = 1.0 - float(np.sum(w_mat * cm)) / den
    else:
        qwk = 0.0
    f1_sum = 0.0
    for c in f1_classes:
        tp = float(cm[c, c])
        d = float(ht[c] + hp[c])
        if d > 0.0:
            f1_sum += (2.0 * tp) / d
    return qwk, f1_sum / len(f1_classes)


def _fit_r5_3_params(
    probs_3_train: np.ndarray,
    cell_slides_train: np.ndarray,
    slide_order_train: List[str],
    y_slide_gt_3_train: np.ndarray,
) -> Tuple[float, float, int, float, float, int]:
    stats = _prepare_slide_prob_stats_3(probs_3_train, cell_slides_train, slide_order_train)
    yt = np.array([ORDINAL_3[v] for v in y_slide_gt_3_train], dtype=int)

    best_score = -1e9
    best_params = (0.50, 0.40, 99, 0.50, 0.40, 99)

    A1_grid = [0.40, 0.45, 0.50, 0.55, 0.65, 0.75]
    Ak_grid = [(0.50, 99), (0.30, 2), (0.35, 2), (0.40, 2), (0.30, 3)]
    M1_grid = [0.40, 0.45, 0.50, 0.55, 0.65]
    Mk_grid = [(0.50, 99), (0.35, 2), (0.40, 2), (0.45, 2), (0.35, 3)]

    for tA1 in A1_grid:
        for tAk, kA in Ak_grid:
            for tM1 in M1_grid:
                for tMk, kM in Mk_grid:
                    params = (tA1, tAk, kA, tM1, tMk, kM)
                    yp = _apply_r5_3_params(stats, params)
                    qwk, mf1 = _fast_qwk_mf1(yt, yp, 3, _W3, (0, 1, 2))
                    score = qwk + 0.10 * mf1
                    if score > best_score:
                        best_score = score
                        best_params = params
    return best_params


def _prepare_slide_prob_stats_6(
    probs_6: np.ndarray,
    cell_slide_ids: np.ndarray,
    slide_order: List[str],
) -> Dict[str, Any]:
    probs_3a = np.column_stack([
        probs_6[:, 0],
        probs_6[:, 1] + probs_6[:, 2],
        probs_6[:, 3] + probs_6[:, 4] + probs_6[:, 5],
    ])
    s3 = _prepare_slide_prob_stats_3(probs_3a, cell_slide_ids, slide_order)

    n_s = len(slide_order)
    sid_to_idx = {s: i for i, s in enumerate(slide_order)}
    s_idx = np.array([sid_to_idx[s] for s in cell_slide_ids], dtype=int)

    pCEC = probs_6[:, 5]
    pHSILp = probs_6[:, 4] + probs_6[:, 5]
    pLSIL = probs_6[:, 2]

    max_pCEC = np.zeros(n_s, dtype=float)
    max_pHSILp = np.zeros(n_s, dtype=float)
    max_pLSIL = np.zeros(n_s, dtype=float)
    np.maximum.at(max_pCEC, s_idx, pCEC)
    np.maximum.at(max_pHSILp, s_idx, pHSILp)
    np.maximum.at(max_pLSIL, s_idx, pLSIL)

    thr_h = [0.35, 0.40, 0.45, 0.50]
    thr_l = [0.35, 0.40, 0.45]
    cnt_HSILp = {t: np.bincount(s_idx, weights=(pHSILp >= t).astype(float), minlength=n_s) for t in thr_h}
    cnt_LSIL = {t: np.bincount(s_idx, weights=(pLSIL >= t).astype(float), minlength=n_s) for t in thr_l}

    return {
        "s3": s3,
        "max_pCEC": max_pCEC,
        "max_pHSILp": max_pHSILp,
        "max_pLSIL": max_pLSIL,
        "cnt_HSILp": cnt_HSILp,
        "cnt_LSIL": cnt_LSIL,
    }


def _apply_r5_6_params(stats: Dict[str, Any], params: Dict[str, Any]) -> np.ndarray:
    macro_pred = _apply_r5_3_params(stats["s3"], params["macro"])
    pred = np.zeros(len(macro_pred), dtype=int)  # 0=NILM

    # Media -> LSIL (2) vs ASC-US (1)
    m_mask = macro_pred == 1
    is_lsil = stats["max_pLSIL"] >= params["lsil_1"]
    if params["lsil_k"] < 99:
        is_lsil = is_lsil | (stats["cnt_LSIL"][params["lsil_tk"]] >= params["lsil_k"])
    pred[m_mask & is_lsil] = 2
    pred[m_mask & (~is_lsil)] = 1

    # Alta -> CEC (5) vs HSIL (4) vs ASC-H (3)
    a_mask = macro_pred == 2
    is_cec = stats["max_pCEC"] >= params["cec_1"]
    is_hsil = stats["max_pHSILp"] >= params["hsil_1"]
    if params["hsil_k"] < 99:
        is_hsil = is_hsil | (stats["cnt_HSILp"][params["hsil_tk"]] >= params["hsil_k"])

    pred[a_mask] = 3  # ASC-H default
    pred[a_mask & is_hsil] = 4  # HSIL
    pred[a_mask & is_cec] = 5  # CEC
    return pred


def _fit_r5_6_params(
    probs_6_train: np.ndarray,
    cell_slides_train: np.ndarray,
    slide_order_train: List[str],
    y_slide_gt_6_train: np.ndarray,
    fix_macro_to_argmax: bool = False,
) -> Dict[str, Any]:
    stats = _prepare_slide_prob_stats_6(probs_6_train, cell_slides_train, slide_order_train)
    yt6 = np.array([ORDINAL_6[v] for v in y_slide_gt_6_train], dtype=int)
    yt3a = np.array([ORDINAL_3[SCHEME_3A[v]] for v in y_slide_gt_6_train], dtype=int)

    # Passo 1: Macro-portão 3A
    if fix_macro_to_argmax:
        macro_params = (0.50, 0.50, 99, 0.50, 0.50, 99)
    else:
        y_slide_gt_3a = np.array([SCHEME_3A[v] for v in y_slide_gt_6_train], dtype=object)
        probs_3a = np.column_stack([
            probs_6_train[:, 0],
            probs_6_train[:, 1] + probs_6_train[:, 2],
            probs_6_train[:, 3] + probs_6_train[:, 4] + probs_6_train[:, 5],
        ])
        macro_params = _fit_r5_3_params(probs_3a, cell_slides_train, slide_order_train, y_slide_gt_3a)

    # Passo 2: Otimização intra-grupo (Media e Alta)
    best_score = -1e9
    best_params: Dict[str, Any] = {
        "macro": macro_params,
        "cec_1": 0.45,
        "hsil_1": 0.55,
        "hsil_tk": 0.40,
        "hsil_k": 99,
        "lsil_1": 0.50,
        "lsil_tk": 0.40,
        "lsil_k": 99,
    }

    # Primeiro otimiza ramo Media (independente do ramo Alta!)
    macro_pred = _apply_r5_3_params(stats["s3"], macro_params)
    m_mask = macro_pred == 1
    best_lsil_score = -1e9
    best_lsil = (0.50, 0.40, 99)
    for l1 in [0.35, 0.45, 0.50, 0.55, 0.65, 0.75]:
        for ltk, lk in [(0.40, 99), (0.35, 2), (0.40, 2), (0.45, 2)]:
            is_l = stats["max_pLSIL"] >= l1
            if lk < 99:
                is_l = is_l | (stats["cnt_LSIL"][ltk] >= lk)
            sub_pred = np.where(is_l[m_mask], 2, 1)
            sub_gt = yt6[m_mask]
            if len(sub_gt) > 0:
                qwk, f1m = _fast_qwk_mf1(sub_gt, sub_pred, 6, _W6, (1, 2))
                sc = qwk + 0.15 * f1m
                if sc > best_lsil_score:
                    best_lsil_score = sc
                    best_lsil = (l1, ltk, lk)

    # Depois otimiza ramo Alta (CEC, HSIL vs ASC-H)
    a_mask = macro_pred == 2
    best_alta_score = -1e9
    best_alta = (0.45, 0.55, 0.40, 99)
    for c1 in [0.25, 0.35, 0.45, 0.55, 0.70]:
        for h1 in [0.45, 0.55, 0.65, 0.75, 0.90]:
            for htk, hk in [(0.40, 99), (0.35, 2), (0.45, 2), (0.40, 3), (0.40, 5)]:
                is_c = stats["max_pCEC"] >= c1
                is_h = stats["max_pHSILp"] >= h1
                if hk < 99:
                    is_h = is_h | (stats["cnt_HSILp"][htk] >= hk)
                sub_pred = np.full(int(a_mask.sum()), 3, dtype=int)
                sub_pred[is_h[a_mask]] = 4
                sub_pred[is_c[a_mask]] = 5
                sub_gt = yt6[a_mask]
                if len(sub_gt) > 0:
                    qwk, f1a = _fast_qwk_mf1(sub_gt, sub_pred, 6, _W6, (3, 4, 5))
                    sc = qwk + 0.15 * f1a
                    if sc > best_alta_score:
                        best_alta_score = sc
                        best_alta = (c1, h1, htk, hk)

    best_params["lsil_1"], best_params["lsil_tk"], best_params["lsil_k"] = best_lsil
    best_params["cec_1"], best_params["hsil_1"], best_params["hsil_tk"], best_params["hsil_k"] = best_alta
    return best_params


# ==============================================================================
# EXECUTOR UNIFICADO DE CV SEM DATA LEAKAGE (EXTERNO 5-FOLD + INNER 3-FOLD R5)
# ==============================================================================

def run_3class_cv(
    X: pd.DataFrame,
    y3: np.ndarray,
    y6_strat: np.ndarray,
    cell_slides: np.ndarray,
    slide_order: List[str],
    slide_gt_3: Dict[str, str],
    kind: str,
    balanced: bool,
    max_depth: Optional[int],
    compute_r5: bool = True,
) -> Dict[str, Any]:
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    n = len(X)
    oof_pred = np.empty(n, dtype=object)
    oof_proba = np.zeros((n, 3), dtype=float)
    r5_slide_preds: Dict[str, str] = {}
    fold0_model = None

    for fold, (tr, te) in enumerate(outer_cv.split(X, y6_strat, cell_slides)):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr = y3[tr]

        clf = make_clf(kind, balanced=balanced, max_depth=max_depth)
        clf.fit(X_tr, y_tr)
        if fold == 0:
            fold0_model = clf

        p_te = predict_proba_aligned(clf, X_te, MACRO_3)
        oof_proba[te] = p_te
        oof_pred[te] = np.array([MACRO_3[i] for i in np.argmax(p_te, axis=1)], dtype=object)

        if compute_r5:
            inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + fold)
            inner_proba = np.zeros((len(tr), 3), dtype=float)
            for itr, ite in inner_cv.split(X_tr, y6_strat[tr], cell_slides[tr]):
                ic = make_clf(kind, balanced=balanced, max_depth=max_depth)
                ic.fit(X_tr.iloc[itr], y_tr[itr])
                inner_proba[ite] = predict_proba_aligned(ic, X_tr.iloc[ite], MACRO_3)

            tr_slides = sorted(set(cell_slides[tr]))
            tr_gt = np.array([slide_gt_3[s] for s in tr_slides], dtype=object)
            best_p = _fit_r5_3_params(inner_proba, cell_slides[tr], tr_slides, tr_gt)

            te_slides = sorted(set(cell_slides[te]))
            te_stats = _prepare_slide_prob_stats_3(p_te, cell_slides[te], te_slides)
            te_pred_idx = _apply_r5_3_params(te_stats, best_p)
            for s_name, idx_val in zip(te_slides, te_pred_idx):
                r5_slide_preds[s_name] = MACRO_3[int(idx_val)]

    slide_r1 = aggregate_slide_r1(oof_pred, cell_slides, slide_order, MACRO_3)
    slide_r5 = np.array([r5_slide_preds[s] for s in slide_order], dtype=object) if compute_r5 else None

    return {
        "cell_pred": oof_pred,
        "cell_proba": oof_proba,
        "slide_r1": slide_r1,
        "slide_r5": slide_r5,
        "fold0_model": fold0_model,
    }


def _fit_hier_pair(
    X_tr: pd.DataFrame,
    y6_tr: np.ndarray,
    s1_kind: str,
    s1_bal: bool,
    s1_depth: Optional[int],
    s2_kind: str,
    s2_bal: bool,
    s2_depth: Optional[int],
) -> Tuple[Any, Any, Any]:
    y3_tr = np.array([SCHEME_3A[v] for v in y6_tr], dtype=object)
    m1 = make_clf(s1_kind, balanced=s1_bal, max_depth=s1_depth)
    m1.fit(X_tr, y3_tr)

    mask_med = y3_tr == "Media"
    m_med = make_clf(s2_kind, balanced=s2_bal, max_depth=s2_depth)
    m_med.fit(X_tr.iloc[mask_med], y6_tr[mask_med])

    mask_alt = y3_tr == "Alta"
    m_alt = make_clf(s2_kind, balanced=s2_bal, max_depth=s2_depth)
    m_alt.fit(X_tr.iloc[mask_alt], y6_tr[mask_alt])
    return m1, m_med, m_alt


def _predict_hier_probs(
    m1: Any,
    m_med: Any,
    m_alt: Any,
    X_te: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (pred_hard, proba_hard_gated, pred_soft, proba_soft)."""
    p1 = predict_proba_aligned(m1, X_te, MACRO_3)
    pm = predict_proba_aligned(m_med, X_te, MEDIA_3A_CLASSES)
    pa = predict_proba_aligned(m_alt, X_te, ALTA_3A_CLASSES)

    n = len(X_te)
    # Soft joint probabilities P(c) = P1(group(c)) * P2(c | group(c))
    p_soft = np.zeros((n, 6), dtype=float)
    p_soft[:, 0] = p1[:, 0]
    p_soft[:, 1] = p1[:, 1] * pm[:, 0]
    p_soft[:, 2] = p1[:, 1] * pm[:, 1]
    p_soft[:, 3] = p1[:, 2] * pa[:, 0]
    p_soft[:, 4] = p1[:, 2] * pa[:, 1]
    p_soft[:, 5] = p1[:, 2] * pa[:, 2]
    pred_soft = np.array([CANONICAL_6[i] for i in np.argmax(p_soft, axis=1)], dtype=object)

    # Hard routing: argmax Estágio 1 -> ramo Estágio 2; probabilidade zerada fora do grupo vencedor
    g_hat = np.argmax(p1, axis=1)
    p_hard = np.zeros((n, 6), dtype=float)
    pred_hard = np.empty(n, dtype=object)

    b_mask = g_hat == 0
    m_mask = g_hat == 1
    a_mask = g_hat == 2

    pred_hard[b_mask] = "NILM"
    p_hard[b_mask, 0] = p1[b_mask, 0]

    if m_mask.any():
        m_argmax = np.argmax(pm[m_mask], axis=1)
        pred_hard[m_mask] = np.array([MEDIA_3A_CLASSES[i] for i in m_argmax], dtype=object)
        p_hard[m_mask, 1] = p1[m_mask, 1] * pm[m_mask, 0]
        p_hard[m_mask, 2] = p1[m_mask, 1] * pm[m_mask, 1]

    if a_mask.any():
        a_argmax = np.argmax(pa[a_mask], axis=1)
        pred_hard[a_mask] = np.array([ALTA_3A_CLASSES[i] for i in a_argmax], dtype=object)
        p_hard[a_mask, 3] = p1[a_mask, 2] * pa[a_mask, 0]
        p_hard[a_mask, 4] = p1[a_mask, 2] * pa[a_mask, 1]
        p_hard[a_mask, 5] = p1[a_mask, 2] * pa[a_mask, 2]

    return pred_hard, p_hard, pred_soft, p_soft


def run_flat6_cv(
    X: pd.DataFrame,
    y6: np.ndarray,
    cell_slides: np.ndarray,
    slide_order: List[str],
    slide_gt_6: Dict[str, str],
    kind: str,
    balanced: bool,
    max_depth: Optional[int],
    compute_r5: bool = True,
) -> Dict[str, Any]:
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    n = len(X)
    oof_pred = np.empty(n, dtype=object)
    oof_proba = np.zeros((n, 6), dtype=float)
    r5_slide_preds: Dict[str, str] = {}

    for fold, (tr, te) in enumerate(outer_cv.split(X, y6, cell_slides)):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr = y6[tr]

        clf = make_clf(kind, balanced=balanced, max_depth=max_depth)
        clf.fit(X_tr, y_tr)
        p_te = predict_proba_aligned(clf, X_te, CANONICAL_6)
        oof_proba[te] = p_te
        oof_pred[te] = np.array([CANONICAL_6[i] for i in np.argmax(p_te, axis=1)], dtype=object)

        if compute_r5:
            inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + fold)
            inner_proba = np.zeros((len(tr), 6), dtype=float)
            for itr, ite in inner_cv.split(X_tr, y_tr, cell_slides[tr]):
                ic = make_clf(kind, balanced=balanced, max_depth=max_depth)
                ic.fit(X_tr.iloc[itr], y_tr[itr])
                inner_proba[ite] = predict_proba_aligned(ic, X_tr.iloc[ite], CANONICAL_6)

            tr_slides = sorted(set(cell_slides[tr]))
            tr_gt = np.array([slide_gt_6[s] for s in tr_slides], dtype=object)
            best_p = _fit_r5_6_params(inner_proba, cell_slides[tr], tr_slides, tr_gt)

            te_slides = sorted(set(cell_slides[te]))
            te_stats = _prepare_slide_prob_stats_6(p_te, cell_slides[te], te_slides)
            te_pred_idx = _apply_r5_6_params(te_stats, best_p)
            for s_name, idx_val in zip(te_slides, te_pred_idx):
                r5_slide_preds[s_name] = CANONICAL_6[int(idx_val)]

    return {
        "cell_pred": oof_pred,
        "cell_proba": oof_proba,
        "slide_r1": aggregate_slide_r1(oof_pred, cell_slides, slide_order, CANONICAL_6),
        "slide_r5": np.array([r5_slide_preds[s] for s in slide_order], dtype=object) if compute_r5 else None,
    }


def run_hier_6_cv(
    X: pd.DataFrame,
    y6: np.ndarray,
    cell_slides: np.ndarray,
    slide_order: List[str],
    slide_gt_6: Dict[str, str],
    s1_kind: str,
    s1_bal: bool,
    s1_depth: Optional[int],
    s2_kind: str,
    s2_bal: bool,
    s2_depth: Optional[int],
    compute_r5: bool = True,
) -> Dict[str, Any]:
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    n = len(X)
    oof_hard = np.empty(n, dtype=object)
    oof_soft = np.empty(n, dtype=object)
    oof_p_hard = np.zeros((n, 6), dtype=float)
    oof_p_soft = np.zeros((n, 6), dtype=float)
    r5_hard_slides: Dict[str, str] = {}
    r5_soft_slides: Dict[str, str] = {}
    fold0_models = None

    for fold, (tr, te) in enumerate(outer_cv.split(X, y6, cell_slides)):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr = y6[tr]

        m1, m_med, m_alt = _fit_hier_pair(X_tr, y_tr, s1_kind, s1_bal, s1_depth, s2_kind, s2_bal, s2_depth)
        if fold == 0:
            fold0_models = (m1, m_med, m_alt)

        pred_h, p_h, pred_s, p_s = _predict_hier_probs(m1, m_med, m_alt, X_te)
        oof_hard[te] = pred_h
        oof_p_hard[te] = p_h
        oof_soft[te] = pred_s
        oof_p_soft[te] = p_s

        if compute_r5:
            inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + fold)
            in_ph = np.zeros((len(tr), 6), dtype=float)
            in_ps = np.zeros((len(tr), 6), dtype=float)
            for itr, ite in inner_cv.split(X_tr, y_tr, cell_slides[tr]):
                im1, im_med, im_alt = _fit_hier_pair(
                    X_tr.iloc[itr], y_tr[itr], s1_kind, s1_bal, s1_depth, s2_kind, s2_bal, s2_depth
                )
                _, iph, _, ips = _predict_hier_probs(im1, im_med, im_alt, X_tr.iloc[ite])
                in_ph[ite] = iph
                in_ps[ite] = ips

            tr_slides = sorted(set(cell_slides[tr]))
            tr_gt = np.array([slide_gt_6[s] for s in tr_slides], dtype=object)
            te_slides = sorted(set(cell_slides[te]))

            bp_h = _fit_r5_6_params(in_ph, cell_slides[tr], tr_slides, tr_gt)
            te_stats_h = _prepare_slide_prob_stats_6(p_h, cell_slides[te], te_slides)
            for s_name, idx_val in zip(te_slides, _apply_r5_6_params(te_stats_h, bp_h)):
                r5_hard_slides[s_name] = CANONICAL_6[int(idx_val)]

            bp_s = _fit_r5_6_params(in_ps, cell_slides[tr], tr_slides, tr_gt)
            te_stats_s = _prepare_slide_prob_stats_6(p_s, cell_slides[te], te_slides)
            for s_name, idx_val in zip(te_slides, _apply_r5_6_params(te_stats_s, bp_s)):
                r5_soft_slides[s_name] = CANONICAL_6[int(idx_val)]

    return {
        "hard_cell_pred": oof_hard,
        "hard_cell_proba": oof_p_hard,
        "hard_slide_r1": aggregate_slide_r1(oof_hard, cell_slides, slide_order, CANONICAL_6),
        "hard_slide_r5": np.array([r5_hard_slides[s] for s in slide_order], dtype=object) if compute_r5 else None,
        "soft_cell_pred": oof_soft,
        "soft_cell_proba": oof_p_soft,
        "soft_slide_r1": aggregate_slide_r1(oof_soft, cell_slides, slide_order, CANONICAL_6),
        "soft_slide_r5": np.array([r5_soft_slides[s] for s in slide_order], dtype=object) if compute_r5 else None,
        "fold0_models": fold0_models,
    }


def run_h2a_from_s1(
    s1_cell_pred_3a: np.ndarray,
    cells_df: pd.DataFrame,
    slide_order: List[str],
) -> Dict[str, Any]:
    """H2a: Estágio 1 ML OOF + Estágio 2 pelos critérios determinísticos exatos do motor."""
    n = len(cells_df)
    cell_pred_s2 = np.empty(n, dtype=object)

    # Pré-computa mapeamento do motor para Media e Alta
    motor_media = np.array([motor_intra_media_cell(cells_df.iloc[i]) for i in range(n)], dtype=object)
    motor_alta = np.array([motor_intra_alta_cell(cells_df.iloc[i]) for i in range(n)], dtype=object)

    cell_pred_s2[s1_cell_pred_3a == "Baixa"] = "NILM"
    m_mask = s1_cell_pred_3a == "Media"
    a_mask = s1_cell_pred_3a == "Alta"
    cell_pred_s2[m_mask] = motor_media[m_mask]
    cell_pred_s2[a_mask] = motor_alta[a_mask]

    cell_pred_r5 = apply_motor_r5_on_cells_df(cells_df, cell_pred_s2)
    cell_slides = cells_df["slide_id"].values
    slide_r1_s2 = aggregate_slide_r1(cell_pred_s2, cell_slides, slide_order, CANONICAL_6)
    slide_r5_motor = aggregate_slide_r1(cell_pred_r5, cell_slides, slide_order, CANONICAL_6)

    return {
        "cell_pred_s2": cell_pred_s2,
        "cell_pred_r5": cell_pred_r5,
        "slide_r1": slide_r1_s2,
        "slide_r5_motor": slide_r5_motor,
    }


def run_h2b_cv(
    X: pd.DataFrame,
    y6: np.ndarray,
    motor_s2_pred_6: np.ndarray,
    cell_slides: np.ndarray,
    slide_order: List[str],
    slide_gt_6: Dict[str, str],
    s2_kind: str,
    s2_bal: bool,
    s2_depth: Optional[int],
    compute_r5: bool = True,
) -> Dict[str, Any]:
    """H2b: Estágio 1 pelas macro-fronteiras do motor (3A) + Estágio 2 especializado OOF."""
    motor_s1_3a = np.array([SCHEME_3A[v] for v in motor_s2_pred_6], dtype=object)
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    n = len(X)
    oof_pred = np.empty(n, dtype=object)
    oof_proba = np.zeros((n, 6), dtype=float)
    r5_slides: Dict[str, str] = {}

    def _fit_and_pred_s2(X_tr_f: pd.DataFrame, y6_tr_f: np.ndarray, X_te_f: pd.DataFrame, m_s1_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        y3_tr_f = np.array([SCHEME_3A[v] for v in y6_tr_f], dtype=object)
        m_med = make_clf(s2_kind, balanced=s2_bal, max_depth=s2_depth)
        m_med.fit(X_tr_f.iloc[y3_tr_f == "Media"], y6_tr_f[y3_tr_f == "Media"])
        m_alt = make_clf(s2_kind, balanced=s2_bal, max_depth=s2_depth)
        m_alt.fit(X_tr_f.iloc[y3_tr_f == "Alta"], y6_tr_f[y3_tr_f == "Alta"])

        pm = predict_proba_aligned(m_med, X_te_f, MEDIA_3A_CLASSES)
        pa = predict_proba_aligned(m_alt, X_te_f, ALTA_3A_CLASSES)

        p6 = np.zeros((len(X_te_f), 6), dtype=float)
        pred = np.empty(len(X_te_f), dtype=object)
        b_m = m_s1_te == "Baixa"
        m_m = m_s1_te == "Media"
        a_m = m_s1_te == "Alta"
        pred[b_m] = "NILM"
        p6[b_m, 0] = 1.0
        if m_m.any():
            pred[m_m] = np.array([MEDIA_3A_CLASSES[i] for i in np.argmax(pm[m_m], axis=1)], dtype=object)
            p6[m_m, 1] = pm[m_m, 0]
            p6[m_m, 2] = pm[m_m, 1]
        if a_m.any():
            pred[a_m] = np.array([ALTA_3A_CLASSES[i] for i in np.argmax(pa[a_m], axis=1)], dtype=object)
            p6[a_m, 3] = pa[a_m, 0]
            p6[a_m, 4] = pa[a_m, 1]
            p6[a_m, 5] = pa[a_m, 2]
        return pred, p6

    for fold, (tr, te) in enumerate(outer_cv.split(X, y6, cell_slides)):
        pred_te, p6_te = _fit_and_pred_s2(X.iloc[tr], y6[tr], X.iloc[te], motor_s1_3a[te])
        oof_pred[te] = pred_te
        oof_proba[te] = p6_te

        if compute_r5:
            inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + fold)
            in_p6 = np.zeros((len(tr), 6), dtype=float)
            for itr, ite in inner_cv.split(X.iloc[tr], y6[tr], cell_slides[tr]):
                _, ip6 = _fit_and_pred_s2(
                    X.iloc[tr].iloc[itr], y6[tr][itr], X.iloc[tr].iloc[ite], motor_s1_3a[tr][ite]
                )
                in_p6[ite] = ip6
            tr_slides = sorted(set(cell_slides[tr]))
            tr_gt = np.array([slide_gt_6[s] for s in tr_slides], dtype=object)
            bp = _fit_r5_6_params(in_p6, cell_slides[tr], tr_slides, tr_gt, fix_macro_to_argmax=True)

            te_slides = sorted(set(cell_slides[te]))
            te_stats = _prepare_slide_prob_stats_6(p6_te, cell_slides[te], te_slides)
            for s_name, idx_val in zip(te_slides, _apply_r5_6_params(te_stats, bp)):
                r5_slides[s_name] = CANONICAL_6[int(idx_val)]

    return {
        "cell_pred": oof_pred,
        "cell_proba": oof_proba,
        "slide_r1": aggregate_slide_r1(oof_pred, cell_slides, slide_order, CANONICAL_6),
        "slide_r5": np.array([r5_slides[s] for s in slide_order], dtype=object) if compute_r5 else None,
    }


# ==============================================================================
# FORMATAÇÃO DE TABELAS COMPARATIVAS
# ==============================================================================

def format_3class_row(
    name: str,
    y_true_3: np.ndarray,
    y_pred_3: np.ndarray,
) -> Tuple[str, Dict[str, Any]]:
    m = compute_metrics(y_true_3, y_pred_3, MACRO_3)
    fn_alta = int(np.sum((y_true_3 == "Alta") & (y_pred_3 != "Alta")))
    n_alta = int(np.sum(y_true_3 == "Alta"))
    fn_rate = (fn_alta / n_alta * 100.0) if n_alta > 0 else 0.0
    row = (
        f"  {name:<36} | {m['acc']*100:>6.2f}% | {m['bacc']*100:>6.2f}% | "
        f"{m['macro_f1']*100:>6.2f}% | {m['weighted_f1']*100:>6.2f}% | {m['qwk']:>6.4f} | {m['mcc']:>6.4f} | "
        f"{m['per_class']['Baixa']['f1']*100:>5.1f}% | {m['per_class']['Media']['f1']*100:>5.1f}% | "
        f"{m['per_class']['Alta']['f1']*100:>5.1f}% | {fn_alta:>3d}/{n_alta:<4d} ({fn_rate:>5.2f}%)"
    )
    return row, m


def print_3class_table(title: str, entries: List[Tuple[str, np.ndarray, np.ndarray]]) -> Dict[str, Dict[str, Any]]:
    print(f"\n  [{title}]")
    hdr = (
        f"  {'Modelo / Regime':<36} | {'Acc':>7} | {'BalAcc':>7} | {'MacF1':>7} | {'WgtF1':>7} | "
        f"{'QWK3':>6} | {'MCC':>6} | {'F1_Bx':>6} | {'F1_Md':>6} | {'F1_Al':>6} | {'FN_Alta':>17}"
    )
    sep = "  " + "-" * (len(hdr) - 2)
    print(sep)
    print(hdr)
    print(sep)
    metrics_map: Dict[str, Dict[str, Any]] = {}
    for name, yt, yp in entries:
        line, m = format_3class_row(name, yt, yp)
        print(line)
        metrics_map[name] = m
    print(sep)
    return metrics_map


def print_6class_comparison_table(
    title: str,
    entries: List[Tuple[str, np.ndarray, np.ndarray]],
) -> Dict[str, Dict[str, Any]]:
    print(f"\n  [{title}]")
    hdr = (
        f"  {'Modelo / Regime':<34} | {'Acc6':>6} | {'BAcc6':>6} | {'MF1_6':>6} | {'WF1_6':>6} | {'QWK6':>6} | "
        f"{'Acc3A':>6} | {'MF1_3A':>6} | {'QWK3A':>6} | {'IntraErr':>8} | {'InterErr':>8} | {'FN_Alta':>14} | "
        f"{'S/E >=ASC-US':>13} | {'S/E >=ASC-H':>13}"
    )
    sep = "  " + "-" * (len(hdr) - 2)
    print(sep)
    print(hdr)
    print(sep)
    out: Dict[str, Dict[str, Any]] = {}
    for name, yt6, yp6 in entries:
        m6 = compute_metrics(yt6, yp6, CANONICAL_6)
        yt3 = np.array([SCHEME_3A[v] for v in yt6], dtype=object)
        yp3 = np.array([SCHEME_3A[v] for v in yp6], dtype=object)
        m3 = compute_metrics(yt3, yp3, MACRO_3)
        dec = decompose_6_vs_3_errors(yt6, yp6, SCHEME_3A)
        cuts = compute_clinical_cutoffs(yt6, yp6)
        c_ascus = cuts[0]
        c_asch = cuts[2]
        fn_str = f"{dec['fn_alta_total']:>3d}/{dec['n_true_alta']:<4d}({dec['fn_alta_rate']*100:>4.1f}%)"
        se1 = f"{c_ascus['sens']*100:>5.1f}/{c_ascus['spec']*100:>5.1f}%"
        se3 = f"{c_asch['sens']*100:>5.1f}/{c_asch['spec']*100:>5.1f}%"
        print(
            f"  {name:<34} | {m6['acc']*100:>5.2f}% | {m6['bacc']*100:>5.2f}% | {m6['macro_f1']*100:>5.2f}% | "
            f"{m6['weighted_f1']*100:>5.2f}% | {m6['qwk']:>6.4f} | "
            f"{m3['acc']*100:>5.2f}% | {m3['macro_f1']*100:>5.2f}% | {m3['qwk']:>6.4f} | "
            f"{dec['intra_rate_total']*100:>7.2f}% | {dec['inter_rate_total']*100:>7.2f}% | {fn_str:<14} | "
            f"{se1:<13} | {se3:<13}"
        )
        out[name] = {"m6": m6, "m3": m3, "dec": dec, "cuts": cuts}
    print(sep)
    return out


# ==============================================================================
# PIPELINE EXPERIMENTAL PRINCIPAL
# ==============================================================================

def main() -> None:
    t_start = time.time()
    cells, slides, nuc = load_and_audit_data()
    print_data_audit(cells, slides, nuc)

    slide_order = list(slides["slide_id"].values)
    cell_slides = cells["slide_id"].values
    y6_cell = cells["cric_canonical_class"].values
    y6_slide = slides["cric_gt_max_class"].values
    slide_gt_6_map = dict(zip(slides["slide_id"], slides["cric_gt_max_class"]))

    motor_s2_cell = cells["engine_stage2_cell_class"].values
    motor_s3_cell = cells["engine_stage3_cell_class"].values
    motor_slide = slides["engine_predicted_class"].values
    motor_s2_slide = aggregate_slide_r1(motor_s2_cell, cell_slides, slide_order, CANONICAL_6)

    # --------------------------------------------------------------------------
    # SEÇÃO 1: REGIME R1 — MOTOR ATUAL PLANO (6 CLASSES)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("  SEÇÃO 1 — REGIME R1: MOTOR ATUAL PLANO (6 CLASSES BETHESDA)")
    print("=" * 110)
    m_r1_s2 = compute_metrics(y6_cell, motor_s2_cell, CANONICAL_6)
    m_r1_s3 = compute_metrics(y6_cell, motor_s3_cell, CANONICAL_6)
    m_r1_sl = compute_metrics(y6_slide, motor_slide, CANONICAL_6)

    print_6class_comparison_table(
        "R1 — Resumo do Motor Atual (6 classes + Visão 3A colapsada)",
        [
            ("Motor Célula Stage 2 (N=3.224)", y6_cell, motor_s2_cell),
            ("Motor Célula Stage 3 (N=3.224)", y6_cell, motor_s3_cell),
            ("Motor Lâmina Stage 2 R1 (N=400)", y6_slide, motor_s2_slide),
            ("Motor Lâmina R5 Atual (N=400)", y6_slide, motor_slide),
        ],
    )
    print_confusion_matrix(m_r1_s2, "Matriz 6x6 — R1 Célula Stage 2 (N=3.224)")
    print_per_class_table(m_r1_s2, "Por Classe — R1 Célula Stage 2")
    print_cutoffs_table(compute_clinical_cutoffs(y6_cell, motor_s2_cell), "Cortes Clínicos — R1 Célula Stage 2")

    print_confusion_matrix(m_r1_s3, "Matriz 6x6 — R1 Célula Stage 3 (N=3.224)")
    print_confusion_matrix(m_r1_sl, "Matriz 6x6 — R1 Lâmina (N=400)")
    print_per_class_table(m_r1_sl, "Por Classe — R1 Lâmina (N=400)")
    print_cutoffs_table(compute_clinical_cutoffs(y6_slide, motor_slide), "Cortes Clínicos — R1 Lâmina (N=400)")

    # --------------------------------------------------------------------------
    # SEÇÃO 2: REGIME R2a — MOTOR COLAPSADO 3 CLASSES (3A e 3B) + DECOMPOSIÇÃO
    # --------------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("  SEÇÃO 2 — REGIME R2a: MOTOR ATUAL COLAPSADO PARA 3 CLASSES (3A e 3B) E DECOMPOSIÇÃO DE ERROS")
    print("=" * 110)

    for sname, smap in [("ESQUEMA 3A (INCA/ASCCP: Baixa={NILM}, Media={ASC-US,LSIL}, Alta={ASC-H,HSIL,CEC})", SCHEME_3A),
                        ("ESQUEMA 3B (Sensibilidade: Baixa={NILM,ASC-US}, Media={LSIL,ASC-H}, Alta={HSIL,CEC})", SCHEME_3B)]:
        print(f"\n  >>> {sname}")
        yt_c3 = np.array([smap[v] for v in y6_cell], dtype=object)
        p_s2_3 = np.array([smap[v] for v in motor_s2_cell], dtype=object)
        p_s3_3 = np.array([smap[v] for v in motor_s3_cell], dtype=object)
        yt_s3 = np.array([smap[v] for v in y6_slide], dtype=object)
        p_sl_3 = np.array([smap[v] for v in motor_slide], dtype=object)

        r2a_res = print_3class_table(
            f"R2a Métricas 3 Classes ({sname[:10]})",
            [
                ("R2a Célula Stage 2 (N=3.224)", yt_c3, p_s2_3),
                ("R2a Célula Stage 3 (N=3.224)", yt_c3, p_s3_3),
                ("R2a Lâmina Motor (N=400)", yt_s3, p_sl_3),
            ],
        )
        print_confusion_matrix(r2a_res["R2a Célula Stage 2 (N=3.224)"], f"Matriz 3x3 — R2a Célula Stage 2 ({sname[:10]})")
        if sname.startswith("ESQUEMA 3B"):
            print_confusion_matrix(r2a_res["R2a Célula Stage 3 (N=3.224)"], f"Matriz 3x3 — R2a Célula Stage 3 ({sname[:10]})")
        print_confusion_matrix(r2a_res["R2a Lâmina Motor (N=400)"], f"Matriz 3x3 — R2a Lâmina Motor ({sname[:10]})")

        print_error_decomposition(
            decompose_6_vs_3_errors(y6_cell, motor_s2_cell, smap),
            f"Decomposição de Erros 6c -> {sname[:10]} — Célula Stage 2 (N=3.224)",
        )
        print_error_decomposition(
            decompose_6_vs_3_errors(y6_cell, motor_s3_cell, smap),
            f"Decomposição de Erros 6c -> {sname[:10]} — Célula Stage 3 (N=3.224)",
        )
        print_error_decomposition(
            decompose_6_vs_3_errors(y6_slide, motor_slide, smap),
            f"Decomposição de Erros 6c -> {sname[:10]} — Lâmina (N=400)",
        )

    # --------------------------------------------------------------------------
    # PREPARO DAS MATRIZES DE FEATURES F9 E F_enr
    # --------------------------------------------------------------------------
    X_f9 = cells[F9_COLS].copy()
    X_fenr = cells[F_ENR_COLS].copy()

    # --------------------------------------------------------------------------
    # SEÇÃO 3: REGIME R2b — CLASSIFICADORES NATIVOS 3-CLASSES (OOF, ZERO LEAKAGE)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("  SEÇÃO 3 — REGIME R2b: MODELOS NATIVOS 3-CLASSES (OOF 5-FOLD POR slide_id, ZERO LEAKAGE)")
    print("=" * 110)

    r2b_store: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    native_specs: List[Tuple[str, str, bool, Optional[int], bool]] = [
        ("DT3", "DT", False, 3, False),
        ("DT3-bal", "DT", True, 3, False),
        ("DT4", "DT", False, 4, True),
        ("DT4-bal", "DT", True, 4, True),
        ("RF", "RF", False, 12, True),
        ("RF-bal", "RF", True, 12, True),
        ("HGB", "HGB", False, 5, True),
        ("HGB-bal", "HGB", True, 5, True),
    ]

    for fset_name, X_mat in [("F9", X_f9), ("F_enr", X_fenr)]:
        for sch_name, smap in [("3A", SCHEME_3A), ("3B", SCHEME_3B)]:
            y3_cell = np.array([smap[v] for v in y6_cell], dtype=object)
            y3_slide = np.array([smap[v] for v in y6_slide], dtype=object)
            sl_gt_3 = {s: smap[c] for s, c in slide_gt_6_map.items()}

            cell_entries: List[Tuple[str, np.ndarray, np.ndarray]] = [
                ("Baseline R2a Motor S2", y3_cell, np.array([smap[v] for v in motor_s2_cell], dtype=object)),
                ("Baseline R2a Motor S3", y3_cell, np.array([smap[v] for v in motor_s3_cell], dtype=object)),
            ]
            slide_entries: List[Tuple[str, np.ndarray, np.ndarray]] = [
                ("Baseline R2a Motor Lâmina", y3_slide, np.array([smap[v] for v in motor_slide], dtype=object)),
            ]

            for mname, kind, bal, depth, do_r5 in native_specs:
                # Em F_enr, mantemos os modelos centrais (DT4, DT4-bal, RF, RF-bal, HGB, HGB-bal)
                if fset_name == "F_enr" and mname in ("DT3", "DT3-bal"):
                    continue
                res = run_3class_cv(
                    X_mat, y3_cell, y6_cell, cell_slides, slide_order, sl_gt_3,
                    kind=kind, balanced=bal, max_depth=depth, compute_r5=do_r5,
                )
                r2b_store[(fset_name, sch_name, mname)] = res
                cell_entries.append((f"{mname} ({fset_name})", y3_cell, res["cell_pred"]))
                slide_entries.append((f"{mname} [R1 max]", y3_slide, res["slide_r1"]))
                if res["slide_r5"] is not None:
                    slide_entries.append((f"{mname} [R5 OOF]", y3_slide, res["slide_r5"]))

            c_met = print_3class_table(f"R2b Nível Celular OOF (N=3.224) — {fset_name} | Esquema {sch_name}", cell_entries)
            s_met = print_3class_table(f"R2b Nível Lâmina OOF (N=400) — {fset_name} | Esquema {sch_name}", slide_entries)

            if fset_name == "F9" and sch_name == "3A":
                print_confusion_matrix(c_met["HGB (F9)"], "Matriz 3x3 — R2b Nativo HGB 3A Célula (F9)")
                print_confusion_matrix(s_met["HGB [R5 OOF]"], "Matriz 3x3 — R2b Nativo HGB 3A Lâmina [R5 OOF] (F9)")
                print("\n  [Regras Extraídas (Fold 0) — R2b Nativo 3A DT4 (F9)]")
                print(extract_tree_rules(r2b_store[("F9", "3A", "DT4")]["fold0_model"], F9_COLS))

    # --------------------------------------------------------------------------
    # SEÇÃO 4: REGIME R3 — ARQUITETURA HIERÁRQUICA 2-ESTÁGIOS (3A -> 6 CLASSES)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("  SEÇÃO 4 — REGIME R3: ARQUITETURA HIERÁRQUICA 2-ESTÁGIOS (3A -> 6 CLASSES) VS. PLANO 6-CLASSES E MOTOR R1")
    print("=" * 110)

    for fset_name, X_mat, feat_cols in [("F9", X_f9, F9_COLS), ("F_enr", X_fenr, F_ENR_COLS)]:
        print(f"\n  ==================== FEATURE SET: {fset_name} ({len(feat_cols)} features) ====================")

        # Planos 6-classes
        flat_dt4 = run_flat6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "DT", False, 4, compute_r5=True)
        flat_dt4_b = run_flat6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "DT", True, 4, compute_r5=True)
        flat_rf = run_flat6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "RF", False, 12, compute_r5=True)
        flat_rf_b = run_flat6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "RF", True, 12, compute_r5=True)
        flat_hgb = run_flat6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "HGB", False, 5, compute_r5=True)
        flat_hgb_b = run_flat6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "HGB", True, 5, compute_r5=True)

        # H1: Hierárquico de árvores rasas
        h1_dt3 = run_hier_6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "DT", False, 3, "DT", False, 3, compute_r5=True)
        h1_dt3_b = run_hier_6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "DT", True, 3, "DT", True, 3, compute_r5=True)
        h1_dt4 = run_hier_6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "DT", False, 4, "DT", False, 3, compute_r5=True)
        h1_dt4_b = run_hier_6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "DT", True, 4, "DT", True, 3, compute_r5=True)

        # H2a: Estágio 1 ML OOF (reutilizando R2b 3A!) + Estágio 2 pelos critérios exatos do Motor
        h2a_dt4 = run_h2a_from_s1(r2b_store[(fset_name, "3A", "DT4")]["cell_pred"], cells, slide_order)
        h2a_rf = run_h2a_from_s1(r2b_store[(fset_name, "3A", "RF")]["cell_pred"], cells, slide_order)
        h2a_hgb = run_h2a_from_s1(r2b_store[(fset_name, "3A", "HGB")]["cell_pred"], cells, slide_order)

        # H2b: Estágio 1 pelas macro-fronteiras do Motor + Estágio 2 especializado OOF
        h2b_dt3 = run_h2b_cv(X_mat, y6_cell, motor_s2_cell, cell_slides, slide_order, slide_gt_6_map, "DT", False, 3, compute_r5=True)
        h2b_rf = run_h2b_cv(X_mat, y6_cell, motor_s2_cell, cell_slides, slide_order, slide_gt_6_map, "RF", False, 12, compute_r5=True)
        h2b_hgb = run_h2b_cv(X_mat, y6_cell, motor_s2_cell, cell_slides, slide_order, slide_gt_6_map, "HGB", False, 5, compute_r5=True)

        # H3: Hierárquico Ensemble 2-Estágios (hard & soft)
        h3_rf = run_hier_6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "RF", False, 12, "RF", False, 10, compute_r5=True)
        h3_rf_b = run_hier_6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "RF", True, 12, "RF", True, 10, compute_r5=True)
        h3_hgb = run_hier_6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "HGB", False, 5, "HGB", False, 4, compute_r5=True)
        h3_hgb_b = run_hier_6_cv(X_mat, y6_cell, cell_slides, slide_order, slide_gt_6_map, "HGB", True, 5, "HGB", True, 4, compute_r5=True)

        cell_comp_entries = [
            ("R1 Motor S2", y6_cell, motor_s2_cell),
            ("R1 Motor S3", y6_cell, motor_s3_cell),
            ("Flat6-DT4", y6_cell, flat_dt4["cell_pred"]),
            ("Flat6-DT4-bal", y6_cell, flat_dt4_b["cell_pred"]),
            ("H1-DT3 (hard)", y6_cell, h1_dt3["hard_cell_pred"]),
            ("H1-DT3-bal (hard)", y6_cell, h1_dt3_b["hard_cell_pred"]),
            ("H1-DT4 (hard)", y6_cell, h1_dt4["hard_cell_pred"]),
            ("H1-DT4-bal (hard)", y6_cell, h1_dt4_b["hard_cell_pred"]),
            ("H1-DT4 (soft)", y6_cell, h1_dt4["soft_cell_pred"]),
            ("H2a-DT4 (S1 DT4 + Motor S2)", y6_cell, h2a_dt4["cell_pred_s2"]),
            ("H2a-RF (S1 RF + Motor S2)", y6_cell, h2a_rf["cell_pred_s2"]),
            ("H2a-HGB (S1 HGB + Motor S2)", y6_cell, h2a_hgb["cell_pred_s2"]),
            ("H2a-HGB (S1 HGB + Motor R5)", y6_cell, h2a_hgb["cell_pred_r5"]),
            ("H2b-DT3 (Motor S1 + DT3 S2)", y6_cell, h2b_dt3["cell_pred"]),
            ("H2b-RF (Motor S1 + RF S2)", y6_cell, h2b_rf["cell_pred"]),
            ("H2b-HGB (Motor S1 + HGB S2)", y6_cell, h2b_hgb["cell_pred"]),
            ("Flat6-RF", y6_cell, flat_rf["cell_pred"]),
            ("Flat6-RF-bal", y6_cell, flat_rf_b["cell_pred"]),
            ("H3-RF (hard)", y6_cell, h3_rf["hard_cell_pred"]),
            ("H3-RF (soft)", y6_cell, h3_rf["soft_cell_pred"]),
            ("H3-RF-bal (hard)", y6_cell, h3_rf_b["hard_cell_pred"]),
            ("H3-RF-bal (soft)", y6_cell, h3_rf_b["soft_cell_pred"]),
            ("Flat6-HGB", y6_cell, flat_hgb["cell_pred"]),
            ("Flat6-HGB-bal", y6_cell, flat_hgb_b["cell_pred"]),
            ("H3-HGB (hard)", y6_cell, h3_hgb["hard_cell_pred"]),
            ("H3-HGB (soft)", y6_cell, h3_hgb["soft_cell_pred"]),
            ("H3-HGB-bal (hard)", y6_cell, h3_hgb_b["hard_cell_pred"]),
            ("H3-HGB-bal (soft)", y6_cell, h3_hgb_b["soft_cell_pred"]),
        ]
        cell_res = print_6class_comparison_table(
            f"R3 Comparativo Nível Celular (N=3.224 OOF) — {fset_name}", cell_comp_entries
        )

        slide_comp_entries = [
            ("R1 Motor Lâmina (Atual)", y6_slide, motor_slide),
            ("R1 Motor S2 R1 (sem R5)", y6_slide, motor_s2_slide),
            ("Flat6-DT4 [R1 max]", y6_slide, flat_dt4["slide_r1"]),
            ("Flat6-DT4 [R5 OOF]", y6_slide, flat_dt4["slide_r5"]),
            ("H1-DT4 (hard) [R1 max]", y6_slide, h1_dt4["hard_slide_r1"]),
            ("H1-DT4 (hard) [R5 OOF]", y6_slide, h1_dt4["hard_slide_r5"]),
            ("H1-DT4-bal (hard) [R1 max]", y6_slide, h1_dt4_b["hard_slide_r1"]),
            ("H1-DT4-bal (hard) [R5 OOF]", y6_slide, h1_dt4_b["hard_slide_r5"]),
            ("H2a-DT4 [R1 max]", y6_slide, h2a_dt4["slide_r1"]),
            ("H2a-DT4 [R5 motor]", y6_slide, h2a_dt4["slide_r5_motor"]),
            ("H2a-RF [R1 max]", y6_slide, h2a_rf["slide_r1"]),
            ("H2a-RF [R5 motor]", y6_slide, h2a_rf["slide_r5_motor"]),
            ("H2a-HGB [R1 max]", y6_slide, h2a_hgb["slide_r1"]),
            ("H2a-HGB [R5 motor]", y6_slide, h2a_hgb["slide_r5_motor"]),
            ("H2b-DT3 [R1 max]", y6_slide, h2b_dt3["slide_r1"]),
            ("H2b-DT3 [R5 OOF]", y6_slide, h2b_dt3["slide_r5"]),
            ("H2b-RF [R1 max]", y6_slide, h2b_rf["slide_r1"]),
            ("H2b-RF [R5 OOF]", y6_slide, h2b_rf["slide_r5"]),
            ("H2b-HGB [R1 max]", y6_slide, h2b_hgb["slide_r1"]),
            ("H2b-HGB [R5 OOF]", y6_slide, h2b_hgb["slide_r5"]),
            ("Flat6-RF [R1 max]", y6_slide, flat_rf["slide_r1"]),
            ("Flat6-RF [R5 OOF]", y6_slide, flat_rf["slide_r5"]),
            ("Flat6-RF-bal [R5 OOF]", y6_slide, flat_rf_b["slide_r5"]),
            ("H3-RF (hard) [R1 max]", y6_slide, h3_rf["hard_slide_r1"]),
            ("H3-RF (hard) [R5 OOF]", y6_slide, h3_rf["hard_slide_r5"]),
            ("H3-RF (soft) [R5 OOF]", y6_slide, h3_rf["soft_slide_r5"]),
            ("Flat6-HGB [R1 max]", y6_slide, flat_hgb["slide_r1"]),
            ("Flat6-HGB [R5 OOF]", y6_slide, flat_hgb["slide_r5"]),
            ("Flat6-HGB-bal [R5 OOF]", y6_slide, flat_hgb_b["slide_r5"]),
            ("H3-HGB (hard) [R1 max]", y6_slide, h3_hgb["hard_slide_r1"]),
            ("H3-HGB (hard) [R5 OOF]", y6_slide, h3_hgb["hard_slide_r5"]),
            ("H3-HGB (soft) [R5 OOF]", y6_slide, h3_hgb["soft_slide_r5"]),
            ("H3-HGB-bal (hard) [R5 OOF]", y6_slide, h3_hgb_b["hard_slide_r5"]),
        ]
        slide_res = print_6class_comparison_table(
            f"R3 Comparativo Nível Lâmina (N=400 OOF) — {fset_name}", slide_comp_entries
        )

        # Detalhes completos para os modelos-chave deste feature set
        if fset_name == "F9":
            m1_f0, mm_f0, ma_f0 = h1_dt4["fold0_models"]
            print("\n  [Regras Extraídas (Fold 0) — H1-DT4 Estágio 1 (3A: Baixa / Media / Alta, F9)]")
            print(extract_tree_rules(m1_f0, F9_COLS))
            print("  [Regras Extraídas (Fold 0) — H1-DT4 Estágio 2 Ramo Media (ASC-US vs LSIL, F9)]")
            print(extract_tree_rules(mm_f0, F9_COLS))
            print("  [Regras Extraídas (Fold 0) — H1-DT4 Estágio 2 Ramo Alta (ASC-H / HSIL / CEC, F9)]")
            print(extract_tree_rules(ma_f0, F9_COLS))

        for k_cell in ["Flat6-HGB", "H3-HGB (hard)", "H2a-HGB (S1 HGB + Motor S2)", "H2b-HGB (Motor S1 + HGB S2)", "H1-DT4 (hard)"]:
            print_confusion_matrix(cell_res[k_cell]["m6"], f"Matriz 6x6 Célula ({fset_name}) — {k_cell}")
            print_per_class_table(cell_res[k_cell]["m6"], f"Por Classe Célula ({fset_name}) — {k_cell}")

        for k_sl in ["Flat6-HGB [R5 OOF]", "H3-HGB (hard) [R5 OOF]", "H2a-HGB [R5 motor]", "H2b-HGB [R5 OOF]", "H1-DT4 (hard) [R5 OOF]"]:
            print_confusion_matrix(slide_res[k_sl]["m6"], f"Matriz 6x6 Lâmina ({fset_name}) — {k_sl}")
            print_cutoffs_table(slide_res[k_sl]["cuts"], f"Cortes Clínicos Lâmina ({fset_name}) — {k_sl}")

    # --------------------------------------------------------------------------
    # SEÇÃO 5: VERIFICAÇÃO DIRETA EM nucleos.csv (N=3.233, 400 IMAGENS)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 110)
    print("  SEÇÃO 5 — VERIFICAÇÃO COMPLEMENTAR DIRETA EM nucleos.csv (N=3.233 NÚCLEOS, 400 IMAGENS)")
    print("=" * 110)
    X_nuc = nuc[NUC_RAW_FEATURE_COLS].copy()
    y6_nuc = nuc["canonical_class"].values
    g_nuc = nuc["image"].values
    nuc_img_order = sorted(nuc["image"].unique())
    nuc_slide_gt_6 = (
        nuc.groupby("image")["canonical_class"]
        .apply(lambda s: max(s, key=lambda c: ORDINAL_6[c]))
        .to_dict()
    )
    y6_nuc_slide = np.array([nuc_slide_gt_6[img] for img in nuc_img_order], dtype=object)

    # 3A e 3B nativos direto em nucleos.csv (RF e DT4)
    for sch_name, smap in [("3A", SCHEME_3A), ("3B", SCHEME_3B)]:
        y3_nuc = np.array([smap[v] for v in y6_nuc], dtype=object)
        y3_nuc_sl = np.array([smap[v] for v in y6_nuc_slide], dtype=object)
        sl_gt_3 = {img: smap[c] for img, c in nuc_slide_gt_6.items()}
        r_dt4 = run_3class_cv(X_nuc, y3_nuc, y6_nuc, g_nuc, nuc_img_order, sl_gt_3, "DT", False, 4, compute_r5=False)
        r_rf = run_3class_cv(X_nuc, y3_nuc, y6_nuc, g_nuc, nuc_img_order, sl_gt_3, "RF", False, 12, compute_r5=False)
        print_3class_table(
            f"nucleos.csv Direto (N=3.233 núcleos) — Nativo {sch_name}",
            [
                ("DT4 Núcleos (N=3.233)", y3_nuc, r_dt4["cell_pred"]),
                ("RF Núcleos (N=3.233)", y3_nuc, r_rf["cell_pred"]),
                ("DT4 Imagens R1 max (N=400)", y3_nuc_sl, r_dt4["slide_r1"]),
                ("RF Imagens R1 max (N=400)", y3_nuc_sl, r_rf["slide_r1"]),
            ],
        )

    # Flat6 vs H3-RF (hard & soft) direto em nucleos.csv
    nuc_flat_rf = run_flat6_cv(X_nuc, y6_nuc, g_nuc, nuc_img_order, nuc_slide_gt_6, "RF", False, 12, compute_r5=False)
    nuc_h1_dt4 = run_hier_6_cv(X_nuc, y6_nuc, g_nuc, nuc_img_order, nuc_slide_gt_6, "DT", False, 4, "DT", False, 3, compute_r5=False)
    nuc_h3_rf = run_hier_6_cv(X_nuc, y6_nuc, g_nuc, nuc_img_order, nuc_slide_gt_6, "RF", False, 12, "RF", False, 10, compute_r5=False)
    print_6class_comparison_table(
        "nucleos.csv Direto — Comparativo Plano vs Hierárquico (Núcleos N=3.233 e Imagens N=400 R1 max)",
        [
            ("Núcleo H1-DT4 (hard)", y6_nuc, nuc_h1_dt4["hard_cell_pred"]),
            ("Núcleo Flat6-RF", y6_nuc, nuc_flat_rf["cell_pred"]),
            ("Núcleo H3-RF (hard)", y6_nuc, nuc_h3_rf["hard_cell_pred"]),
            ("Núcleo H3-RF (soft)", y6_nuc, nuc_h3_rf["soft_cell_pred"]),
            ("Imagem Flat6-RF [R1 max]", y6_nuc_slide, nuc_flat_rf["slide_r1"]),
            ("Imagem H3-RF (hard) [R1 max]", y6_nuc_slide, nuc_h3_rf["hard_slide_r1"]),
            ("Imagem H3-RF (soft) [R1 max]", y6_nuc_slide, nuc_h3_rf["soft_slide_r1"]),
        ],
    )

    elapsed = time.time() - t_start
    print(f"\n[CONCLUÍDO] Execução integral finalizada em {elapsed:.2f}s sem vazamento de dados (5-fold StratifiedGroupKFold por slide_id).")


if __name__ == "__main__":
    main()
