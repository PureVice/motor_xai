"""
Validação do módulo extract.py no dataset CRIC Cervix (cric-export).

Uso:
    python tests/test_extract_cric.py                      # teste de sanidade (40 imagens, mpp=0.228)
    python tests/test_extract_cric.py --n-images 30        # N imagens estratificadas
    python tests/test_extract_cric.py --all                # todas as 400 imagens
    python tests/test_extract_cric.py --mpp 0              # sem calibração espacial (em pixels)
    python tests/test_extract_cric.py --out minha_pasta    # pasta de saída customizada

Baterias de teste (ver docs/relatorios/validacao-cric.md):
  T1. Invariantes matemáticos (sem NaN/Inf, áreas/perímetros > 0, solidez em (0,1], OD/CV >= 0, N/C <= 1)
  T2. Conservação de contagem (todo polígono do CRIC vira exatamente 1 citoplasma/núcleo no extract.py)
  T3. Pareamento núcleo<->citoplasma comparado com o cell_id oficial do CRIC
  T4. Contrato JSON (SlideInputData, pydantic) e execução do motor_xai
  T5. Coerência biológica: estatísticas por classe Bethesda, Kruskal-Wallis, Spearman e AUC

Saídas (pasta --out):
  imagens_selecionadas.csv, nucleos.csv, imagens.csv, estatisticas_features.csv,
  resumo.json e relatorio.txt (cópia do console)
"""

from pathlib import Path
import argparse
import gc
import json
import math
import sys
import tempfile
import time
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extract import (
    Patch,
    get_motor_xai_engine,
    resolve_motor_xai_dir,
    run_motor_xai,
    validate_slide_input_payload,
)
from scripts.cric_io import (
    CLASS_ORDER,
    CRIC_DIR,
    CRIC_MPP,
    HIGH_GRADE,
    SEVERITY,
    load_cric_polygons,
    select_stratified_images,
    to_builtin,
    write_yolo_label_file,
)

GT_NUC_MATCH_TOL_PX = 5.0   # tolerância para casar núcleo extraído <-> núcleo do CRIC
GT_CYTO_MATCH_TOL_PX = 1.0  # tolerância para casar citoplasma extraído <-> citoplasma do CRIC

FEATURES = [
    # (coluna, descrição, sentido esperado nas lesões: +1 aumenta, -1 diminui, 0 sem hipótese)
    ("nc_ratio", "Razão N/C (D2)", +1),
    ("nuc_area", "Área nuclear", +1),
    ("cel_area", "Área celular", -1),
    ("od", "Densidade óptica média (hipercromasia)", +1),
    ("iod", "Massa óptica integrada (D8)", +1),
    ("cv_od", "CV da densidade óptica", 0),
    ("entropy", "Entropia da cromatina (M4)", 0),
    ("nuc_irregularity", "Irregularidade nuclear (D4)", +1),
    ("nuc_circularity", "Circularidade nuclear", -1),
    ("halo", "Halo perinuclear (D7)", 0),
]


class Tee:
    """Duplica o stdout para um arquivo (relatorio.txt)."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


def is_finite_number(val) -> bool:
    if isinstance(val, (int, float, np.number)):
        return math.isfinite(float(val))
    return True


def feature_statistics(matched_df: pd.DataFrame) -> pd.DataFrame:
    """
    Para cada feature:
      - Kruskal-Wallis entre as classes presentes (H, p): as distribuições diferem?
      - Spearman (rho, p) entre a feature e a gravidade ordinal (Normal=0 ... Carcinoma=5)
      - AUC Normal vs alto grau (ASC-H + HSIL + Carcinoma): probabilidade de uma célula de
        alto grau ter valor maior que uma Normal (0.5 = sem separação; 1.0/0.0 = separação total)
    """
    rows = []
    sev = matched_df["bethesda_class"].map(SEVERITY)
    for col, desc, expected in FEATURES:
        sub = matched_df[[col, "bethesda_class"]].copy()
        sub["sev"] = sev
        sub = sub[np.isfinite(sub[col].astype(float))]
        groups = [g[col].to_numpy(float) for _, g in sub.groupby("bethesda_class") if len(g) >= 2]
        h, p_kw = stats.kruskal(*groups) if len(groups) >= 2 else (float("nan"), float("nan"))
        rho, p_sp = stats.spearmanr(sub[col], sub["sev"]) if len(sub) > 2 else (float("nan"), float("nan"))
        normal = sub.loc[sub["bethesda_class"] == "Normal", col].to_numpy(float)
        high = sub.loc[sub["bethesda_class"].isin(HIGH_GRADE), col].to_numpy(float)
        if len(normal) and len(high):
            u = stats.mannwhitneyu(high, normal, alternative="two-sided").statistic
            auc = float(u / (len(high) * len(normal)))
        else:
            auc = float("nan")
        if expected == 0 or not np.isfinite(rho):
            verdict = "sem hipótese"
        else:
            verdict = "confirma" if np.sign(rho) == expected and p_sp < 0.05 else "NÃO confirma"
        rows.append({"feature": col, "descricao": desc, "n": len(sub),
                     "kruskal_H": h, "kruskal_p": p_kw, "spearman_rho": rho, "spearman_p": p_sp,
                     "auc_normal_vs_alto_grau": auc,
                     "sentido_esperado": {1: "aumenta", -1: "diminui", 0: "-"}[expected],
                     "hipotese": verdict})
    return pd.DataFrame(rows)


def run_validation(n_images=40, out_dir=None, mpp=CRIC_MPP, standalone=False):
    label = "TODAS AS" if n_images is None else str(n_images)
    suffix = f"_mpp{str(mpp).replace('.', '')}" if mpp else ""
    out_dir = Path(out_dir or (ROOT / f"resultados_testes/completo{suffix}" if n_images is None
                               else ROOT / f"resultados_testes/sanidade_{n_images}{suffix}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    tee = Tee(out_dir / "relatorio.txt")
    sys.stdout = tee
    try:
        _run(n_images, label, out_dir, mpp=mpp, standalone=standalone)
    finally:
        sys.stdout = tee.stdout
        tee.close()


def _run(n_images, label, out_dir, mpp=CRIC_MPP, standalone=False):
    engine_available = (not standalone) and (resolve_motor_xai_dir() is not None)
    SlideInputData = None
    if engine_available:
        try:
            get_motor_xai_engine()  # coloca engine_pipeline/ no sys.path para validação cruzada opcional
            from schemas.models import SlideInputData as _SlideInputData
            SlideInputData = _SlideInputData
        except Exception as e:
            print(f"[AVISO] engine_pipeline indisponível ({e}); executando validação em modo standalone.")
            engine_available = False

    area_unit = "µm²" if mpp else "px²"
    print("=" * 85)
    print(f" VALIDAÇÃO DO EXTRACT.PY NO DATASET CRIC ({label} IMAGENS ESTRATIFICADAS)")
    print("=" * 85)
    print(
        f"Data/hora: {time.strftime('%Y-%m-%d %H:%M:%S')}  |  mpp: {mpp} µm/px ({area_unit})  |  "
        f"engine_pipeline: {'ativo' if engine_available else 'standalone (desacoplado)'}  |  Saída: {out_dir}"
    )

    t0 = time.time()
    cyto_df, nuc_df = load_cric_polygons()
    selected_images = select_stratified_images(cyto_df, target_total=n_images)
    print(f"-> {len(selected_images)} imagens selecionadas.")

    cyto_sub = cyto_df[cyto_df["image_filename"].isin(selected_images)]
    nuc_sub = nuc_df[nuc_df["image_filename"].isin(selected_images)]

    # composição do subconjunto (antes de rodar o extract.py)
    sel_meta = cyto_sub.drop_duplicates(subset=["image_filename", "cell_id"])
    comp = (sel_meta.groupby(["image_filename", "bethesda_system"])["cell_id"].count()
            .unstack(fill_value=0).reindex(columns=CLASS_ORDER, fill_value=0))
    comp = comp.reindex(selected_images)
    comp.insert(0, "ordem_selecao", range(1, len(comp) + 1))
    comp.to_csv(out_dir / "imagens_selecionadas.csv")

    invariants = {k: 0 for k in [
        "nan_or_inf_unexpected", "invalid_area_or_perim", "invalid_solidity", "nc_ratio_gt_1",
        "negative_od_or_cv", "cyto_count_mismatch", "nuc_count_mismatch",
        "pydantic_validation_errors", "motor_xai_errors"]}
    anomaly_details = []
    nuc_records, image_records = [], []

    json_dir = out_dir / "jsons"  # um JSON (SlideInputData) por imagem, pronto para envio
    json_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir_path = Path(tmpdir)
        for idx, img_filename in enumerate(selected_images, 1):
            t_img = time.time()
            stem = Path(img_filename).stem
            img_path = CRIC_DIR / img_filename
            lbl_path = tmp_dir_path / f"{stem}.txt"
            with Image.open(img_path) as im:
                width, height = im.size

            img_cyto = cyto_sub[cyto_sub["image_filename"] == img_filename]
            img_nuc = nuc_sub[nuc_sub["image_filename"] == img_filename]
            gt_nuc_df, gt_cyto_df = write_yolo_label_file(lbl_path, img_cyto, img_nuc, width, height)

            # fluxo oficial do extract.py
            patch = Patch(image_path=img_path, label_path=lbl_path, coords=(0, 0),
                          mpp=mpp, confidence=1.0, quality_checks=True, warn_no_mpp=(mpp == 0))
            i0 = patch.estimate_i0()
            cells, orphans, cyto_rows, nuc_rows = patch.collect(i0=i0)
            p_metrics = patch.patch_metrics(i0=i0, cells=cells, orphans=orphans,
                                            cyto_rows=cyto_rows, nuc_rows=nuc_rows)
            del cells, orphans
            gc.collect()
            json_payload = patch.to_json(slide_id=stem, i0=i0)
            del patch
            gc.collect()
            (json_dir / f"{stem}.json").write_text(
                json.dumps(to_builtin(json_payload), indent=2, ensure_ascii=False),
                encoding="utf-8")

            # T2. conservação de contagem
            if len(cyto_rows) != len(gt_cyto_df):
                invariants["cyto_count_mismatch"] += 1
                anomaly_details.append(f"[{stem}] {len(cyto_rows)} citoplasmas extraídos vs {len(gt_cyto_df)} no CRIC")
            if len(nuc_rows) != len(gt_nuc_df):
                invariants["nuc_count_mismatch"] += 1
                anomaly_details.append(f"[{stem}] {len(nuc_rows)} núcleos extraídos vs {len(gt_nuc_df)} no CRIC")

            # T4. contrato JSON (validação local independente + motor_xai opcional)
            contract_errors = validate_slide_input_payload(json_payload)
            if contract_errors:
                invariants["pydantic_validation_errors"] += 1
                anomaly_details.append(f"[{stem}] Erro contrato JSON: {contract_errors[0]}")
            xai_report = None
            if engine_available and SlideInputData is not None:
                try:
                    SlideInputData(**json_payload)
                except Exception as e:
                    invariants["pydantic_validation_errors"] += 1
                    anomaly_details.append(f"[{stem}] Erro Pydantic: {e}")
                try:
                    xai_report = run_motor_xai(json_payload)
                except Exception as e:
                    invariants["motor_xai_errors"] += 1
                    anomaly_details.append(f"[{stem}] Erro motor_xai: {e}")
                    xai_report = None

            # T1. invariantes dos citoplasmas
            cyto_map = {r["id"]: r for r in cyto_rows}
            for r in cyto_rows:
                if r["area"] <= 0:
                    invariants["invalid_area_or_perim"] += 1
                if not (0.0 < r["solidity"] <= 1.0001):
                    invariants["invalid_solidity"] += 1
                if r["n_nuc"] > 0:
                    if not is_finite_number(r["nc"]):
                        invariants["nan_or_inf_unexpected"] += 1
                    elif r["nc"] > 1.0001:
                        invariants["nc_ratio_gt_1"] += 1
                        anomaly_details.append(f"[{stem}] {r['id']} com nc_ratio={r['nc']:.3f} (> 1.0)")

            # T1 (núcleos) + T3 (pareamento) + registros para T5
            for nr in nuc_rows:
                if nr["area"] <= 0 or nr["perim"] <= 0:
                    invariants["invalid_area_or_perim"] += 1
                if not (0.0 < nr["solidity"] <= 1.0001):
                    invariants["invalid_solidity"] += 1
                if nr.get("od", 0.0) < 0 or nr.get("cv_od", 0.0) < 0:
                    invariants["negative_od_or_cv"] += 1
                req_finite = [nr["area"], nr["perim"], nr["solidity"], nr["ratio"], nr["circularity"],
                              nr["irregularity"], nr.get("od", 0.0), nr.get("cv_od", 0.0), nr.get("iod", 0.0)]
                if not all(is_finite_number(v) for v in req_finite):
                    invariants["nan_or_inf_unexpected"] += 1
                    anomaly_details.append(f"[{stem}] NaN/Inf em núcleo {nr['id']}: {req_finite}")

                # casa o núcleo extraído com o núcleo do CRIC pelo centroide dos vértices
                nx, ny = nr["centroid"]
                matched_cls, matched_cell_id, min_dist = "Unmatched", None, float("inf")
                if not gt_nuc_df.empty:
                    dists = np.hypot(gt_nuc_df["gt_nx"] - nx, gt_nuc_df["gt_ny"] - ny)
                    best_idx = dists.idxmin()
                    min_dist = float(dists.loc[best_idx])
                    if min_dist <= GT_NUC_MATCH_TOL_PX:
                        matched_cls = str(gt_nuc_df.loc[best_idx, "bethesda_system"])
                        matched_cell_id = int(gt_nuc_df.loc[best_idx, "cell_id"])

                # citoplasma atribuído pelo extract.py -> cell_id do CRIC
                c_row = cyto_map.get(nr["cell"], {})
                assigned_cyto_cell_id = None
                if c_row and not gt_cyto_df.empty:
                    pcx, pcy = c_row["poly"].mean(axis=0)
                    dc = np.hypot(gt_cyto_df["gt_cx"] - pcx, gt_cyto_df["gt_cy"] - pcy)
                    if dc.min() <= GT_CYTO_MATCH_TOL_PX:
                        assigned_cyto_cell_id = int(gt_cyto_df.loc[dc.idxmin(), "cell_id"])

                nuc_records.append({
                    "image": img_filename, "nuc_id": nr["id"], "cell_id_patch": nr["cell"],
                    "gt_cell_id": matched_cell_id, "gt_match_dist_px": min_dist,
                    "assigned_cyto_cell_id": assigned_cyto_cell_id,
                    "pairing_ok": matched_cell_id is not None and assigned_cyto_cell_id == matched_cell_id,
                    "bethesda_class": matched_cls, "is_orphan": nr["cell"] == "-",
                    "cel_area": c_row.get("area", float("nan")), "nc_ratio": c_row.get("nc", float("nan")),
                    "cel_solidity": c_row.get("solidity", float("nan")),
                    "cel_irregularity": c_row.get("irregularity", float("nan")),
                    "nuc_area": nr["area"], "nuc_perim": nr["perim"], "nuc_solidity": nr["solidity"],
                    "nuc_irregularity": nr["irregularity"], "nuc_circularity": nr["circularity"],
                    "axis_ratio": nr["ratio"], "od": nr.get("od", float("nan")),
                    "cv_od": nr.get("cv_od", float("nan")), "iod": nr.get("iod", float("nan")),
                    "entropy": nr.get("entropy", float("nan")), "halo": nr.get("halo", float("nan")),
                    "maturity": nr.get("maturity", "indefinido"), "flags": ",".join(nr.get("flags", [])),
                })

            gt_classes = set(gt_cyto_df["bethesda_system"]) if not gt_cyto_df.empty else set()
            worst = max(gt_classes, key=lambda c: SEVERITY.get(c, -1)) if gt_classes else "-"
            image_records.append({
                "image": img_filename, "mpp": mpp, "i0": i0, "n_cyto": len(cyto_rows), "n_nuc": len(nuc_rows),
                "n_cyto_gt": len(gt_cyto_df), "n_nuc_gt": len(gt_nuc_df),
                "n_orphans": sum(1 for r in nuc_rows if r["cell"] == "-"),
                "density_per_mm2": p_metrics["P1"]["density_per_mm2"],
                "ref_n": p_metrics["P2"]["n_ref"], "ref_a": p_metrics["P2"]["a_ref"],
                "ref_source_a": p_metrics["P2"]["source"].get("a_ref"),
                "n_clusters": p_metrics["P5"]["n_clusters"], "nuclear_overlap": p_metrics["P6"]["overlap"],
                "n_hcg": p_metrics["P7"]["count"],
                "dirty_fraction": p_metrics["P9"]["dirty_fraction"],
                "json_cells": len(json_payload["cells"]), "json_clusters": len(json_payload["clusters"]),
                "pior_classe_gt": worst,
                "motor_xai_categorias": (
                    ";".join(xai_report.interpretation.bethesda_categories)
                    if xai_report
                    else ("N/A (standalone)" if not engine_available else "ERRO")
                ),
                "tempo_s": time.time() - t_img,
            })
            print(f"   [{idx:>3}/{len(selected_images)}] {stem}  cito={len(cyto_rows):>3}  "
                  f"nuc={len(nuc_rows):>3}  {time.time() - t_img:5.1f}s")

    elapsed = time.time() - t0
    df_nucs = pd.DataFrame(nuc_records)
    df_imgs = pd.DataFrame(image_records)
    df_nucs.to_csv(out_dir / "nucleos.csv", index=False)
    df_imgs.to_csv(out_dir / "imagens.csv", index=False)

    print(f"\nTempo total: {elapsed:.1f}s ({elapsed / len(selected_images):.2f}s/imagem; "
          f"mediana por imagem {df_imgs['tempo_s'].median():.2f}s)")

    # ---------------------------------------------------------------- T1 / T2 / T4
    print("\n" + "=" * 85)
    print(" T1/T2/T4. INVARIANTES, CONSERVAÇÃO DE CONTAGEM E CONTRATO JSON")
    print("=" * 85)
    print(f"Imagens processadas                : {len(df_imgs)}")
    print(f"Citoplasmas no CRIC / extraídos     : {df_imgs['n_cyto_gt'].sum()} / {df_imgs['n_cyto'].sum()}")
    print(f"Núcleos no CRIC / extraídos         : {df_imgs['n_nuc_gt'].sum()} / {df_imgs['n_nuc'].sum()}")
    print(f"Núcleos atribuídos a um citoplasma  : {(~df_nucs['is_orphan']).sum()}")
    print(f"Núcleos órfãos ('-')                : {df_nucs['is_orphan'].sum()}")
    print(f"Células no JSON / clusters no JSON  : {df_imgs['json_cells'].sum()} / {df_imgs['json_clusters'].sum()}")
    for k, v in invariants.items():
        print(f"  - {k:<32}: {v} [{'OK' if v == 0 else 'ATENÇÃO'}]")
    if anomaly_details:
        print("\nOcorrências registradas:")
        for item in anomaly_details:
            print("  *", item)

    # ---------------------------------------------------------------- T3
    print("\n" + "=" * 85)
    print(" T3. PAREAMENTO NÚCLEO <-> CITOPLASMA (cell_id do CRIC)")
    print("=" * 85)
    matched_df = df_nucs[df_nucs["bethesda_class"] != "Unmatched"]
    print(f"Núcleos casados com o CRIC (<= {GT_NUC_MATCH_TOL_PX:.0f} px): {len(matched_df)} / {len(df_nucs)} "
          f"({100.0 * len(matched_df) / max(1, len(df_nucs)):.2f}%)")
    n_ok = int(df_nucs["pairing_ok"].sum())
    print(f"Pareamento correto: {n_ok} / {len(df_nucs)} ({100.0 * n_ok / max(1, len(df_nucs)):.2f}%)")
    wrong = df_nucs[~df_nucs["pairing_ok"]]
    for _, w in wrong.iterrows():
        dest = "órfão" if w["is_orphan"] else f"{w['cell_id_patch']} (cell_id={w['assigned_cyto_cell_id']})"
        print(f"  * [{Path(w['image']).stem}] {w['nuc_id']} (GT cell_id={w['gt_cell_id']}) -> {dest}")

    # ---------------------------------------------------------------- T5
    print("\n" + "=" * 85)
    print(" T5. COERÊNCIA BIOLÓGICA DAS FEATURES POR CLASSE BETHESDA")
    print("=" * 85)
    present = [c for c in CLASS_ORDER if c in matched_df["bethesda_class"].values]
    print("Núcleos por classe:")
    print(matched_df["bethesda_class"].value_counts().reindex(present).to_string())

    cols = [f[0] for f in FEATURES]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    summary_median = matched_df.groupby("bethesda_class")[cols].median().reindex(present)
    summary_mean = matched_df.groupby("bethesda_class")[cols].mean().reindex(present)
    print("\n--- MEDIANAS POR CLASSE ---")
    print(summary_median.round(4).to_string())
    print("\n--- MÉDIAS POR CLASSE ---")
    print(summary_mean.round(4).to_string())

    stats_df = feature_statistics(matched_df)
    stats_df.to_csv(out_dir / "estatisticas_features.csv", index=False)
    print("\n--- TESTES ESTATÍSTICOS (Kruskal-Wallis, Spearman vs gravidade, AUC Normal vs alto grau) ---")
    print(stats_df[["feature", "n", "kruskal_H", "kruskal_p", "spearman_rho", "spearman_p",
                    "auc_normal_vs_alto_grau", "sentido_esperado", "hipotese"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    print("\n--- MATURIDADE FUNCIONAL (D6) POR CLASSE ---")
    mat_ct = pd.crosstab(matched_df["bethesda_class"], matched_df["maturity"]).reindex(present)
    print(mat_ct.to_string())

    if engine_available:
        print("\n--- MOTOR_XAI (por imagem) vs PIOR CLASSE ANOTADA NO CRIC ---")
        xai_ct = pd.crosstab(df_imgs["pior_classe_gt"], df_imgs["motor_xai_categorias"])
        xai_ct = xai_ct.reindex([c for c in CLASS_ORDER if c in xai_ct.index])
        print(xai_ct.to_string())
    else:
        print("\n--- MOTOR_XAI: execução ignorada (modo standalone independente) ---")

    summary = {
        "data_hora": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mpp": mpp,
        "unidade_area": area_unit,
        "n_imagens": len(df_imgs), "tempo_total_s": elapsed,
        "tempo_medio_por_imagem_s": elapsed / len(df_imgs),
        "citoplasmas_gt": int(df_imgs["n_cyto_gt"].sum()), "citoplasmas_extraidos": int(df_imgs["n_cyto"].sum()),
        "nucleos_gt": int(df_imgs["n_nuc_gt"].sum()), "nucleos_extraidos": int(df_imgs["n_nuc"].sum()),
        "nucleos_orfaos": int(df_nucs["is_orphan"].sum()),
        "invariantes": invariants, "ocorrencias": anomaly_details,
        "nucleos_casados_gt": int(len(matched_df)),
        "pareamento_correto": n_ok, "pareamento_acuracia": n_ok / max(1, len(df_nucs)),
        "nucleos_por_classe": matched_df["bethesda_class"].value_counts().to_dict(),
        "medianas_por_classe": summary_median.to_dict(orient="index"),
        "estatisticas": stats_df.to_dict(orient="records"),
    }
    (out_dir / "resumo.json").write_text(json.dumps(to_builtin(summary), indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print(f"\nArquivos salvos em: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validação do extract.py no dataset CRIC")
    parser.add_argument("--n-images", type=int, default=40, help="número de imagens estratificadas")
    parser.add_argument("--all", action="store_true", help="usar todas as imagens do dataset")
    parser.add_argument("--mpp", type=float, default=CRIC_MPP, help="µm/pixel (padrão CRIC UFOP: 0.228; 0 = pixels)")
    parser.add_argument("--out", default=None, help="pasta de saída")
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="executa somente a extração e validação local do contrato JSON, sem invocar engine_pipeline",
    )
    args = parser.parse_args()
    run_validation(
        n_images=None if args.all else args.n_images,
        out_dir=args.out,
        mpp=args.mpp,
        standalone=args.standalone,
    )
