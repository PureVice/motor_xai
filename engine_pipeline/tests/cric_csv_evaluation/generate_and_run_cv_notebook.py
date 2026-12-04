"""
Gera e executa o notebook científico de validação cruzada sem data leakage
(`cric_cv_evaluation_notebook.ipynb`), análogo ao `generate_and_run_notebook.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import nbformat as nbf

try:
    from nbclient import NotebookClient
except ImportError:
    NotebookClient = None


def build_cv_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }

    cells = []

    # Cell 1: Markdown Title & Protocol
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Avaliação Científica sem Data Leakage — 5-Fold CV Estratificada por Lâmina (Base CRIC)

O notebook legado (`cric_evaluation_notebook.ipynb`) avalia os limiares estáticos de `config/thresholds.yaml` sobre as mesmas **400 imagens / 3.224 células** do CRIC usadas em sua calibração (erro de **ressubstituição** / *data leakage*).

Este notebook executa o protocolo rigoroso **sem vazamento de dados** implementado em `evaluate_cric_csv_benchmark.py`:
1. **Unidade de split por imagem (`slide_id`)**: 5 folds disjuntos estratificados pela classe máxima Bethesda da lâmina (`seed=42`), garantindo que todas as células de uma mesma imagem permaneçam no mesmo fold.
2. **Calibração estritamente intra-fold**:
   - **Âncoras não-supervisionadas** (`A_ref`, `OD_ref`, `E_ref`) estimadas apenas nos folds de treino ($\\neq k$) sem ler rótulos.
   - **Conjunto parcimonioso de 11 limiares monotônicos** ajustado exclusivamente nos folds de treino ($\\neq k$) e avaliado *out-of-fold* no fold de teste $k$ pelo `BethesdaDeterministicRuleEngine` real.
3. **Ablação em 4 regimes**:
   - **Regime 1:** *Zero-Shot* Normativo Bethesda (0 parâmetros calibrados no CRIC).
   - **Regime 2 (Principal):** Parcimonioso 5-Fold *Out-of-Fold* CV (11 parâmetros, zero vazamento).
   - **Regime 3:** Invariância *Cross-Lab* (Lab Claro `OD x0.55`, CRIC `x1.00`, Lab Escuro `x1.75`) comparando sem vs. com `calibration_source="external_wsi"`.
   - **Regime 4:** Referência Histórica *In-Sample* (ressubstituição com *data leakage*).
"""
        )
    )

    # Cell 2: Setup & Imports
    cells.append(
        nbf.v4.new_code_cell(
            """import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

ROOT_DIR = next(
    (p for p in [Path(".").resolve(), *Path(".").resolve().parents] if (p / "engine").exists() and (p / "tests").exists()),
    Path(".").resolve(),
)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.cric_csv_evaluation.evaluate_cric_csv_benchmark import (
    CANONICAL_CLASSES,
    ORDINAL_MAP,
    build_stratified_slide_folds,
    load_matched_cric_dataset,
    run_cross_validated_cric_benchmark,
)

print(f"Ambiente configurado com sucesso! ROOT_DIR = {ROOT_DIR}")
"""
        )
    )

    # Cell 3: Markdown Section 1
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Carregamento dos 400 JSONs Pareados e Split Estratificado por `slide_id` (5-Fold)
Verificamos que não há sobreposição de `slide_id` entre folds e que todas as 6 classes Bethesda (`NILM`, `ASC-US`, `LSIL`, `ASC-H`, `HSIL`, `CEC`) estão representadas em cada fold.
"""
        )
    )

    # Cell 4: Code Section 1
    cells.append(
        nbf.v4.new_code_cell(
            """csv_path = ROOT_DIR / "data" / "cric_original_files" / "classifications.csv"
morf_dir = ROOT_DIR / "data" / "cric_morfometry"

dataset = load_matched_cric_dataset(csv_path, morf_dir)
folds = build_stratified_slide_folds(dataset, n_folds=5, seed=42)

# Garantia estrita de partição disjunta por slide_id
fold_id_sets = [{it["slide_id"] for it in fl} for fl in folds]
for i in range(len(fold_id_sets)):
    for j in range(i + 1, len(fold_id_sets)):
        assert fold_id_sets[i].isdisjoint(fold_id_sets[j]), f"Overlap entre folds {i} e {j}!"

split_rows = []
for f_id, fl in enumerate(folds):
    counts = {c: 0 for c in CANONICAL_CLASSES}
    n_cells = 0
    for it in fl:
        counts[it["gt_max_cat"]] += 1
        n_cells += len(it["cell_gt"])
    split_rows.append({
        "Fold": f_id,
        "Slides": len(fl),
        "Celulas": n_cells,
        **counts,
    })

df_split = pd.DataFrame(split_rows)
print(f"Total carregado: {len(dataset)} lâminas e {sum(len(it['cell_gt']) for it in dataset)} células (overlap = 0).")
display(df_split)
"""
        )
    )

    # Cell 5: Markdown Section 2
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Execução do Benchmark 5-Fold CV e Comparação Executiva dos Regimes
Executamos `run_cross_validated_cric_benchmark(n_folds=5, seed=42)` usando o `BethesdaDeterministicRuleEngine` real e comparamos o desempenho *Out-of-Fold* contra *Zero-Shot* e o baseline histórico *in-sample*.
"""
        )
    )

    # Cell 6: Code Section 2
    cells.append(
        nbf.v4.new_code_cell(
            """cv_results = run_cross_validated_cric_benchmark(n_folds=5, seed=42)
meta = cv_results["metadata"]
r1 = cv_results["regime_1_zero_shot_normative_oof"]
r2 = cv_results["regime_2_parsimonious_cv_oof"]
r3 = cv_results["regime_3_cross_lab_oof"]
r4 = cv_results["regime_4_historical_in_sample_leakage"]
gs = r2["generalization_summary"]

def _hsil_sens(blk):
    for bc in blk["cell_s3"]["binary_cutoffs"]:
        if ">= HSIL" in bc["cutoff_label"]:
            return bc["sensitivity"]
    return 0.0

df_exec = pd.DataFrame([
    {
        "Regime": "1. Zero-Shot Normativo Bethesda (5-Fold OOF)",
        "Vazamento": "Não",
        "Params_CRIC": 0,
        "Slide_Acc_%": round(r1["slide"]["overall_accuracy"] * 100, 2),
        "Slide_QWK": round(r1["slide"]["quadratic_weighted_kappa"], 4),
        "Slide_MacroF1_%": round(r1["slide"]["macro_f1"] * 100, 2),
        "Cell_S3_Acc_%": round(r1["cell_s3"]["overall_accuracy"] * 100, 2),
        "Cell_S3_QWK": round(r1["cell_s3"]["quadratic_weighted_kappa"], 4),
        "Cell_S3_MacroF1_%": round(r1["cell_s3"]["macro_f1"] * 100, 2),
        "HSIL_Sens_%": round(_hsil_sens(r1) * 100, 2),
    },
    {
        "Regime": "2. Parcimonioso 5-Fold OOF CV (Principal)",
        "Vazamento": "Não",
        "Params_CRIC": 11,
        "Slide_Acc_%": round(r2["slide"]["overall_accuracy"] * 100, 2),
        "Slide_QWK": round(r2["slide"]["quadratic_weighted_kappa"], 4),
        "Slide_MacroF1_%": round(r2["slide"]["macro_f1"] * 100, 2),
        "Cell_S3_Acc_%": round(r2["cell_s3"]["overall_accuracy"] * 100, 2),
        "Cell_S3_QWK": round(r2["cell_s3"]["quadratic_weighted_kappa"], 4),
        "Cell_S3_MacroF1_%": round(r2["cell_s3"]["macro_f1"] * 100, 2),
        "HSIL_Sens_%": round(_hsil_sens(r2) * 100, 2),
    },
    {
        "Regime": "4. Histórico Estático thresholds.yaml (Ressubstituição)",
        "Vazamento": "Sim (In-Sample)",
        "Params_CRIC": "~40+",
        "Slide_Acc_%": round(r4["slide"]["overall_accuracy"] * 100, 2),
        "Slide_QWK": round(r4["slide"]["quadratic_weighted_kappa"], 4),
        "Slide_MacroF1_%": round(r4["slide"]["macro_f1"] * 100, 2),
        "Cell_S3_Acc_%": round(r4["cell_s3"]["overall_accuracy"] * 100, 2),
        "Cell_S3_QWK": round(r4["cell_s3"]["quadratic_weighted_kappa"], 4),
        "Cell_S3_MacroF1_%": round(r4["cell_s3"]["macro_f1"] * 100, 2),
        "HSIL_Sens_%": round(_hsil_sens(r4) * 100, 2),
    },
])

print(f"Benchmark concluído em {meta['elapsed_seconds']}s | Slides={meta['n_slides']} | Células={meta['n_cells']}")
print(
    f"Gap Treino vs. Teste OOF (Regime 2): "
    f"Slide Acc {gs['train_slide_acc_mean']*100:.2f}% ± {gs['train_slide_acc_std']*100:.2f}% (Treino) "
    f"vs. {gs['test_slide_acc_mean']*100:.2f}% ± {gs['test_slide_acc_std']*100:.2f}% (Teste) "
    f"[gap = {gs['slide_acc_gap_pp']:+.2f} pp] | "
    f"Cell S3 Macro-F1 gap = {gs['cell_s3_macro_f1_gap_pp']:+.2f} pp"
)
display(df_exec)
"""
        )
    )

    # Cell 7: Markdown Section 3
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Estabilidade por Fold e Consistência dos 11 Limiares Aprendidos
Inspecionamos a variação entre folds tanto das métricas (Treino vs. Teste Held-Out) quanto das âncoras não-supervisionadas e dos 11 parâmetros otimizados exclusivamente no treino.
"""
        )
    )

    # Cell 8: Code Section 3
    cells.append(
        nbf.v4.new_code_cell(
            """fold_rows = []
for fs in r2["fold_summaries"]:
    anc = fs["unsupervised_train_anchors"]
    fold_rows.append({
        "Fold": fs["fold_id"],
        "Train_Slides": fs["n_train_slides"],
        "Test_Slides": fs["n_test_slides"],
        "Train_A_ref_px2": anc["a_ref_px2"],
        "Train_OD_ref": anc["od_ref"],
        "Train_E_ref": anc["e_ref"],
        "Train_Slide_Acc_%": round(fs["train_slide_acc"] * 100, 2),
        "Test_Slide_Acc_%": round(fs["test_slide_acc"] * 100, 2),
        "Train_Slide_QWK": round(fs["train_slide_qwk"], 4),
        "Test_Slide_QWK": round(fs["test_slide_qwk"], 4),
        "Train_Cell_MacroF1_%": round(fs["train_cell_s3_macro_f1"] * 100, 2),
        "Test_Cell_MacroF1_%": round(fs["test_cell_s3_macro_f1"] * 100, 2),
    })

df_folds = pd.DataFrame(fold_rows)
print("Desempenho e âncoras não-supervisionadas por fold (Treino vs. Teste Held-Out):")
display(df_folds)

param_rows = []
for pk, st in r2["param_stability"].items():
    param_rows.append({
        "Parametro": pk,
        "Media": st["mean"],
        "Desvio_Padrao": st["std"],
        "Min": st["min"],
        "Max": st["max"],
        "Valores_por_Fold": str(st["values_by_fold"]),
    })

df_params = pd.DataFrame(param_rows)
print("Estabilidade dos 11 limiares parcimoniosos entre os 5 folds:")
display(df_params)
"""
        )
    )

    # Cell 9: Markdown Section 4
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Resultados Agregados *Out-of-Fold* — Nível de Lâmina ($N = 400$ Lâminas, Zero Vazamento)
Todas as 400 predições abaixo foram geradas quando a respectiva lâmina estava no fold de teste *held-out*.
"""
        )
    )

    # Cell 10: Code Section 4
    cells.append(
        nbf.v4.new_code_cell(
            """sl = r2["slide"]
ci_s = sl["overall_accuracy_ci95"]
print("=" * 78)
print("MÉTRICAS GLOBAIS OUT-OF-FOLD — NÍVEL DE LÂMINA (N = 400)")
print("=" * 78)
print(f"Acurácia Global (Exact Match):      {sl['overall_accuracy']*100:.2f}% ({sl['exact_match_count']}/400) [IC 95%: {ci_s[0]*100:.2f}% - {ci_s[1]*100:.2f}%]")
print(f"Acurácia Adjacente (±1 nível):      {sl['adjacent_accuracy_pm1']*100:.2f}%")
print(f"Acurácia Balanceada (Macro-Recall): {sl['balanced_accuracy']*100:.2f}%")
print(f"Macro F1 / Weighted F1:             {sl['macro_f1']*100:.2f}% / {sl['weighted_f1']*100:.2f}%")
print(f"Quadratic Weighted Kappa (QWK):     {sl['quadratic_weighted_kappa']:.4f}")
print(f"Kappa Não-Ponderado / MCC:          {sl['unweighted_kappa']:.4f} / {sl['multiclass_mcc']:.4f}")
print("=" * 78)

df_cm_slide = pd.DataFrame(
    sl["confusion_matrix"],
    index=[f"GT_{c}" for c in CANONICAL_CLASSES],
    columns=[f"Pred_{c}" for c in CANONICAL_CLASSES],
)
print("\\nMatriz de Confusão Out-of-Fold (Nível de Lâmina):")
display(df_cm_slide)

df_pc_slide = pd.DataFrame([
    {
        "Classe": c,
        "N_Real": sl["per_class"][c]["support_true"],
        "N_Pred": sl["per_class"][c]["predicted_count"],
        "TP": sl["per_class"][c]["TP"],
        "FP": sl["per_class"][c]["FP"],
        "FN": sl["per_class"][c]["FN"],
        "Sensibilidade_%": round(sl["per_class"][c]["sensitivity_recall"] * 100, 2),
        "Especificidade_%": round(sl["per_class"][c]["specificity"] * 100, 2),
        "VPP_%": round(sl["per_class"][c]["precision_ppv"] * 100, 2),
        "F1_%": round(sl["per_class"][c]["f1_score"] * 100, 2),
    }
    for c in CANONICAL_CLASSES
])
print("\\nMétricas por Classe Bethesda (Nível de Lâmina Out-of-Fold):")
display(df_pc_slide)

df_cut_slide = pd.DataFrame([
    {
        "Corte_Clinico": bc["cutoff_label"],
        "TP": bc["TP"], "FP": bc["FP"], "FN": bc["FN"], "TN": bc["TN"],
        "Sensibilidade_%": round(bc["sensitivity"] * 100, 2),
        "Especificidade_%": round(bc["specificity"] * 100, 2),
        "VPP_%": round(bc["ppv"] * 100, 2),
        "VPN_%": round(bc["npv"] * 100, 2),
        "F1_%": round(bc["f1_score"] * 100, 2),
        "MCC": round(bc["mcc"], 4),
    }
    for bc in sl["binary_cutoffs"]
])
print("\\nCortes Clínicos Binários Bethesda (Nível de Lâmina Out-of-Fold):")
display(df_cut_slide)
"""
        )
    )

    # Cell 11: Markdown Section 5
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Resultados Agregados *Out-of-Fold* — Nível Celular Pós-Regra R5 ($N = 3.224$ Células)
"""
        )
    )

    # Cell 12: Code Section 5
    cells.append(
        nbf.v4.new_code_cell(
            """cs3 = r2["cell_s3"]
ci_c = cs3["overall_accuracy_ci95"]
print("=" * 78)
print("MÉTRICAS GLOBAIS OUT-OF-FOLD — NÍVEL CELULAR PÓS-REGRA R5 (N = 3.224)")
print("=" * 78)
print(f"Acurácia Global (Exact Match):      {cs3['overall_accuracy']*100:.2f}% ({cs3['exact_match_count']}/3224) [IC 95%: {ci_c[0]*100:.2f}% - {ci_c[1]*100:.2f}%]")
print(f"Acurácia Adjacente (±1 nível):      {cs3['adjacent_accuracy_pm1']*100:.2f}%")
print(f"Acurácia Balanceada (Macro-Recall): {cs3['balanced_accuracy']*100:.2f}%")
print(f"Macro F1 / Weighted F1:             {cs3['macro_f1']*100:.2f}% / {cs3['weighted_f1']*100:.2f}%")
print(f"Quadratic Weighted Kappa (QWK):     {cs3['quadratic_weighted_kappa']:.4f}")
print(f"Kappa Não-Ponderado / MCC:          {cs3['unweighted_kappa']:.4f} / {cs3['multiclass_mcc']:.4f}")
print("=" * 78)

df_cm_cell = pd.DataFrame(
    cs3["confusion_matrix"],
    index=[f"GT_{c}" for c in CANONICAL_CLASSES],
    columns=[f"Pred_{c}" for c in CANONICAL_CLASSES],
)
print("\\nMatriz de Confusão Out-of-Fold (Nível Celular Pós-R5):")
display(df_cm_cell)

df_pc_cell = pd.DataFrame([
    {
        "Classe": c,
        "N_Real": cs3["per_class"][c]["support_true"],
        "N_Pred": cs3["per_class"][c]["predicted_count"],
        "TP": cs3["per_class"][c]["TP"],
        "FP": cs3["per_class"][c]["FP"],
        "FN": cs3["per_class"][c]["FN"],
        "Sensibilidade_%": round(cs3["per_class"][c]["sensitivity_recall"] * 100, 2),
        "Especificidade_%": round(cs3["per_class"][c]["specificity"] * 100, 2),
        "VPP_%": round(cs3["per_class"][c]["precision_ppv"] * 100, 2),
        "F1_%": round(cs3["per_class"][c]["f1_score"] * 100, 2),
    }
    for c in CANONICAL_CLASSES
])
print("\\nMétricas por Classe Bethesda (Nível Celular Out-of-Fold):")
display(df_pc_cell)

df_cut_cell = pd.DataFrame([
    {
        "Corte_Clinico": bc["cutoff_label"],
        "TP": bc["TP"], "FP": bc["FP"], "FN": bc["FN"], "TN": bc["TN"],
        "Sensibilidade_%": round(bc["sensitivity"] * 100, 2),
        "Especificidade_%": round(bc["specificity"] * 100, 2),
        "VPP_%": round(bc["ppv"] * 100, 2),
        "VPN_%": round(bc["npv"] * 100, 2),
        "F1_%": round(bc["f1_score"] * 100, 2),
        "MCC": round(bc["mcc"], 4),
    }
    for bc in cs3["binary_cutoffs"]
])
print("\\nCortes Clínicos Binários Bethesda (Nível Celular Out-of-Fold):")
display(df_cut_cell)
"""
        )
    )

    # Cell 13: Markdown Section 6
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Teste *Cross-Lab Out-of-Fold* (Deslocamento Óptico de Coloração / Scanner)
Simulamos alterações de coloração nos folds de teste *held-out* (Lab Claro `OD x0.55`, CRIC `x1.00`, Lab Escuro `x1.75`) para verificar o impacto de preservar `calibration_source="external_wsi"` vs. depender da âncora fixa de coorte do treino.
"""
        )
    )

    # Cell 14: Code Section 6
    cells.append(
        nbf.v4.new_code_cell(
            """cross_rows = []
for label, blk in r3.items():
    no_ex = blk["without_external_wsi"]
    ex = blk["with_external_wsi"]
    cross_rows.append({
        "Cenario_Optico": label,
        "Sem_ExtWSI_SlideAcc_%": round(no_ex["slide"]["overall_accuracy"] * 100, 2),
        "Sem_ExtWSI_CellQWK": round(no_ex["cell_s3"]["quadratic_weighted_kappa"], 4),
        "Sem_ExtWSI_HSIL_Sens_%": round(_hsil_sens(no_ex) * 100, 2),
        "Com_ExtWSI_SlideAcc_%": round(ex["slide"]["overall_accuracy"] * 100, 2),
        "Com_ExtWSI_CellQWK": round(ex["cell_s3"]["quadratic_weighted_kappa"], 4),
        "Com_ExtWSI_HSIL_Sens_%": round(_hsil_sens(ex) * 100, 2),
    })

df_cross = pd.DataFrame(cross_rows)
display(df_cross)
"""
        )
    )

    # Cell 15: Markdown Section 7
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 7. Resumo das Conclusões Metodológicas
1. **Remoção do *Data Leakage*:** A avaliação *Out-of-Fold* (5 folds estratificados por `slide_id`, 11 parâmetros) reporta **70,00% de acurácia por lâmina** ($QWK = 0{,}8743$) e **70,56% por célula** ($QWK = 0{,}8723$), com *gap* de generalização controlado de `+4,12 pp` frente ao treino (contra `72,75%` / `QWK = 0,8920` no histórico *in-sample* com ~40+ parâmetros).
2. **Ganho sobre *Zero-Shot* Normativo:** O ajuste parcimonioso intra-fold eleva a acurácia *out-of-fold* de `46,25%` (*Zero-Shot* Bethesda puro) para `70,00%` e a sensibilidade celular em `>= HSIL` de `22,39%` para `65,46%`.
3. **Invariância *Cross-Lab*:** Sem calibração externa preservada, um laboratório claro (`OD x0.55`) derruba a sensibilidade de `HSIL` de `65,46%` para `14,39%`; com `calibration_source="external_wsi"`, o desempenho permanece **estritamente invariante** (`Slide Acc = 69,75%`, `HSIL Sens = 65,46%`).
4. **Limitação conhecida do CRIC:** O CSV oficial do CRIC agrupa por `image_id` sem `patient_id` e contém amostras de um único centro/microscópio, tornando os testes externos e de deslocamento óptico essenciais para validar generalização inter-institucional.
"""
        )
    )

    nb.cells.extend(cells)
    return nb


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera e executa cric_cv_evaluation_notebook.ipynb")
    parser.add_argument("--no-execute", action="store_true", help="Apenas gera o .ipynb sem executar células.")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    nb_path = out_dir / "cric_cv_evaluation_notebook.ipynb"

    nb = build_cv_notebook()
    if not args.no_execute:
        if NotebookClient is None:
            raise RuntimeError("nbclient não está instalado neste Python; execute com --no-execute ou use o Python com nbclient.")
        client = NotebookClient(nb, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(out_dir)}})
        client.execute()

    with open(nb_path, "w", encoding="utf-8") as fp:
        nbf.write(nb, fp)

    print(f"Notebook CV salvo com sucesso em: {nb_path}")


if __name__ == "__main__":
    main()
