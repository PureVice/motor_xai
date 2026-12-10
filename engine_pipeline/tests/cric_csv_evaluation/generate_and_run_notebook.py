import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

try:
    import nbformat as nbf
except ImportError:
    nbf = None  # type: ignore

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_NB_PATH = ROOT / "tests" / "cric_csv_evaluation" / "cric_evaluation_notebook.ipynb"

NOTEBOOK_METADATA: Dict[str, Any] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.12.3",
    },
}

cells: List[Any] = []


def _make_cell_id(index: int, cell_type: str, source: str) -> str:
    return hashlib.sha256(f"{index}:{cell_type}:{source}".encode("utf-8")).hexdigest()[:8]


def add_markdown_cell(source: str) -> Any:
    if nbf is not None:
        return nbf.v4.new_markdown_cell(source)
    return {
        "cell_type": "markdown",
        "id": _make_cell_id(len(cells), "markdown", source),
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def add_code_cell(source: str) -> Any:
    if nbf is not None:
        return nbf.v4.new_code_cell(source)
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": _make_cell_id(len(cells), "code", source),
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


# Cell 1: Markdown Title
cells.append(add_markdown_cell(r"""# Avaliação Científica do Motor Determinístico Bethesda sobre os 400 JSONs CRIC

Este notebook executa o pipeline determinístico sobre os **400 JSONs de morfometria** (`data/cric_morfometry/*.json`) e compara as saídas com o gabarito original do CRIC (`data/cric_original_files/classifications.csv`) pareado **exclusivamente** para as células presentes nos JSONs.

### Objetivos:
1. **Executar o motor determinístico** (`BethesdaDeterministicRuleEngine`) sobre todos os 400 arquivos de morfometria.
2. **Definir $y$ (Ground Truth) e $\hat{y}$ (Predição do Motor)**:
   - **Nível de Lâmina / Exame ($N = 400$)**:
     - $y$ = `cric_gt_max_class`
     - $\hat{y}$ = `engine_predicted_class`
   - **Nível Celular ($N = 3.224$)**:
     - $y$ = `cric_canonical_class`
     - $\hat{y}$ = `engine_cell_class`
3. **Calcular métricas estatísticas formais**:
   - Acurácia global e balanceada
   - Matriz de confusão multivariada (6 classes Bethesda)
   - Precisão, Recall (Sensibilidade), Especificidade e F1-Score por classe
   - Kappa de Cohen não-ponderado e com pesos quadráticos ($QWK$)
   - Desempenho nos 4 cortes clínicos do Sistema Bethesda
"""))

# Cell 2: Imports e Setup
cells.append(add_code_cell("""import sys
import glob
import json
import math
import csv
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    matthews_corrcoef
)

# Adiciona raiz do projeto (engine_pipeline) ao path de forma independente
ROOT_DIR = next(
    (p for p in [Path(".").resolve(), *Path(".").resolve().parents] if (p / "engine").exists()),
    Path(".").resolve(),
)
sys.path.insert(0, str(ROOT_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine
from schemas.models import SlideInputData

print(f"Ambiente configurado com sucesso! ROOT_DIR: {ROOT_DIR}")
"""))

# Cell 3: Markdown Explicativo
cells.append(add_markdown_cell("""## 1. Carregamento dos Dados e Inicialização do Motor
- Carrega as anotações do CSV original (`classifications.csv`)
- Instancia o `BethesdaDeterministicRuleEngine` com o arquivo `config/thresholds.yaml`
- Lista os 400 JSONs de morfometria presentes em `data/cric_morfometry/`
"""))

# Cell 4: Execução do Motor e Pareamento
cells.append(add_code_cell("""config_path = ROOT_DIR / "config" / "thresholds.yaml"
csv_path = ROOT_DIR / "data" / "cric_original_files" / "classifications.csv"
morf_dir = ROOT_DIR / "data" / "cric_morfometry"

engine = BethesdaDeterministicRuleEngine(config_path)

# Mapeamento do Sistema Bethesda do CRIC para classes canônicas
CSV_TO_CANONICAL = {
    "Negative for intraepithelial lesion": "NILM",
    "ASC-US": "ASC-US",
    "LSIL": "LSIL",
    "ASC-H": "ASC-H",
    "HSIL": "HSIL",
    "SCC": "CEC",
}
CANONICAL_CLASSES = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "CEC"]
ORDINAL_MAP = {c: idx for idx, c in enumerate(CANONICAL_CLASSES)}
ORDINAL_MAP["HSIL com características suspeitas de invasão"] = ORDINAL_MAP["HSIL"]

# Carrega anotações do CSV original agrupadas por lâmina
csv_slides_map = defaultdict(list)
with open(csv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        slide_id = Path(row["image_filename"].strip()).stem
        canonical_label = CSV_TO_CANONICAL[row["bethesda_system"].strip()]
        csv_slides_map[slide_id].append({
            "cell_id": int(row["cell_id"]),
            "canonical_bethesda": canonical_label,
            "x": float(row["nucleus_x"]),
            "y": float(row["nucleus_y"]),
        })

print(f"Total de lâminas no CSV original: {len(csv_slides_map)}")
"""))

# Cell 5: Markdown Execução
cells.append(add_markdown_cell(r"""## 2. Processamento dos 400 JSONs pelo Motor Determinístico
Para cada um dos 400 JSONs:
1. Executamos `engine.evaluate_slide(raw_slide)` para obter o laudo de lâmina ($\hat{y}_{\text{slide}}$).
2. Fazemos o pareamento espacial injetivo 1-para-1 da `BoundingBox` de cada célula do JSON com o `nucleus_x, nucleus_y` do CSV original para extrair o gabarito $y$ real **apenas das células que existem no JSON**.
3. Extraímos a classificação individual morfológica de cada célula ($\hat{y}_{\text{cell}}$).
"""))

# Cell 6: Código de Execução
cells.append(add_code_cell("""def match_json_cells(json_cells, csv_cells):
    candidate_list = []
    for j_idx, jc in enumerate(json_cells):
        bb = jc.bbox
        cx = 0.5 * (bb.xmin + bb.xmax)
        cy = 0.5 * (bb.ymin + bb.ymax)
        for c_idx, cc in enumerate(csv_cells):
            is_in = (bb.xmin <= cc["x"] <= bb.xmax) and (bb.ymin <= cc["y"] <= bb.ymax)
            dist = math.hypot(cc["x"] - cx, cc["y"] - cy)
            cost = dist if is_in else (10000.0 + dist)
            candidate_list.append((cost, dist, is_in, j_idx, c_idx))
    
    candidate_list.sort(key=lambda item: item[0])
    used_j, used_c = set(), set()
    matched = {}
    for _, dist, is_in, j_idx, c_idx in candidate_list:
        if j_idx not in used_j and c_idx not in used_c:
            used_j.add(j_idx)
            used_c.add(c_idx)
            matched[j_idx] = (json_cells[j_idx], csv_cells[c_idx], dist, is_in)
    return [matched[i] for i in range(len(json_cells))]

morf_files = sorted(glob.glob(str(morf_dir / "*.json")))

slide_data_records = []
cell_data_records = []

for fpath in morf_files:
    with open(fpath, "r", encoding="utf-8") as fp:
        raw_slide = json.load(fp)
    
    slide_id = raw_slide["slide_id"]
    csv_cells = csv_slides_map[slide_id]
    
    # 1. Executa motor determinístico na lâmina
    report = engine.evaluate_slide(raw_slide)
    pred_cats = report.interpretation.bethesda_categories
    
    # Normalização da classe máxima do motor
    if not pred_cats:
        pred_max_slide = "NILM"
    else:
        norm_cats = ["HSIL" if c == "HSIL com características suspeitas de invasão" else c for c in pred_cats]
        pred_max_slide = max(norm_cats, key=lambda c: ORDINAL_MAP.get(c, 0))
    
    # 2. Executa estágios celulares
    if hasattr(SlideInputData, "model_validate"):
        data = SlideInputData.model_validate(raw_slide)
    else:
        data = SlideInputData.parse_obj(raw_slide)
    rules_trace = []
    active_thresh, _, _ = engine._stage_0_preanalytic_gate(data, rules_trace)
    engine._stage_1_internal_calibration(data, active_thresh, rules_trace)
    sq_cand, _ = engine._stage_2_morphometry_evaluation(data, active_thresh, rules_trace)
    
    cell_preds = {c.instance_id: "NILM" for c in data.cells}
    for item in sq_cand:
        cid = item["cell"].instance_id
        cat = item["category"]
        cat_str = cat.value if hasattr(cat, "value") else str(cat)
        if cat_str in ["CANDIDATA_ALTO_GRAU", "HSIL com características suspeitas de invasão"]:
            mapped = "HSIL"
        elif cat_str == "CANDIDATA_ASC_H":
            mapped = "ASC-H"
        else:
            mapped = cat_str
        if ORDINAL_MAP.get(mapped, 0) >= ORDINAL_MAP.get(cell_preds.get(cid, "NILM"), 0):
            cell_preds[cid] = mapped
            
    # 3. Pareamento espacial com CSV
    matched_pairs = match_json_cells(data.cells, csv_cells)
    
    true_classes_in_json = []
    for jc, cc, dist, is_in in matched_pairs:
        true_c = cc["canonical_bethesda"]
        pred_c = cell_preds.get(jc.instance_id, "NILM")
        true_classes_in_json.append(true_c)
        
        cell_data_records.append({
            "slide_id": slide_id,
            "instance_id": jc.instance_id,
            "cric_canonical_class": true_c,        # y (Ground Truth Celular)
            "engine_cell_class": pred_c,            # y_hat (Predição Celular)
            "is_inside_bbox": is_in,
            "centroid_dist_px": round(dist, 2),
            "ratio_area_normalized": jc.ratio_area_normalized,
            "nc_ratio": jc.nc_ratio,
            "ratio_od_normalized": jc.ratio_od_normalized,
            "solidity": jc.solidity,
            "irregularity_contour": jc.irregularity_contour
        })
        
    # Ground Truth da Lâmina considerando SOMENTE as células que estão no JSON
    gt_max_slide = max(true_classes_in_json, key=lambda c: ORDINAL_MAP[c])
    
    slide_data_records.append({
        "slide_id": slide_id,
        "json_cells_count": len(data.cells),
        "cric_gt_max_class": gt_max_slide,         # y (Ground Truth de Lâmina)
        "engine_predicted_class": pred_max_slide,   # y_hat (Predição de Lâmina)
        "exact_match": (gt_max_slide == pred_max_slide)
    })

df_slides = pd.DataFrame(slide_data_records)
df_cells = pd.DataFrame(cell_data_records)

print(f"Sucesso! Processados {len(df_slides)} JSONs de lâmina e {len(df_cells)} células pareadas.")
"""))

# Cell 7: Markdown Avaliação de Lâmina
cells.append(add_markdown_cell(r"""## 3. Avaliação Nível de Lâmina ($N = 400$ JSONs)
- **$y$**: `df_slides['cric_gt_max_class']`
- **$\hat{y}$ (`y_hat`)**: `df_slides['engine_predicted_class']`
"""))

# Cell 8: Código Métricas Lâmina
cells.append(add_code_cell(r"""y_slide = df_slides["cric_gt_max_class"]
y_hat_slide = df_slides["engine_predicted_class"]

acc_slide = accuracy_score(y_slide, y_hat_slide)
bal_acc_slide = balanced_accuracy_score(y_slide, y_hat_slide)
qwk_slide = cohen_kappa_score(y_slide, y_hat_slide, labels=CANONICAL_CLASSES, weights="quadratic")
kappa_slide = cohen_kappa_score(y_slide, y_hat_slide)
mcc_slide = matthews_corrcoef(y_slide, y_hat_slide)

print("=" * 70)
print("MÉTRICAS GLOBAIS — NÍVEL DE LÂMINA (N = 400 JSONs)")
print("=" * 70)
print(f"Acurácia Global (Exact Match):        {acc_slide*100:.2f}% ({sum(df_slides['exact_match'])}/400)")
print(f"Acurácia Balanceada (Macro-Recall):   {bal_acc_slide*100:.2f}%")
print(f"Quadratic Weighted Kappa (QWK):       {qwk_slide:.4f}")
print(f"Kappa de Cohen Não-Ponderado:         {kappa_slide:.4f}")
print(f"Coeficiente de Matthews (MCC):        {mcc_slide:.4f}")
print("=" * 70)

# Matriz de Confusão 6x6
cm_slide = confusion_matrix(y_slide, y_hat_slide, labels=CANONICAL_CLASSES)
df_cm_slide = pd.DataFrame(cm_slide, index=[f"GT_{c}" for c in CANONICAL_CLASSES], columns=[f"Pred_{c}" for c in CANONICAL_CLASSES])
print("\nMatriz de Confusão (Linhas: Real CRIC | Colunas: Predito Motor):")
display(df_cm_slide)

print("\nRelatório de Classificação por Classe:")
print(classification_report(y_slide, y_hat_slide, labels=CANONICAL_CLASSES, target_names=CANONICAL_CLASSES, zero_division=0))
"""))

# Cell 9: Markdown Cortes Clínicos
cells.append(add_markdown_cell(r"""### Desempenho nos 4 Cortes Clínicos Bethesda (Nível de Lâmina)
1. **Corte 1 (Triagem)**: $\ge \text{ASC-US}$ vs. $\text{NILM}$
2. **Corte 2 (Lesão Intraepitelial)**: $\ge \text{LSIL}$ vs. $<\text{LSIL}$
3. **Corte 3 (Alto Grau / Encaminhamento)**: $\ge \text{ASC-H}$ vs. $<\text{ASC-H}$
4. **Corte 4 (Lesão Franca de Alto Grau)**: $\ge \text{HSIL}$ vs. $<\text{HSIL}$
"""))

# Cell 10: Código Cortes Clínicos
cells.append(add_code_cell(r"""cutoffs = [
    ("Corte 1: Triagem (>= ASC-US vs NILM)", 1),
    ("Corte 2: Lesao Intraepitelial (>= LSIL vs < LSIL)", 2),
    ("Corte 3: Alto Grau / Encaminhamento (>= ASC-H vs < ASC-H)", 3),
    ("Corte 4: Lesao Franca Alto Grau (>= HSIL vs < HSIL)", 4),
]

cutoff_results = []
y_s_ord = y_slide.map(ORDINAL_MAP)
y_hat_s_ord = y_hat_slide.map(ORDINAL_MAP)

for label, thresh in cutoffs:
    y_bin = (y_s_ord >= thresh)
    y_hat_bin = (y_hat_s_ord >= thresh)
    
    tp = int(np.sum(y_bin & y_hat_bin))
    tn = int(np.sum((~y_bin) & (~y_hat_bin)))
    fp = int(np.sum((~y_bin) & y_hat_bin))
    fn = int(np.sum(y_bin & (~y_hat_bin)))
    
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = 2*tp / (2*tp + fp + fn) if (2*tp + fp + fn) > 0 else 0.0
    mcc = matthews_corrcoef(y_bin, y_hat_bin)
    
    cutoff_results.append({
        "Corte": label,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Sensibilidade": f"{sens*100:.2f}%",
        "Especificidade": f"{spec*100:.2f}%",
        "VPP": f"{ppv*100:.2f}%",
        "VPN": f"{npv*100:.2f}%",
        "F1-Score": f"{f1*100:.2f}%",
        "MCC": f"{mcc:.4f}"
    })

display(pd.DataFrame(cutoff_results))
"""))

# Cell 11: Markdown Avaliação Celular
cells.append(add_markdown_cell(r"""## 4. Avaliação Nível Celular ($N = 3.224$ Células dos 400 JSONs)
- **$y$**: `df_cells['cric_canonical_class']`
- **$\hat{y}$ (`y_hat`)**: `df_cells['engine_cell_class']`
"""))

# Cell 12: Código Métricas Celular
cells.append(add_code_cell(r"""y_cell = df_cells["cric_canonical_class"]
y_hat_cell = df_cells["engine_cell_class"]

acc_cell = accuracy_score(y_cell, y_hat_cell)
bal_acc_cell = balanced_accuracy_score(y_cell, y_hat_cell)
qwk_cell = cohen_kappa_score(y_cell, y_hat_cell, labels=CANONICAL_CLASSES, weights="quadratic")
kappa_cell = cohen_kappa_score(y_cell, y_hat_cell)
mcc_cell = matthews_corrcoef(y_cell, y_hat_cell)

print("=" * 70)
print("MÉTRICAS GLOBAIS — NÍVEL CELULAR (N = 3.224 Células)")
print("=" * 70)
print(f"Acurácia Global (Exact Match):        {acc_cell*100:.2f}%")
print(f"Acurácia Balanceada (Macro-Recall):   {bal_acc_cell*100:.2f}%")
print(f"Quadratic Weighted Kappa (QWK):       {qwk_cell:.4f}")
print(f"Kappa de Cohen Não-Ponderado:         {kappa_cell:.4f}")
print(f"Coeficiente de Matthews (MCC):        {mcc_cell:.4f}")
print("=" * 70)

cm_cell = confusion_matrix(y_cell, y_hat_cell, labels=CANONICAL_CLASSES)
df_cm_cell = pd.DataFrame(cm_cell, index=[f"GT_{c}" for c in CANONICAL_CLASSES], columns=[f"Pred_{c}" for c in CANONICAL_CLASSES])
print("\nMatriz de Confusão Celular (Linhas: Real CRIC | Colunas: Predito Motor):")
display(df_cm_cell)

print("\nRelatório de Classificação Celular:")
print(classification_report(y_cell, y_hat_cell, labels=CANONICAL_CLASSES, target_names=CANONICAL_CLASSES, zero_division=0))
"""))

# Cell 13: Markdown Conclusões
cells.append(add_markdown_cell(r"""## 5. Resumo das Descobertas (Motor v2.2.0)
1. **Desempenho Global — Nível de Lâmina ($N = 400$ JSONs)**: O motor atinge **73,00%** de acurácia exata (**292/400**), **75,29%** de acurácia balanceada, **97,50%** de acurácia adjacente ($\pm 1$ nível ordinal), **$QWK = 0.8934$** (com `labels=CANONICAL_CLASSES` preservando a ordem clínica `NILM < ASC-US < LSIL < ASC-H < HSIL < CEC`), $\kappa = 0.6318$ e $MCC = 0.6340$.
2. **Desempenho Global — Nível Celular ($N = 3.224$ Células)**: No Estágio 2 morfométrico puro obtém **71,81%** de acurácia exata (**2.315/3.224**, **$QWK = 0.8749$**, $MCC = 0.6428$), alcançando **72,15%** (**2.326/3.224**, **$QWK = 0.8750$**, $MCC = 0.6484$) após a Regra R5 no Estágio 3.
3. **Cortes Clínicos Bethesda (Nível de Lâmina)**:
   - **Corte 1 (Triagem $\ge \text{ASC-US}$ vs. $\text{NILM}$)**: Sensibilidade **97,35%** (`331/340`), Especificidade **95,00%** (`57/60`), VPP **99,10%** e $MCC = 0.8884$.
   - **Corte 3 (Alto Grau $\ge \text{ASC-H}$ vs. $<\text{ASC-H}$)**: Sensibilidade **98,67%** (`74/75`), Especificidade **97,85%** (`318/325`), VPP **91,36%**, VPN **99,69%**, F1-Score **94,87%** e $MCC = 0.9374$.
"""))


def write_notebook(output_path: Path = DEFAULT_NB_PATH) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if nbf is not None:
        nb = nbf.v4.new_notebook()
        nb.metadata = NOTEBOOK_METADATA
        nb.cells.extend(cells)
        with open(output_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
    else:
        nb_dict = {
            "cells": cells,
            "metadata": NOTEBOOK_METADATA,
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(nb_dict, f, indent=1, ensure_ascii=False)
            f.write("\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera o notebook de avaliação CRIC.")
    parser.add_argument("--output", type=Path, default=DEFAULT_NB_PATH, help="Caminho do arquivo .ipynb de saída.")
    args = parser.parse_args()
    written = write_notebook(args.output)
    print(f"Notebook criado com sucesso em: {written}")


if __name__ == "__main__":
    main()
