# Catálogo Organizado de Experimentos e Benchmarks (`engine_pipeline/experiments/`)

Este diretório centraliza **todos os scripts experimentais, comparativos e suítes de benchmark** do Motor de Regras Bethesda (`BethesdaDeterministicRuleEngine` e `BethesdaDifferentiableRuleEngine`), separados da suíte de testes unitários (`../tests/`).

> **Invariante Arquitetural:** Nenhum script deste diretório importa `segmentation_pipeline/` ou `guidelines/clinical_management.py`. Toda ingestão de dados externos ocorre exclusivamente via contrato JSON `SlideInputData` e metadados CSV.

---

## 1. Mapa de Organização de Scripts e Resultados

### 1.1 Suíte Modular Multi-Dataset (`experiments/benchmarks/`) — **APCDATA + CRIC Predito (`CellposeSAM Cx22`)**
Consome datasets externos no formato desacoplado de 4 braços fatoriais (`A1`, `A2`, `B1`, `B2`):

| Arquivo | Papel | Análogo no CRIC GT |
| :--- | :--- | :--- |
| [`benchmarks/common.py`](benchmarks/common.py) | Loader de `SlideInputData` + metadados CSV, normalização `SCC -> CEC`, métricas (6c, 3G, 4 cortes clínicos, QWK, MCC) e *Group Stratified K-Fold* sem *leakage* | Infraestrutura compartilhada |
| [`benchmarks/exp1_deterministic_factorial.py`](benchmarks/exp1_deterministic_factorial.py) | Avaliação fatorial 2×2 (`A1/A2/B1/B2`) × 3 perfis (`upstream_calibrated`, `upstream_wsi_calibrated`, `standard_bethesda`) em nível celular (S2/S3), imagem e caso + auditoria de FPs glandulares | `evaluate_cric_csv_benchmark.py` + `eval_original_vs_calibrado_2x2.py` |
| [`benchmarks/exp2_3_vs_6_classes.py`](benchmarks/exp2_3_vs_6_classes.py) | Comparação 6 classes vs. 3 macro-níveis (Esquema 3A), erros extremos (`NILM <-> Alto Grau`) e impacto dos FPs de segmentação (`A2 -> B2`) | `eval_3_vs_6_classes.py` |
| [`benchmarks/exp3_differentiable_and_ml_oof.py`](benchmarks/exp3_differentiable_and_ml_oof.py) | **Nested 5-Fold Group OOF** (3 treino / 1 dev interno / 1 teste trancado): Motor Diferenciável PyTorch vs. `LinearSoftmax` vs. `TabularMLP` + **Transferência Cross-Dataset** (`CRIC GT -> CRIC Pred`, `CRIC GT -> APCDATA`, `APCDATA -> CRIC Pred`) | `train_differentiable_rules_demo.py` + `eval_tabular_vs_rules_engine.py` |
| [`benchmarks/run_all_benchmarks.py`](benchmarks/run_all_benchmarks.py) | Orquestrador único: executa Exp 1–3 e gera JSONs, CSV consolidado, 4 figuras PNG, relatório Markdown e PDF executivo | Pipeline completo |

- **Resultados organizados em:** [`../../relatorios/2026-12-16_benchmarks-apcdata-e-cric-pred/`](../../relatorios/2026-12-16_benchmarks-apcdata-e-cric-pred/) (`relatorio.md`, `relatorio_apcdata_cric_pred.pdf`, `resultados/`, `figuras/`).
- **Teste de contrato correspondente:** [`../tests/test_external_benchmarks_contract.py`](../tests/test_external_benchmarks_contract.py).

---

### 1.2 Estudos Históricos e Comparativos no CRIC GT (400 Lâminas / 3.224 Células)

| Script | Finalidade | Relatório / Artefato Associado |
| :--- | :--- | :--- |
| [`eval_original_vs_calibrado_2x2.py`](eval_original_vs_calibrado_2x2.py) · [`generate_2x2_report_pdf.py`](generate_2x2_report_pdf.py) | Benchmark 2×2 WSI (`upstream_calibrated` vs. `upstream_wsi_calibrated`) | [`2026-12-04_comparacao-motor-original-vs-motor-calibrado/`](../../relatorios/2026-12-04_comparacao-motor-original-vs-motor-calibrado/relatorio.md) |
| [`eval_calibration_ab.py`](eval_calibration_ab.py) · [`generate_calibration_pdf.py`](generate_calibration_pdf.py) | Comparação A/B de calibração interna e WSI | [`2026-12-04_comparacao-calibracao-motor-regras/`](../../relatorios/2026-12-04_comparacao-calibracao-motor-regras/relatorio_calibracao.pdf) |
| [`eval_3_vs_6_classes.py`](eval_3_vs_6_classes.py) | Avaliação 3 macro-classes vs. 6 classes e arquitetura hierárquica 3→6 | [`2026-12-04_tarefa3-classificacao-3-vs-6-classes-hierarquica/`](../../relatorios/2026-12-04_tarefa3-classificacao-3-vs-6-classes-hierarquica/relatorio.md) |
| [`eval_tabular_vs_rules_engine.py`](eval_tabular_vs_rules_engine.py) | Comparação ML tabular (OOF) vs. Motor de Regras no CRIC GT | [`2026-12-04_tarefa5-classificador-tabular-vs-motor-regras/`](../../relatorios/2026-12-04_tarefa5-classificador-tabular-vs-motor-regras/relatorio.md) |
| [`train_differentiable_rules_demo.py`](train_differentiable_rules_demo.py) · [`generate_and_run_differentiable_notebook.py`](generate_and_run_differentiable_notebook.py) · [`generate_differentiable_report_pdf.py`](generate_differentiable_report_pdf.py) | Motor de Regras Diferenciável PyTorch (Nested 5-Fold OOF no CRIC GT + notebook visual + PDF) | [`2026-12-11_motor-regras-diferenciavel-pytorch/`](../../relatorios/2026-12-11_motor-regras-diferenciavel-pytorch/relatorio_motor_diferenciavel.pdf) |

---

## 2. Como Executar

```bash
# 1. Executar toda a suíte externa (APCDATA + CRIC Predito Cx22) e regenerar resultados, figuras, MD e PDF:
cd engine_pipeline
PYTHONIOENCODING=utf-8 .venv/bin/python experiments/benchmarks/run_all_benchmarks.py

# 2. Validar contrato, handshake WSI e bloqueio de lâminas vazias nos benchmarks externos:
PYTHONIOENCODING=utf-8 .venv/bin/python -m unittest tests/test_external_benchmarks_contract.py -v

# 3. Demo do Motor Diferenciável PyTorch no CRIC GT:
PYTHONIOENCODING=utf-8 .venv/bin/python experiments/train_differentiable_rules_demo.py
```

---

## 3. Convenção para Novos Experimentos

1. **Código de experimento:** colocar novos scripts reutilizáveis em `engine_pipeline/experiments/benchmarks/` (ou subpasta temática), nunca misturar código de experimento dentro de `tests/`.
2. **Saídas e relatórios:** gravar sempre sob `relatorios/<AAAA-MM-DD>_<slug>/` com a estrutura padrão:
   - `relatorio.md` (e opcionalmente `*.pdf`)
   - `resultados/` (`*.json`, `*.csv`)
   - `figuras/` (`*.png`)
3. **Anti-Leakage obrigatório:** todo experimento com treinamento ou calibração supervisionada deve usar particionamento agrupado por `case_id` (ou `image_id` quando independente) com separação estrita `Treino / Dev Interno / Teste Trancado`.
