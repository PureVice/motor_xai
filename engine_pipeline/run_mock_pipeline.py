"""
Pipeline de Execução de Demonstração com Dados Mockados.
Consome o JSON gerado pelo Agente Segmentador + Morfometria (Grupo 1),
executa o BethesdaDeterministicRuleEngine e salva o laudo final estruturado.
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.rules_engine import BethesdaDeterministicRuleEngine
from schemas.models import SlideInputData


def main():
    root_dir = Path(__file__).resolve().parent
    config_file = root_dir / "config" / "thresholds.yaml"
    mock_input_file = root_dir / "data" / "mock_morfometria_input.json"
    output_dir = root_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json_file = output_dir / "laudo_canonico_output.json"

    print("=" * 95)
    print("PIPELINE MULTIAGENTE XAI - EXECUÇÃO DO MOTOR DETERMINÍSTICO COM DADOS MOCKADOS")
    print("=" * 95)
    print(f"-> Arquivo de Configuração (YAML): {config_file.name}")
    print(f"-> Arquivo de Entrada (JSON Morfometria): {mock_input_file.name}\n")

    # 1. Carrega o arquivo JSON mockado vindo da etapa de Morfometria
    with open(mock_input_file, "r", encoding="utf-8") as f:
        raw_json_data = json.load(f)

    # 2. Inicializa o motor de regras
    engine = BethesdaDeterministicRuleEngine(config_file)

    # 3. Executa a avaliação da lâmina
    report = engine.evaluate_slide(raw_json_data)

    # 4. Salva o laudo completo em JSON
    if hasattr(report, "model_dump"):
        report_dict = report.model_dump()
    else:
        report_dict = report.dict()

    with open(output_json_file, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, ensure_ascii=False)

    # 5. Exibição Detalhada e Formatada
    calib = report.audit_log.calibration
    print("-------------------------------------------------------------------------------------------")
    print(f"IDENTIFICAÇÃO DA LÂMINA: {report.slide_id}")
    print("-------------------------------------------------------------------------------------------")
    if calib:
        print(f"ESTÁGIO 1 - CALIBRAÇÃO INTRA-LÂMINA POR REFERÊNCIA INTERNA:")
        print(f"  • Células intermediárias normais utilizadas: {calib.reference_cells_count}")
        print(f"  • A_ref (Área Nuclear Mediana): {calib.median_nuclear_area_um2} µm²")
        print(f"  • OD_ref (Densidade Óptica Mediana): {calib.median_optical_density}")
        print(f"  • E_ref (Entropia da Cromatina Mediana): {calib.median_chromatin_entropy}")
        print(f"  • Fallback de reserva utilizado: {calib.is_fallback_used}")
    else:
        print("ESTÁGIO 1 - CALIBRAÇÃO INTRA-LÂMINA NÃO EXECUTADA (Amostra Rejeitada Pré-Analiticamente)")

    print("\n-------------------------------------------------------------------------------------------")
    print("ESTRUTURA CANÔNICA DO LAUDO BETHESDA (6 BLOCOS NORMATIVOS):")
    print("-------------------------------------------------------------------------------------------")
    print(f"[BLOCO 1] Tipo de Exame:")
    print(f"          {report.specimen_type}")

    print(f"\n[BLOCO 2] Adequabilidade da Amostra (Camada A):")
    print(f"          Status: {report.adequacy.status.value}")
    print(f"          Revogação Aplicada: {report.adequacy.revocation_applied}")
    print(f"          Zona de Transformação (JEC): {report.adequacy.transformation_zone_note}")
    if report.adequacy.partial_obscuration_note:
        print(f"          Nota de Obscurecimento: {report.adequacy.partial_obscuration_note}")

    gen_cat_str = report.general_categorization.value if report.general_categorization else "Não aplicável / Não categorizada (amostra insatisfatória ou rejeitada)"
    print(f"\n[BLOCO 3] Categorização Geral:")
    print(f"          {gen_cat_str}")

    print(f"\n[BLOCO 4] Interpretação / Resultado Citopatológico (Camada B):")
    print(f"          Categorias Bethesda Ativadas: {report.interpretation.bethesda_categories}")
    print(f"          Nomenclatura Brasileira (INCA):")
    for inca_desc in report.interpretation.inca_classification:
        print(f"            * {inca_desc}")
    print(f"          Resumo Narrativo: {report.interpretation.summary_narrative}")

    print(f"\n[BLOCO 5] Revisão Automatizada e Testes Auxiliares:")
    print(f"          {report.ancillary_testing_and_automated_review.automated_review}")

    print(f"\n[BLOCO 6] Notas Citopatológicas e Qualificadores (Camada D):")
    print(f"          Microrganismos: {report.educational_notes.organisms_detected}")
    print(f"          Alterações Reativas: {report.educational_notes.reactive_changes}")

    print("\n-------------------------------------------------------------------------------------------")
    print(f"RASTRO DE AUDITORIA E EXPLICABILIDADE XAI ({report.audit_log.rules_fired_count} REGRAS DISPARADAS):")
    print("-------------------------------------------------------------------------------------------")
    for r in report.audit_log.rules_fired:
        target_info = f"[{r.target_level} {r.target_id or ''}]" if r.target_id else f"[{r.target_level}]"
        print(f"  [Estágio {r.stage}] {r.rule_id:<32} {target_info:<32} : {r.description}")

    print("\n" + "=" * 95)
    print(f"LAUDO CANÔNICO COMPLETO EXPORTADO COM SUCESSO PARA: {output_json_file}")
    print("=" * 95 + "\n")


if __name__ == "__main__":
    main()
