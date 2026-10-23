"""
Módulo Desacoplado: Camada E — Recomendação de Conduta Clínica
Diretrizes: INCA (2016) / ASCCP (2019 Consensus Guidelines)

ATENÇÃO ARQUITETURAL:
Conforme especificado no Apêndice A (Seção A.7 e Tabela A.4), este módulo
permanece ESTRITAMENTE DESACOPLADO do Motor de Regras Bethesda.
O motor termina sua responsabilidade no laudo terminológico determinístico.
As recomendações de conduta dependem de status de HPV-DNA, histórico de rastreamento,
idade da paciente e diretrizes governamentais que sofrem revisões frequentes.
"""

from typing import List, Dict, Any, Optional
from schemas.models import BethesdaDiagnosticReport, AdequacyStatus


def recommend_clinical_management(
    report: BethesdaDiagnosticReport,
    hpv_dna_positive: Optional[bool] = None,
    previous_abnormal_history: bool = False
) -> Dict[str, Any]:
    """
    Gera recomendações de conduta clínica conforme diretrizes do INCA (2016) e ASCCP (2019).
    
    Args:
        report: Laudo canônico emitido pelo BethesdaDeterministicRuleEngine.
        hpv_dna_positive: Resultado de teste molecular de HPV de alto risco (se realizado).
        previous_abnormal_history: Se a paciente possui histórico pregresso de lesão precursora.
        
    Returns:
        Dicionário com a recomendação formal de seguimento, conduta imediata e referência normativa.
    """
    if report.adequacy.status == AdequacyStatus.UNSATISFACTORY:
        return {
            "conduta_imediata": "Repetição do exame citopatológico",
            "intervalo": "6 a 12 semanas",
            "justificativa": f"Amostra insatisfatória ({'; '.join(report.adequacy.reasons)}).",
            "diretriz": "Diretrizes Brasileiras para o Rastreamento do Câncer do Colo do Útero (INCA 2016)"
        }

    categories = report.interpretation.bethesda_categories

    # 1. Carcinoma Epidermoide (CEC) ou Adenocarcinoma
    if any(c in ["CEC", "Adenocarcinoma", "AIS"] for c in categories):
        return {
            "conduta_imediata": "Encaminhamento IMEDIATO para Colposcopia e Biópsia / Oncologia Ginecológica",
            "intervalo": "Urgente",
            "justificativa": "Suspeita ou evidência citopatológica de neoplasia invasora ou adenocarcinoma in situ.",
            "diretriz": "INCA 2016 / ASCCP 2019"
        }

    # 2. HSIL ou ASC-H (Alto Grau)
    if any(c in ["HSIL", "ASC-H", "AGC favorecendo neoplasia"] for c in categories):
        return {
            "conduta_imediata": "Encaminhamento para Colposcopia",
            "intervalo": "Até 30 dias",
            "justificativa": (
                "Achado de alto risco (HSIL / ASC-H). Alto valor preditivo positivo para lesões precursoras "
                "graves (NIC 2/3) ou invasão."
            ),
            "diretriz": "INCA 2016, Seção 4.3"
        }

    # 3. AGC (Células Glandulares Atípicas)
    if any("AGC" in c for c in categories):
        return {
            "conduta_imediata": "Colposcopia com avaliação endocervical (e endometrial se >= 35 anos ou suspeita)",
            "intervalo": "Até 30 dias",
            "justificativa": "Investigação obrigatória de canal endocervical e cavidade uterina.",
            "diretriz": "INCA 2016"
        }

    # 4. LSIL (Baixo Grau)
    if "LSIL" in categories:
        return {
            "conduta_imediata": "Repetição citológica em 6 meses (se >= 25 anos)",
            "intervalo": "6 meses",
            "justificativa": "Alta probabilidade de regressão espontânea de infecção transitória por HPV.",
            "diretriz": "INCA 2016, Tabela 2"
        }

    # 5. ASC-US (Incerteza de Baixo Grau)
    if "ASC-US" in categories:
        if hpv_dna_positive is True:
            return {
                "conduta_imediata": "Colposcopia",
                "intervalo": "Até 60 dias",
                "justificativa": "ASC-US com teste de HPV de alto risco positivo (triage positiva).",
                "diretriz": "ASCCP 2019 / INCA 2016"
            }
        return {
            "conduta_imediata": "Repetição citológica em 6 meses (se >= 30 anos) ou 12 meses (se 25-29 anos)",
            "intervalo": "6 a 12 meses",
            "justificativa": "Atipia de significado indeterminado, possivelmente não neoplásica.",
            "diretriz": "INCA 2016, Tabela 1"
        }

    # 6. NILM (Negativo)
    return {
        "conduta_imediata": "Seguimento trienal de rotina (após dois exames anuais normais consecutivos)",
        "intervalo": "3 anos",
        "justificativa": "Ausência de atipias epiteliais ou lesões neoplásicas.",
        "diretriz": "Diretrizes Brasileiras para o Rastreamento do Câncer do Colo do Útero (INCA 2016)"
    }
