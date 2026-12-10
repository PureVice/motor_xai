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

from typing import Dict, Any, Optional, List, Set, Tuple
import unicodedata

from schemas.models import (
    BethesdaDiagnosticReport,
    AdequacyStatus,
    SquamousBethesdaCategory,
    GlandularBethesdaCategory,
    OtherMalignantBethesdaCategory,
)


_INCA_GUIDELINE = (
    "Diretrizes Brasileiras para o Rastreamento do Câncer do Colo do Útero (INCA 2016)"
)

_TIER_PRIORITY: Tuple[str, ...] = (
    "URGENT",
    "HIGH_RISK",
    "GLANDULAR",
    "LSIL",
    "ASC_US",
    "NILM",
)

_URGENT_EXACT: Set[str] = {
    SquamousBethesdaCategory.CEC.value,
    SquamousBethesdaCategory.HSIL_SUSPECT_INVASION.value,
    GlandularBethesdaCategory.AIS.value,
    GlandularBethesdaCategory.ADENOCARCINOMA.value,
    GlandularBethesdaCategory.ADENOCARCINOMA_ENDOCERVICAL.value,
    GlandularBethesdaCategory.ADENOCARCINOMA_ENDOMETRIAL.value,
    GlandularBethesdaCategory.ADENOCARCINOMA_EXTRAUTERINE.value,
    GlandularBethesdaCategory.ADENOCARCINOMA_NOS.value,
    OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value,
}

_HIGH_RISK_EXACT: Set[str] = {
    SquamousBethesdaCategory.HSIL.value,
    SquamousBethesdaCategory.ASC_H.value,
    GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA.value,
}

_GLANDULAR_EXACT: Set[str] = {
    GlandularBethesdaCategory.AGC_NOS.value,
    GlandularBethesdaCategory.AGC_ENDOCERVICAL.value,
    GlandularBethesdaCategory.AGC_ENDOMETRIAL.value,
}


def _strip_accents_lower(text: str) -> str:
    """Normaliza rótulos Bethesda removendo diacríticos e padronizando caixa."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).strip().casefold()


_URGENT_NORM: Set[str] = {_strip_accents_lower(c) for c in _URGENT_EXACT}
_HIGH_RISK_NORM: Set[str] = {_strip_accents_lower(c) for c in _HIGH_RISK_EXACT}
_GLANDULAR_NORM: Set[str] = {_strip_accents_lower(c) for c in _GLANDULAR_EXACT}


def _classify_category_tier(category: str) -> Optional[str]:
    """Mapeia uma categoria Bethesda (canônica ou variante conhecida) para o nível clínico."""
    cleaned = category.strip()
    norm = _strip_accents_lower(cleaned)
    if not norm:
        return None

    # 1. Urgente: CEC, HSIL com suspeita de invasão, AIS, Adenocarcinomas, Outras neoplasias malignas
    if (
        cleaned in _URGENT_EXACT
        or norm in _URGENT_NORM
        or norm == "adenocarcinoma"
        or norm.startswith("adenocarcinoma ")
        or norm.startswith("adenocarcinoma(")
        or "adenocarcinoma in situ" in norm
        or norm == "outras neoplasias malignas"
        or norm.startswith("outras neoplasias malignas:")
    ):
        return "URGENT"

    # 2. Alto Risco: HSIL, ASC-H, AGC favorecendo neoplasia
    if cleaned in _HIGH_RISK_EXACT or norm in _HIGH_RISK_NORM:
        return "HIGH_RISK"

    # 3. Glandular restante: AGC*
    if (
        cleaned in _GLANDULAR_EXACT
        or norm in _GLANDULAR_NORM
        or norm == "agc"
        or norm.startswith("agc ")
        or norm.startswith("agc(")
    ):
        return "GLANDULAR"

    # 4. Baixo Grau: LSIL
    if cleaned == SquamousBethesdaCategory.LSIL.value or norm == "lsil":
        return "LSIL"

    # 5. Incerteza: ASC-US
    if cleaned == SquamousBethesdaCategory.ASC_US.value or norm == "asc-us":
        return "ASC_US"

    # 6. Negativo: NILM
    if cleaned == SquamousBethesdaCategory.NILM.value or norm == "nilm":
        return "NILM"

    return None


def recommend_clinical_management(
    report: BethesdaDiagnosticReport,
    hpv_dna_positive: Optional[bool] = None,
    previous_abnormal_history: bool = False,
    patient_age: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Gera recomendações de conduta clínica conforme diretrizes do INCA (2016) e ASCCP (2019).

    Args:
        report: Laudo canônico emitido pelo BethesdaDeterministicRuleEngine.
        hpv_dna_positive: Resultado de teste molecular de HPV de alto risco (se realizado).
        previous_abnormal_history: Se a paciente possui histórico pregresso de lesão precursora.
        patient_age: Idade opcional da paciente em anos (0 a 120) para estratificação etária
            determinística em LSIL, ASC-US e AGC.

    Returns:
        Dicionário com a recomendação formal de seguimento, conduta imediata e referência normativa.
    """
    if patient_age is not None and (
        isinstance(patient_age, bool) or not isinstance(patient_age, int) or patient_age < 0 or patient_age > 120
    ):
        raise ValueError(f"Idade da paciente inválida para conduta clínica: {patient_age!r}.")

    # Gate de adequabilidade ANTES de qualquer categoria diagnóstica
    if report.adequacy.status == AdequacyStatus.REJECTED:
        reasons_txt = "; ".join(report.adequacy.reasons) if report.adequacy.reasons else "não especificado"
        return {
            "conduta_imediata": (
                "Nova coleta / regularização pré-analítica imediata (amostra rejeitada e não processada)"
            ),
            "intervalo": "Imediato",
            "justificativa": (
                f"Amostra rejeitada pré-analiticamente ({reasons_txt}). "
                "Não é possível emitir interpretação negativa ou seguimento de rotina."
            ),
            "diretriz": f"{_INCA_GUIDELINE} / TBS 2014 (Seção 2)",
        }

    if report.adequacy.status == AdequacyStatus.UNSATISFACTORY:
        reasons_txt = "; ".join(report.adequacy.reasons) if report.adequacy.reasons else "motivo não especificado"
        return {
            "conduta_imediata": "Repetição do exame citopatológico",
            "intervalo": "6 a 12 semanas",
            "justificativa": f"Amostra insatisfatória ({reasons_txt}).",
            "diretriz": _INCA_GUIDELINE,
        }

    if report.adequacy.status != AdequacyStatus.SATISFACTORY:
        raise ValueError(f"Status de adequabilidade desconhecido na Camada E: {report.adequacy.status!r}.")

    raw_categories = report.interpretation.bethesda_categories or []
    categories: List[str] = [c.strip() for c in raw_categories if isinstance(c, str) and c.strip()]

    # Fail-safe explícito: amostra satisfatória sem categorias não pode cair em NILM
    if not categories:
        raise ValueError(
            "Laudo satisfatório sem categorias Bethesda informadas; "
            "encaminhar para revisão citopatológica especializada."
        )

    classified: List[Tuple[str, Optional[str]]] = [
        (cat, _classify_category_tier(cat)) for cat in categories
    ]
    unknown_categories = [cat for cat, tier in classified if tier is None]
    if unknown_categories:
        raise ValueError(
            f"Categoria(s) Bethesda não reconhecida(s) na Camada E: {unknown_categories}. "
            "Encaminhar para revisão citopatológica e clínica especializada."
        )

    tiers = {tier for _, tier in classified if tier is not None}
    highest_tier = next(t for t in _TIER_PRIORITY if t in tiers)

    # 1. Urgente (CEC, HSIL suspeito de invasão, AIS, Adenocarcinomas, Outras neoplasias malignas)
    if highest_tier == "URGENT":
        return {
            "conduta_imediata": "Encaminhamento IMEDIATO para Colposcopia e Biópsia / Oncologia Ginecológica",
            "intervalo": "Urgente",
            "justificativa": (
                "Suspeita ou evidência citopatológica de neoplasia invasora, microinvasora, "
                f"adenocarcinoma in situ ou neoplasia maligna não-epitelial ({', '.join(categories)})."
            ),
            "diretriz": "INCA 2016 / ASCCP 2019",
        }

    # 2. Alto Risco (HSIL, ASC-H, AGC favorecendo neoplasia)
    if highest_tier == "HIGH_RISK":
        has_agc_fn = any(
            _strip_accents_lower(c) == _strip_accents_lower(GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA.value)
            for c in categories
        )
        conduta = (
            "Encaminhamento para Colposcopia (com avaliação endocervical/endometrial)"
            if has_agc_fn
            else "Encaminhamento para Colposcopia"
        )
        age_note = (
            " Em pacientes < 25 anos, priorizar confirmação histopatológica por biópsia antes de conduta excisional."
            if (patient_age is not None and patient_age < 25 and not has_agc_fn)
            else ""
        )
        return {
            "conduta_imediata": conduta,
            "intervalo": "Até 30 dias",
            "justificativa": (
                f"Achado de alto risco ({', '.join(categories)}). Alto valor preditivo positivo para "
                f"lesões precursoras graves (NIC 2/3) ou neoplasia glandular.{age_note}"
            ),
            "diretriz": "INCA 2016, Seção 4.3",
        }

    # 3. Glandular restante (AGC NOS / endocervical / endometrial)
    if highest_tier == "GLANDULAR":
        has_endometrial = any("endometrial" in _strip_accents_lower(c) for c in categories)
        if has_endometrial or (patient_age is not None and patient_age >= 35):
            conduta = "Colposcopia com avaliação endocervical e investigação endometrial"
            justificativa = (
                "Investigação obrigatória de canal endocervical e cavidade uterina "
                "(origem endometrial e/ou idade >= 35 anos)."
            )
        elif patient_age is not None and patient_age < 35:
            conduta = (
                "Colposcopia com avaliação endocervical "
                "(investigação endometrial indicada se sangramento anormal ou fatores de risco)"
            )
            justificativa = (
                "Investigação obrigatória do canal endocervical; paciente < 35 anos sem origem endometrial "
                "declarada (avaliação endometrial conforme clínica)."
            )
        else:
            conduta = (
                "Colposcopia com avaliação endocervical "
                "(e endometrial se >= 35 anos ou suspeita clínica)"
            )
            justificativa = "Investigação obrigatória de canal endocervical e cavidade uterina."

        return {
            "conduta_imediata": conduta,
            "intervalo": "Até 30 dias",
            "justificativa": justificativa,
            "diretriz": "INCA 2016, Seção 4.4",
        }

    # 4. Baixo Grau (LSIL)
    if highest_tier == "LSIL":
        if previous_abnormal_history:
            return {
                "conduta_imediata": (
                    "Encaminhamento para Colposcopia (persistência / histórico prévio alterado)"
                ),
                "intervalo": "Até 60 dias",
                "justificativa": (
                    "LSIL com histórico prévio alterado ou persistência citológica; "
                    "indicada avaliação colposcópica para afastar lesão de alto grau subjacente."
                ),
                "diretriz": "INCA 2016, Seção 4.2 / Tabela 2",
            }
        if patient_age is not None and patient_age < 25:
            return {
                "conduta_imediata": "Repetição citológica em 3 anos (ou ao completar 25 anos)",
                "intervalo": "3 anos",
                "justificativa": (
                    "LSIL em paciente < 25 anos sem histórico prévio alterado: "
                    "altíssima probabilidade de regressão espontânea de infecção transitória por HPV."
                ),
                "diretriz": "INCA 2016, Seção 4.2 / Tabela 2",
            }
        if patient_age is not None and patient_age >= 25:
            return {
                "conduta_imediata": "Repetição citológica em 6 meses",
                "intervalo": "6 meses",
                "justificativa": (
                    "LSIL em paciente >= 25 anos: alta probabilidade de regressão espontânea "
                    "de infecção transitória por HPV."
                ),
                "diretriz": "INCA 2016, Tabela 2",
            }
        return {
            "conduta_imediata": "Repetição citológica em 6 meses (se >= 25 anos) ou 3 anos (se < 25 anos)",
            "intervalo": "6 meses",
            "justificativa": "Alta probabilidade de regressão espontânea de infecção transitória por HPV.",
            "diretriz": "INCA 2016, Tabela 2",
        }

    # 5. Incerteza (ASC-US)
    if highest_tier == "ASC_US":
        if hpv_dna_positive is True:
            return {
                "conduta_imediata": "Colposcopia",
                "intervalo": "Até 60 dias",
                "justificativa": "ASC-US com teste de HPV de alto risco positivo (triagem positiva).",
                "diretriz": "ASCCP 2019 / INCA 2016",
            }
        if previous_abnormal_history:
            hpv_note = (
                " (mesmo com HPV-DNA negativo, devido ao risco cumulativo do histórico prévio)"
                if hpv_dna_positive is False
                else ""
            )
            return {
                "conduta_imediata": (
                    "Encaminhamento para Colposcopia (persistência / histórico prévio alterado)"
                ),
                "intervalo": "Até 60 dias",
                "justificativa": (
                    "ASC-US com histórico prévio alterado ou persistência citológica"
                    f"{hpv_note}; indicada investigação colposcópica."
                ),
                "diretriz": "INCA 2016, Seção 4.1 / Tabela 1",
            }

        hpv_neg_note = (
            " Teste de HPV de alto risco negativo indica baixo risco imediato de NIC 2+."
            if hpv_dna_positive is False
            else ""
        )
        diretriz_ascus = "INCA 2016, Tabela 1 / ASCCP 2019" if hpv_dna_positive is False else "INCA 2016, Tabela 1"

        if patient_age is not None and patient_age < 25:
            return {
                "conduta_imediata": "Repetição citológica em 3 anos",
                "intervalo": "3 anos",
                "justificativa": (
                    "ASC-US em paciente < 25 anos: atipia de significado indeterminado com alta taxa "
                    f"de regressão espontânea.{hpv_neg_note}"
                ),
                "diretriz": diretriz_ascus,
            }
        if patient_age is not None and 25 <= patient_age <= 29:
            return {
                "conduta_imediata": "Repetição citológica em 12 meses",
                "intervalo": "12 meses",
                "justificativa": (
                    "ASC-US em paciente de 25 a 29 anos: atipia de significado indeterminado, "
                    f"possivelmente não neoplásica.{hpv_neg_note}"
                ),
                "diretriz": diretriz_ascus,
            }
        if patient_age is not None and patient_age >= 30:
            return {
                "conduta_imediata": "Repetição citológica em 6 meses",
                "intervalo": "6 meses",
                "justificativa": (
                    "ASC-US em paciente >= 30 anos: atipia de significado indeterminado, "
                    f"possivelmente não neoplásica.{hpv_neg_note}"
                ),
                "diretriz": diretriz_ascus,
            }
        return {
            "conduta_imediata": (
                "Repetição citológica em 6 meses (se >= 30 anos), 12 meses (se 25-29 anos) ou 3 anos (se < 25 anos)"
            ),
            "intervalo": "6 a 12 meses",
            "justificativa": (
                f"Atipia de significado indeterminado, possivelmente não neoplásica.{hpv_neg_note}"
            ),
            "diretriz": diretriz_ascus,
        }

    # 6. NILM (explicitamente verificado)
    endometrial_note = (
        " Atenção: presença de células endometriais em mulher >= 45 anos requer correlação clínica "
        "com estado menopausal, fase menstrual e eventual sangramento uterino anormal."
        if report.interpretation.endometrial_cells_finding
        else ""
    )
    if previous_abnormal_history:
        return {
            "conduta_imediata": "Repetição citológica anual (até dois exames anuais normais consecutivos)",
            "intervalo": "1 ano",
            "justificativa": (
                "Resultado atual NILM em paciente com histórico prévio alterado; retorno ao rastreamento "
                f"trienal apenas após dois exames anuais normais consecutivos.{endometrial_note}"
            ),
            "diretriz": _INCA_GUIDELINE,
        }
    return {
        "conduta_imediata": "Seguimento trienal de rotina (após dois exames anuais normais consecutivos)",
        "intervalo": "3 anos",
        "justificativa": f"Ausência de atipias epiteliais ou lesões neoplásicas.{endometrial_note}",
        "diretriz": _INCA_GUIDELINE,
    }
