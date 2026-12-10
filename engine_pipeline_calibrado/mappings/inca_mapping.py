"""
Mapeamento determinístico entre o Sistema Bethesda (TBS 2014 / Nayar & Wilbur 2015)
e a Nomenclatura Brasileira para Laudos Citopatológicos Cervicais (INCA, 3ª ed., 2012 / 2016).

Fundamentação:
- Documento Base do Projeto: Tabela 10 (Material_Regras_Bethesda-1.pdf)
- INCA (2012): Nomenclatura brasileira para laudos citopatológicos cervicais.
- INCA (2016): Diretrizes brasileiras para o rastreamento do câncer do colo do útero.
"""

from typing import Dict, List, Optional


# Dicionário determinístico de tradução Bethesda -> INCA (Tabela 10)
BETHESDA_TO_INCA_MAP: Dict[str, str] = {
    # Linhagem Escamosa
    "NILM": "Negativo para lesão intraepitelial ou malignidade",
    "ASC-US": "Células escamosas atípicas de significado indeterminado, possivelmente não neoplásicas (ASC-US)",
    "ASC-H": "Células escamosas atípicas de significado indeterminado, não se podendo excluir lesão de alto grau (ASC-H)",
    "LSIL": "Lesão intraepitelial escamosa de baixo grau (LSIL / NIC 1)",
    "HSIL": "Lesão intraepitelial escamosa de alto grau (HSIL / NIC 2 e NIC 3)",
    "HSIL com características suspeitas de invasão": "Lesão intraepitelial escamosa de alto grau com características suspeitas de microinvasão",
    "CEC": "Carcinoma epidermoide invasor",

    # Linhagem Glandular
    "AGC": "Células glandulares atípicas de significado indeterminado (AGC)",
    "AGC sem outra especificação (NOS)": "Células glandulares atípicas de significado indeterminado, sem outra especificação",
    "AGC (sem outra especificação / NOS)": "Células glandulares atípicas de significado indeterminado, sem outra especificação",
    "AGC de origem endocervical": "Células glandulares atípicas de significado indeterminado, de origem endocervical",
    "AGC (origem endocervical)": "Células glandulares atípicas de significado indeterminado, de origem endocervical",
    "AGC de origem endometrial": "Células glandulares atípicas de significado indeterminado, de origem endometrial",
    "AGC (origem endometrial)": "Células glandulares atípicas de significado indeterminado, de origem endometrial",
    "AGC favorecendo neoplasia": "Células glandulares atípicas de significado indeterminado, favorecendo neoplasia",
    "AIS": "Adenocarcinoma in situ",
    "Adenocarcinoma in situ (AIS)": "Adenocarcinoma in situ",
    "Adenocarcinoma": "Adenocarcinoma invasor",
    "Adenocarcinoma invasor": "Adenocarcinoma invasor",
    "Adenocarcinoma endocervical": "Adenocarcinoma invasor de origem endocervical",
    "Adenocarcinoma endometrial": "Adenocarcinoma invasor de origem endometrial",
    "Adenocarcinoma extrauterino": "Adenocarcinoma invasor de origem extrauterina",
    "Adenocarcinoma sem outra especificação (NOS)": "Adenocarcinoma invasor, sem outra especificação",
    "Adenocarcinoma (sem outra especificação / NOS)": "Adenocarcinoma invasor, sem outra especificação",
    "Adenocarcinoma (endocervical)": "Adenocarcinoma invasor de origem endocervical",
    "Adenocarcinoma (endometrial)": "Adenocarcinoma invasor de origem endometrial",
    "Adenocarcinoma (extrauterino)": "Adenocarcinoma invasor de origem extrauterina",

    # Outras Neoplasias Malignas e Achados Especiais (TBS 2014)
    "Outras neoplasias malignas": "Outras neoplasias malignas",
    "Células endometriais em mulher com 45 anos ou mais": "Células endometriais normais na pós-menopausa ou em mulheres com 45 anos ou mais",
    "Células endometriais citologicamente benignas em mulher com 45 anos ou mais": "Células endometriais normais na pós-menopausa ou em mulheres com 45 anos ou mais",
    "Presença de células endometriais em mulher com 45 anos ou mais": "Presença de células endometriais na pós-menopausa ou em mulheres com 45 anos ou mais",
    "Células endometriais atípicas em mulher com 45 anos ou mais": "Células endometriais atípicas",
    "Presença de células glandulares benignas pós-histerectomia": "Presença de células glandulares benignas pós-histerectomia",
    "Células glandulares benignas pós-histerectomia": "Presença de células glandulares benignas pós-histerectomia",
}


# Mapeamento complementar de organismos e achados reativos (Camada D)
ORGANISMS_INCA_MAP: Dict[str, str] = {
    "Trichomonas vaginalis": "Trichomonas vaginalis",
    "Candida": "Fungos morfologicamente consistentes com Candida sp.",
    "Vaginose bacteriana": "Flora bacteriana sugestiva de vaginose bacteriana (Gardnerella / Mobiluncus)",
    "Actinomyces": "Bactérias morfologicamente compatíveis com Actinomyces sp.",
    "Herpes": "Efeito citopático compatível com Vírus do Herpes Simples",
    "Citomegalovírus": "Efeito citopático compatível com Citomegalovírus",
}

REACTIVE_CHANGES_INCA_MAP: Dict[str, str] = {
    "Inflamação": "Alterações celulares reativas associadas com inflamação (inclui reparo típico)",
    "Radiação": "Alterações celulares reativas associadas com radioterapia",
    "DIU": "Alterações celulares reativas associadas com dispositivo intrauterino (DIU)",
    "Atrofia": "Atrofia com inflamação (vaginite atrófica)",
    "Metaplasia escamosa": "Metaplasia escamosa típica",
}


def map_bethesda_category_to_inca(category: str) -> str:
    """
    Traduz uma categoria diagnóstica do Sistema Bethesda para a Nomenclatura Brasileira do INCA.
    Caso a sigla não esteja mapeada diretamente, retorna a própria sigla com nota de adaptação.
    """
    cleaned = category.strip()
    if cleaned in BETHESDA_TO_INCA_MAP:
        return BETHESDA_TO_INCA_MAP[cleaned]

    # Busca por correspondência de prefixo ou variações comuns
    for key, value in BETHESDA_TO_INCA_MAP.items():
        if cleaned.upper() == key.upper():
            return value

    if cleaned.lower().startswith("outras neoplasias malignas:"):
        return cleaned

    return f"Categoria Bethesda: {cleaned}"


def map_bethesda_list_to_inca(categories: List[str]) -> List[str]:
    """
    Traduz uma lista multivalorada de diagnósticos Bethesda (ex: ["LSIL", "ASC-H"] ou ["HSIL", "AGC"])
    para seus termos correspondentes oficiais do INCA.
    """
    translated: List[str] = []
    for cat in categories:
        tr = map_bethesda_category_to_inca(cat)
        if tr not in translated:
            translated.append(tr)
    return translated


def format_endometrial_cell_note_inca(
    patient_age: int,
    is_benign: Optional[bool] = True,
) -> str:
    """
    Retorna o texto padronizado do INCA / Bethesda para presença de células endometriais
    em mulheres com 45 anos ou mais (Regra de Idade da Camada D).
    """
    if is_benign is False:
        return (
            f"Nota clínica obrigatória: Presença de células endometriais atípicas em mulher "
            f"com {patient_age} anos (enquadrada como AGC de origem endometrial; critério normativo: "
            f"idade ≥ 45 anos). Recomenda-se investigação endometrial direcionada."
        )
    if is_benign is None:
        return (
            f"Nota clínica obrigatória: Presença de células endometriais (sem confirmação "
            f"explícita de benignidade) em mulher com {patient_age} anos (critério normativo: "
            f"idade ≥ 45 anos). Recomenda-se correlação clínica com a data da última menstruação, "
            f"estado menopausal e terapia hormonal de reposição."
        )
    return (
        f"Nota clínica obrigatória: Presença de células endometriais citologicamente normais "
        f"em mulher com {patient_age} anos (critério normativo: idade ≥ 45 anos). "
        f"Recomenda-se correlação clínica com a data da última menstruação, estado menopausal e "
        f"terapia hormonal de reposição."
    )
