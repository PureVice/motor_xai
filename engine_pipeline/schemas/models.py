"""
Modelos de dados tipados com Pydantic para o Motor de Regras Determinístico Bethesda (Grupo 1).
Implementação formal das estruturas do laudo canônico e do Subconjunto Mínimo de
Parâmetros Morfométricos para Citopatologia Cervical (Papanicolau - 07/10/2026):
  - Parâmetros primitivos mínimos (M1 a M8)
  - Parâmetros derivados neurossimbólicos (D1 a D10)
  - Parâmetros de patch e aglomerados (P1 a P10)
  - Metadados pré-analíticos e clínicos MÍNIMOS exigidos pelas regras numéricas do Bethesda
    (tipo de preparo, integridade/identificação da lâmina, idade para a regra endometrial ≥ 45 anos).

Referências:
- Nayar & Wilbur (2015): The Bethesda System for Reporting Cervical Cytology (3ª ed.)
- Documento de Trabalho (07/10/2026): Subconjunto Mínimo de Parâmetros Morfométricos
- INCA (2012): Nomenclatura brasileira para laudos citopatológicos cervicais
"""

from __future__ import annotations
import re
import unicodedata
from enum import Enum
from typing import List, Optional, Dict, Any, Union

try:
    from pydantic import BaseModel, Field, ConfigDict, model_validator, field_validator
    PYDANTIC_V2 = True
except ImportError:
    from pydantic import BaseModel, Field, root_validator, validator  # type: ignore
    ConfigDict = None  # type: ignore
    model_validator = None  # type: ignore
    field_validator = None  # type: ignore
    PYDANTIC_V2 = False


# ==============================================================================
# ENUMS E CONSTANTES DE DOMÍNIO BETHESDA
# ==============================================================================

class AdequacyStatus(str, Enum):
    """
    Status determinístico de adequabilidade da amostra (Camada A).
    No Bethesda 2014, a amostra rejeitada é um subtipo de 'Insatisfatória para avaliação'
    ('Specimen rejected/not processed'); aqui ela é um estado explícito e distinto para
    impedir qualquer processamento morfológico posterior.
    """
    SATISFACTORY = "SATISFATÓRIA PARA AVALIAÇÃO"
    UNSATISFACTORY = "INSATISFATÓRIA PARA AVALIAÇÃO"
    REJECTED = "INSATISFATÓRIA PARA AVALIAÇÃO — AMOSTRA REJEITADA / NÃO PROCESSADA"


class GeneralCategorization(str, Enum):
    """
    Categorização Geral de alto nível (Bethesda Bloco 3 — opcional no TBS 2014).
    Não é emitida (None) para amostras insatisfatórias ou rejeitadas: tais lâminas
    NÃO podem ser interpretadas como negativas.
    """
    NEGATIVE = "Negativo para lesão intraepitelial ou malignidade (NILM)"
    EPITHELIAL_ABNORMALITY = "Anormalidade em células epiteliais: ver Interpretação/Resultado"
    OTHER = "Outros: ver Interpretação/Resultado (ex.: células endometriais em mulher com 45 anos ou mais)"


class SpecimenPreparation(str, Enum):
    """Tipo de preparo da lâmina (Bloco 1). Determina o limiar mínimo de celularidade escamosa."""
    CONVENTIONAL = "CONVENTIONAL"
    LIQUID_BASED = "LIQUID_BASED"


SPECIMEN_PREPARATION_LABELS: Dict[SpecimenPreparation, str] = {
    SpecimenPreparation.CONVENTIONAL: "Citologia Convencional",
    SpecimenPreparation.LIQUID_BASED: "Citologia em Meio Líquido (CML)",
}

_CONVENTIONAL_ALIASES = {
    "CONVENTIONAL", "CONVENCIONAL", "CPS", "CITOLOGIA_CONVENCIONAL", "ESFREGACO",
    "CONVENTIONAL_SMEAR", "PAP_SMEAR",
}
_LIQUID_BASED_ALIASES = {
    "LIQUID_BASED", "LIQUID", "LBC", "CML", "MEIO_LIQUIDO", "CITOLOGIA_EM_MEIO_LIQUIDO",
    "CITOLOGIA_EM_MEIO_LIQUIDO_CML", "THINPREP", "SUREPATH",
}


def normalize_specimen_preparation(value: Any) -> Optional[SpecimenPreparation]:
    """Converte rótulos livres ('CPS', 'CML', 'Citologia em Meio Líquido', ...) no enum canônico."""
    if value is None or isinstance(value, SpecimenPreparation):
        return value
    raw = unicodedata.normalize("NFKD", str(value))
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch)).upper()
    key = re.sub(r"[^A-Z0-9]+", "_", raw).strip("_")
    if key in _CONVENTIONAL_ALIASES:
        return SpecimenPreparation.CONVENTIONAL
    if key in _LIQUID_BASED_ALIASES:
        return SpecimenPreparation.LIQUID_BASED
    raise ValueError(
        f"Tipo de preparo desconhecido: '{value}'. Use 'CONVENTIONAL' (CPS) ou 'LIQUID_BASED' (CML)."
    )


class SquamousBethesdaCategory(str, Enum):
    """Hierarquia determinística da linhagem escamosa (NILM < ASC-US < LSIL < ASC-H < HSIL < CEC)."""
    NILM = "NILM"
    ASC_US = "ASC-US"
    LSIL = "LSIL"
    ASC_H = "ASC-H"
    HSIL = "HSIL"
    HSIL_SUSPECT_INVASION = "HSIL com características suspeitas de invasão"
    CEC = "CEC"


class GlandularBethesdaCategory(str, Enum):
    """Hierarquia determinística da linhagem glandular (NILM < AGC < AGC-NEO < AIS < Adenocarcinoma)."""
    NILM = "NILM"
    AGC_NOS = "AGC (sem outra especificação / NOS)"
    AGC_ENDOCERVICAL = "AGC (origem endocervical)"
    AGC_ENDOMETRIAL = "AGC (origem endometrial)"
    AGC_FAVOR_NEOPLASIA = "AGC favorecendo neoplasia"
    AIS = "AIS"
    ADENOCARCINOMA = "Adenocarcinoma"
    ADENOCARCINOMA_ENDOCERVICAL = "Adenocarcinoma endocervical"
    ADENOCARCINOMA_ENDOMETRIAL = "Adenocarcinoma endometrial"
    ADENOCARCINOMA_EXTRAUTERINE = "Adenocarcinoma extrauterino"
    ADENOCARCINOMA_NOS = "Adenocarcinoma (sem outra especificação / NOS)"


class OtherMalignantBethesdaCategory(str, Enum):
    """Hierarquia/categoria para outras neoplasias malignas não-epiteliais (TBS 2014, Seção 5.4.3)."""
    OTHER_MALIGNANT_NEOPLASMS = "Outras neoplasias malignas"


# ==============================================================================
# COORDENADAS ESPACIAIS
# ==============================================================================

class BoundingBox(BaseModel):
    """Coordenadas do retângulo delimitador na imagem/patch (ymin, xmin, ymax, xmax)."""
    ymin: float = Field(..., description="Coordenada vertical superior")
    xmin: float = Field(..., description="Coordenada horizontal esquerda")
    ymax: float = Field(..., description="Coordenada vertical inferior")
    xmax: float = Field(..., description="Coordenada horizontal direita")

    if PYDANTIC_V2:
        model_config = ConfigDict(frozen=True)
    else:
        class Config:
            frozen = True

    @property
    def width(self) -> float:
        return max(0.0, self.xmax - self.xmin)

    @property
    def height(self) -> float:
        return max(0.0, self.ymax - self.ymin)

    @property
    def area(self) -> float:
        return self.width * self.height


# ==============================================================================
# SUBCONJUNTO MÍNIMO DE MORFOMETRIA PAPANICOLAU (POR CÉLULA: M1–M8 e D1–D10)
# ==============================================================================

class CellInstance(BaseModel):
    """
    Instância de célula individual segmentada com suporte completo ao
    Subconjunto Mínimo de Parâmetros Morfométricos para Citopatologia Cervical:
      - Primitivos: M1 (An), M2 (Sn), M3 (ODn), M4 (En), M5 (Ac), M6 (nn), M7 (ec), M8 (Sc)
      - Derivados: D1 (Arel), D2 (N/C), D3 (Hrel), D4 (Ic/C), D5 (Erel), D6 (Mc), D7 (Hal), D8 (IOD), D9 (fuzzy), D10 (Icel)
    """
    instance_id: str = Field(..., description="Identificador único da célula")
    patch_id: str = Field(..., description="Identificador do patch de origem")
    bbox: BoundingBox = Field(..., description="Caixa delimitadora da célula")

    # Identificação para calibração interna
    cell_type_annotation: Optional[str] = Field(
        default=None,
        description="Rótulo opcional ('intermediate_squamous', 'superficial', 'parabasal', etc.)"
    )
    is_reference_candidate: bool = Field(
        default=False,
        description="Se Verdadeiro, indica célula escamosa intermediária normal apta para calibração interna"
    )

    # --- PARÂMETROS PRIMITIVOS MÍNIMOS (M1 a M8) ---
    area_nuclear: float = Field(..., gt=0, description="M1. Área nuclear An em µm²")
    solidity: float = Field(
        default=0.95, ge=0.0, le=1.0,
        description="M2. Solidez nuclear Sn = An / Aconv (valores < 0.88 denotam reentrâncias e sulcos)"
    )
    optical_density_mean: float = Field(
        default=1.0, ge=0.0,
        description="M3. Densidade óptica nuclear média ODn"
    )
    chromatin_entropy: float = Field(
        default=2.5, ge=0.0,
        description="M4. Entropia da cromatina En (GLCM ou histograma)"
    )
    cv_od: Optional[float] = Field(
        default=None, ge=0.0,
        description="M4 (complementar). Coeficiente de variação da densidade óptica nuclear (sigma_OD / ODn)"
    )
    area_cell: Optional[float] = Field(
        default=None, gt=0,
        description="M5. Área celular total Ac em µm² (incluindo o núcleo)"
    )
    area_cytoplasmic: Optional[float] = Field(
        default=None, ge=0,
        description="Área do citoplasma isolado (Ac - An)"
    )
    num_nuclei: int = Field(
        default=1, ge=1,
        description="M6. Número de núcleos nn na célula (nn > 1 indica multinucleação, critério de LSIL)"
    )
    eccentricity_cell: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="M7. Excentricidade celular ec (opcional)"
    )
    solidity_cell: float = Field(
        default=0.95, ge=0.0, le=1.0,
        description="M8. Solidez celular Sc = Ac / Aconv,c (descritor de forma citoplasmática)"
    )

    # --- PARÂMETROS DERIVADOS (D1 a D10) ---
    ratio_area_normalized: Optional[float] = Field(
        default=None,
        description="D1. Tamanho nuclear relativo Arel = An / Aref"
    )
    nc_ratio: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="D2. Razão núcleo/célula: N/C = (soma An) / Ac"
    )
    ratio_od_normalized: Optional[float] = Field(
        default=None,
        description="D3. Hipercromasia relativa Hrel = ODn / ODref"
    )
    irregularity_contour: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="D4. Irregularidade de contorno nuclear Ic = 1 - Sn"
    )
    circularity: Optional[float] = Field(
        default=0.90, ge=0.0, le=1.0,
        description="D4. Circularidade nuclear C = 4 * pi * An / P²"
    )
    aspect_ratio: Optional[float] = Field(
        default=1.0, ge=1.0,
        description="D4. Razão de eixos nuclear / celular (para formas em girino/fuso)"
    )
    ratio_entropy_normalized: Optional[float] = Field(
        default=None,
        description="D5. Heterogeneidade relativa da cromatina Erel = En / Eref"
    )
    cellular_maturity: Optional[str] = Field(
        default="intermediária",
        description="D6. Maturidade celular Mc ('basal', 'parabasal', 'intermediária', 'superficial')"
    )
    has_perinuclear_halo: bool = Field(
        default=False,
        description="D7. Halo perinuclear nítido (coilocitose / efeito citopático do HPV)"
    )
    perinuclear_halo_ratio: Optional[float] = Field(
        default=None,
        description="D7. Razão Hal = ODanel / ODcito"
    )
    iod: Optional[float] = Field(
        default=None,
        description="D8. Proxy de massa óptica IODp = An * ODn"
    )
    fuzzy_scores: Dict[str, float] = Field(
        default_factory=dict,
        description="D9. Graus de pertinência fuzzy mu_k(x) nos predicados simbólicos"
    )
    irregularity_contour_cell: Optional[float] = Field(
        default=None, ge=0.0, le=1.0,
        description="D10. Irregularidade do contorno celular Icel = 1 - Sc"
    )

    # Marcadores fenotípicos complementares e acoplamento de incerteza
    is_binucleated: bool = Field(default=False, description="Presença de binucleação (nn == 2)")
    has_macronucleolus: bool = Field(default=False, description="Macronucléolo proeminente (critério de CEC ou reparo)")
    is_pleomorphic: bool = Field(default=False, description="Pleomorfismo bizarro (girino/fuso)")
    is_unequivocal_high_grade: bool = Field(
        default=False,
        description="Célula com características de alto grau inequívocas (suficiente isoladamente para HSIL)"
    )
    is_atypical_metaplastic: bool = Field(
        default=False,
        description="Célula com padrão de metaplasia atípica (mimetizador de HSIL, indutora de ASC-H)"
    )
    is_reparative: bool = Field(
        default=False,
        description="Célula em processo regenerativo/reparativo com macronucléolo não maligno"
    )
    is_well_preserved: bool = Field(default=True, description="Preservação citológica adequada")
    is_poorly_preserved: bool = Field(
        default=False,
        description="Indica má preservação citológica (sincronizado automaticamente com not is_well_preserved)"
    )
    has_drying_artifact: bool = Field(
        default=False,
        description="Artefato de dessecamento pré-fixação ou má preservação com alargamento nuclear espúrio"
    )
    classifier_uncertainty: Optional[Union[float, bool]] = Field(
        default=None,
        description="Incerteza estimada do modelo classificador a montante (0.0=certeza, 1.0=incerteza máxima ou bool)"
    )
    is_abstained: bool = Field(
        default=False,
        description="Abstenção do classificador upstream devido a incerteza ou proximidade de fronteira de decisão"
    )
    is_qualitatively_insufficient: bool = Field(
        default=False,
        description="Atipia com insuficiência qualitativa (bordas degeneradas, alteração nuclear questionável)"
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Confiança da segmentação")

    if PYDANTIC_V2:
        @model_validator(mode="after")
        def compute_derived_morphometry(self) -> CellInstance:
            """Calcula automaticamente parâmetros derivados primitivos faltantes."""
            # Sincroniza preservação
            if self.is_poorly_preserved and self.is_well_preserved:
                object.__setattr__(self, "is_well_preserved", False)
            elif not self.is_well_preserved and not self.is_poorly_preserved:
                object.__setattr__(self, "is_poorly_preserved", True)

            # Sincroniza binucleação com nn antes do cálculo de D2
            if self.num_nuclei >= 2 and not self.is_binucleated:
                object.__setattr__(self, "is_binucleated", True)
            elif self.is_binucleated and self.num_nuclei == 1:
                object.__setattr__(self, "num_nuclei", 2)

            # M5 (Ac) e M5/M1 -> D2 (N/C)
            if self.area_cell is None and self.area_cytoplasmic is not None:
                total_ac = self.area_nuclear + self.area_cytoplasmic
                object.__setattr__(self, "area_cell", total_ac)
            elif self.area_cell is not None and self.area_cytoplasmic is None:
                object.__setattr__(self, "area_cytoplasmic", max(0.0, self.area_cell - self.area_nuclear))

            # D2: N/C = (An * nn) / Ac quando <= 1.0, ou An / Ac caso An * nn > Ac
            if self.nc_ratio is None:
                ac = self.area_cell or (self.area_nuclear + (self.area_cytoplasmic or 0.0))
                if ac > 0:
                    nc_computed = round((self.area_nuclear * self.num_nuclei) / ac, 4)
                    if nc_computed > 1.0:
                        nc_computed = round(self.area_nuclear / ac, 4)
                    object.__setattr__(self, "nc_ratio", nc_computed)

            # D4: Ic = 1 - Sn
            if self.irregularity_contour is None:
                object.__setattr__(self, "irregularity_contour", round(max(0.0, 1.0 - self.solidity), 4))

            # D10: Icel = 1 - Sc
            if self.irregularity_contour_cell is None:
                object.__setattr__(self, "irregularity_contour_cell", round(max(0.0, 1.0 - self.solidity_cell), 4))

            # D8: IOD = An * ODn
            if self.iod is None:
                object.__setattr__(self, "iod", round(self.area_nuclear * self.optical_density_mean, 2))

            return self
    else:
        @root_validator
        def compute_derived_morphometry(cls, values):
            an = values.get("area_nuclear", 0.0)
            ac = values.get("area_cell")
            acyto = values.get("area_cytoplasmic")
            nn = values.get("num_nuclei", 1)
            sn = values.get("solidity", 0.95)
            sc = values.get("solidity_cell", 0.95)
            od = values.get("optical_density_mean", 1.0)
            is_binuc = values.get("is_binucleated", False)
            is_well = values.get("is_well_preserved", True)
            is_poor = values.get("is_poorly_preserved", False)

            if is_poor and is_well:
                values["is_well_preserved"] = False
            elif not is_well and not is_poor:
                values["is_poorly_preserved"] = True

            if nn >= 2:
                values["is_binucleated"] = True
            elif is_binuc and nn == 1:
                nn = 2
                values["num_nuclei"] = 2

            if ac is None and acyto is not None:
                ac = an + acyto
                values["area_cell"] = ac
            elif ac is not None and acyto is None:
                values["area_cytoplasmic"] = max(0.0, ac - an)

            if values.get("nc_ratio") is None:
                total_c = ac or (an + (acyto or 0.0))
                if total_c > 0:
                    nc_computed = round((an * nn) / total_c, 4)
                    if nc_computed > 1.0:
                        nc_computed = round(an / total_c, 4)
                    values["nc_ratio"] = nc_computed

            if values.get("irregularity_contour") is None:
                values["irregularity_contour"] = round(max(0.0, 1.0 - sn), 4)

            if values.get("irregularity_contour_cell") is None:
                values["irregularity_contour_cell"] = round(max(0.0, 1.0 - sc), 4)

            if values.get("iod") is None:
                values["iod"] = round(an * od, 2)

            return values


# ==============================================================================
# PARÂMETROS DE PATCH E AGLOMERADOS CELULARES (P1 a P10)
# ==============================================================================

class ClusterInstance(BaseModel):
    """
    Aglomerado celular / agrupamento 3D analisado no Ramo 2B (linhagem glandular / sincícios).
    Incorpora os descritores arquiteturais da Tabela 4 (P1 a P10 do documento neurossimbólico).
    """
    cluster_id: str = Field(..., description="Identificador único do cluster")
    patch_id: str = Field(..., description="Patch de origem")
    bbox: BoundingBox = Field(..., description="Caixa envolvente do cluster")
    num_cells: int = Field(default=10, ge=2, description="Número de células estimadas no cluster")

    # P5 & P6: Agrupamento e Sobreposição Tridimensional
    is_3d_overlapping: bool = Field(default=False, description="P5/P6. Sobreposição nuclear tridimensional densa")
    nuclear_overlapping_ratio: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="P6. Taxa O = soma(área interseção) / soma(An) entre núcleos vizinhos"
    )

    # P7: Grupo Hipercromático Aglomerado (HCG)
    is_hyperchromatic_crowded_group: bool = Field(
        default=False,
        description="P7. Grupo hipercromático aglomerado (HCG) com alta hipercromasia e N/C elevada"
    )

    # P8: Arquitetura Glandular
    loss_of_honeycomb: bool = Field(default=False, description="P8. Perda da arquitetura regular em favo de mel")
    has_feathering: bool = Field(default=False, description="P8. Projeções nucleares em franja / pena nas bordas")
    has_rosettes: bool = Field(default=False, description="P8. Arranjo em roseta com luz central")
    has_palisading: bool = Field(default=False, description="P8. Disposição nuclear em paliçada")
    nuclear_elongation_ratio: float = Field(default=1.0, ge=1.0, description="P8. Razão de alongamento nuclear")

    # P9: Fundo Sujo / Diátese Tumoral
    has_dirty_background_diathesis: bool = Field(
        default=False,
        description="P9. Diátese tumoral de fundo (detritos necróticos granulares, sangue lisado)"
    )

    # P10: Qualidade e Confiança
    patch_quality_score: float = Field(default=1.0, ge=0.0, le=1.0, description="P10. Escore de nitidez e qualidade")
    is_inconclusive: bool = Field(default=False, description="P10. Sinalização de patch inconclusivo por sobreposição extrema")

    has_mitoses: bool = Field(default=False, description="Figuras de mitose presentes no grupo")
    has_apoptotic_bodies: bool = Field(default=False, description="Corpos apoptóticos presentes")
    optical_density_mean: Optional[float] = Field(default=1.0, ge=0.0)
    is_well_preserved: bool = Field(default=True, description="Preservação citológica adequada do aglomerado")
    is_poorly_preserved: bool = Field(
        default=False,
        description="Indica má preservação citológica do aglomerado (sincronizado com not is_well_preserved)"
    )
    has_drying_artifact: bool = Field(
        default=False,
        description="Artefato de dessecamento ou má fixação no aglomerado glandular"
    )
    classifier_uncertainty: Optional[Union[float, bool]] = Field(
        default=None,
        description="Incerteza estimada do classificador para o aglomerado (0.0=certeza, 1.0=incerteza máxima ou bool)"
    )
    is_abstained: bool = Field(
        default=False,
        description="Abstenção do classificador upstream para o aglomerado"
    )
    is_qualitatively_insufficient: bool = Field(
        default=False,
        description="Insuficiência qualitativa morfológica no aglomerado"
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    # Atipia nuclear e origem glandular (distinção AGC NOS / endocervical / endometrial / favorece neoplasia)
    glandular_origin: Optional[str] = Field(
        default=None,
        description="Origem glandular inferida a montante: 'endocervical', 'endometrial' ou None (NOS)"
    )
    has_macronucleoli: bool = Field(
        default=False,
        description="Macronucléolos proeminentes no grupo (critério de adenocarcinoma invasor)"
    )
    has_marked_nuclear_atypia: bool = Field(
        default=False,
        description="Atipia nuclear marcante (aumento, pleomorfismo, cromatina grosseira) no grupo glandular"
    )
    is_reparative_syncytium: bool = Field(
        default=False,
        description="Grupo sincicial de reparo típico com macronucléolos regulares e bordas coesas (mimetizador de CEC/AGC)"
    )

    if PYDANTIC_V2:
        @model_validator(mode="after")
        def sync_cluster_preservation(self) -> ClusterInstance:
            if self.is_poorly_preserved and self.is_well_preserved:
                object.__setattr__(self, "is_well_preserved", False)
            elif not self.is_well_preserved and not self.is_poorly_preserved:
                object.__setattr__(self, "is_poorly_preserved", True)
            return self
    else:
        @root_validator
        def sync_cluster_preservation(cls, values):
            is_well = values.get("is_well_preserved", True)
            is_poor = values.get("is_poorly_preserved", False)
            if is_poor and is_well:
                values["is_well_preserved"] = False
            elif not is_well and not is_poor:
                values["is_poorly_preserved"] = True
            return values


# ==============================================================================
# ENTRADA DA LÂMINA (WSI / CONJUNTO DE PATCHES)
# ==============================================================================

class SlideInputData(BaseModel):
    """
    Pacote completo consumido pelo Motor de Regras Determinístico: morfometria extraída da
    imagem + o conjunto MÍNIMO de metadados pré-analíticos/clínicos exigidos por regras
    numéricas do Bethesda (preparo, integridade, identificação e idade).
    """
    slide_id: str = Field(..., description="Identificador único da lâmina (WSI)")

    # --- Portão pré-analítico (Estágio 0) ---
    specimen_type: Optional[SpecimenPreparation] = Field(
        default=None,
        description="Tipo de preparo: 'CONVENTIONAL' (CPS) ou 'LIQUID_BASED' (CML). Aceita aliases."
    )
    microns_per_pixel: Optional[float] = Field(
        default=None,
        gt=0,
        description="Fator opcional de escala espacial (µm/pixel) para converter áreas em px² para µm²"
    )
    measurement_unit: Optional[str] = Field(
        default=None,
        description="Unidade espacial explícita das áreas de entrada: 'um2' ou 'px2'"
    )
    rule_profile: Optional[str] = Field(
        default=None,
        description=(
            "Perfil explícito de regras: 'standard_bethesda', 'upstream_calibrated' "
            "ou 'upstream_wsi_calibrated' (opt-in para limiares external_wsi_calibration)"
        )
    )
    calibration_source: Optional[str] = Field(
        default=None,
        description="Origem da calibração externa (ex.: 'external_wsi', 'external_patch', None)"
    )
    reference_a_um2: Optional[float] = Field(
        default=None,
        gt=0,
        description="A_ref pré-calibrado (na unidade indicada por measurement_unit)"
    )
    reference_od: Optional[float] = Field(
        default=None,
        gt=0,
        description="OD_ref pré-calibrado (canal vermelho)"
    )
    reference_entropy: Optional[float] = Field(
        default=None,
        gt=0,
        description="E_ref pré-calibrado"
    )
    reference_nuclear_area: Optional[float] = Field(
        default=None,
        gt=0,
        description="Alias retrocompatível para reference_a_um2 (na mesma unidade de area_nuclear)"
    )
    reference_optical_density: Optional[float] = Field(
        default=None,
        gt=0,
        description="Alias retrocompatível para reference_od"
    )
    reference_chromatin_entropy: Optional[float] = Field(
        default=None,
        gt=0,
        description="Alias retrocompatível para reference_entropy"
    )
    reference_cells_count: Optional[int] = Field(
        default=None,
        ge=0,
        description="Número de células intermediárias usadas na calibração externa"
    )
    calibration_qc_flags: List[str] = Field(
        default_factory=list,
        description="Alertas QC de calibração externa (ex.: no_mpp_scale_uncalibrated, low_background)"
    )
    is_rejected: bool = Field(default=False, description="Amostra rejeitada no recebimento")
    rejection_reason: Optional[str] = Field(default=None, description="Motivo declarado da rejeição")
    is_broken: bool = Field(default=False, description="Lâmina quebrada/danificada de forma irreparável")
    has_patient_identification: bool = Field(
        default=True,
        description="Identificação da paciente presente e coincidente com a requisição"
    )

    # --- Metadados clínicos mínimos (Camada D: regra endometrial e pós-histerectomia) ---
    patient_age: Optional[int] = Field(default=None, ge=0, le=120, description="Idade da paciente em anos")
    is_menstrual_phase: Optional[bool] = Field(
        default=None,
        description="Fase menstrual declarada na requisição (True=em período menstrual/descamação ativa, False=fora do período, None=não especificada)"
    )
    has_endometrial_cells: bool = Field(default=False, description="Células endometriais detectadas na lâmina")
    endometrial_cells_count: int = Field(default=0, ge=0, description="Contagem de células endometriais")
    is_endometrial_cytologically_benign: Optional[bool] = Field(
        default=None,
        description="Confirmação morfológica explícita de benignidade das células endometriais (True=benignas, False=atípicas, None=não especificada)"
    )
    patient_is_post_hysterectomy: bool = Field(
        default=False,
        description="Histórico de histerectomia prévia total/subtotal"
    )
    has_post_hysterectomy_benign_glandular_cells: bool = Field(
        default=False,
        description="Presença de células glandulares benignas pós-histerectomia (TBS 2014)"
    )
    ancillary_tests: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Resultados externos de testes moleculares/auxiliares (ex: HPV-DNA, genotipagem 16/18, imunocitoquímica p16/Ki67)"
    )

    # --- Contexto para diagnóstico diferencial e invasão ---
    is_atrophic: bool = Field(
        default=False,
        description="Padrão atrófico (hipoestrogenismo) sinalizado a montante ou por metadado"
    )
    has_drying_artifact: bool = Field(
        default=False,
        description="Lâmina com artefatos disseminados de dessecamento por ar ou atraso de fixação"
    )
    has_tumor_diathesis: bool = Field(
        default=False,
        description="P9 em nível de lâmina: diátese tumoral (necrose granular, sangue lisado/degradado)"
    )
    has_other_malignant_neoplasms: bool = Field(
        default=False,
        description="Presença de outras neoplasias malignas não-epiteliais (TBS 2014, Seção 5.4.3)"
    )
    other_malignant_neoplasms_details: Optional[str] = Field(
        default=None,
        description="Especificação citopatológica da outra neoplasia maligna identificada (ex.: melanoma, sarcoma, linfoma)"
    )
    cells: List[CellInstance] = Field(default_factory=list, description="Instâncias celulares isoladas")
    clusters: List[ClusterInstance] = Field(default_factory=list, description="Aglomerados celulares e clusters")

    # Métricas agregadas da lâmina inteira (Camada A)
    squamous_cellularity_count: int = Field(
        ..., ge=0,
        description="Contagem total estimada de células escamosas bem visualizadas na lâmina"
    )
    obscuration_percentage: float = Field(
        default=0.0, ge=0.0, le=100.0,
        description="Percentual da lâmina obscurecido por hemácias, muco, pus ou sobreposição (0 a 100%)"
    )
    transformation_zone_cells_count: int = Field(
        default=0, ge=0,
        description="Contagem de células endocervicais e/ou metaplásicas escamosas bem preservadas (JEC)"
    )

    # Qualificadores microbiológicos e reativos observados na imagem
    detected_organisms: List[str] = Field(
        default_factory=list,
        description="Microrganismos detectados (ex: 'Candida', 'Trichomonas vaginalis')"
    )
    reactive_changes: List[str] = Field(
        default_factory=list,
        description="Alterações celulares reativas observadas (ex: 'Inflamação', 'Reparo')"
    )

    if PYDANTIC_V2:
        @field_validator("specimen_type", mode="before")
        @classmethod
        def _normalize_specimen_type(cls, value: Any) -> Optional[SpecimenPreparation]:
            return normalize_specimen_preparation(value)
    else:
        @validator("specimen_type", pre=True)
        def _normalize_specimen_type(cls, value):  # type: ignore
            return normalize_specimen_preparation(value)


# ==============================================================================
# RASTRO DE AUDITORIA E EXPLICABILIDADE XAI
# ==============================================================================

class ActivatedRuleTrace(BaseModel):
    """
    Registro formal de cada regra determinística satisfeita durante a execução.
    Garante explicabilidade total (XAI) do laudo para auditoria e revisão médica.
    """
    rule_id: str = Field(..., description="Identificador da regra (ex: 'R_STAGE1_CALIB', 'R3_EXCEPTION_LSIL_ASCH')")
    stage: int = Field(..., ge=0, le=6, description="Estágio do motor em que a regra disparou (0 a 6)")
    rule_name: str = Field(..., description="Nome descritivo da regra")
    variable_name: str = Field(..., description="Variável ou critério avaliado")
    measured_value: Any = Field(..., description="Valor medido na instância ou lâmina")
    operator: str = Field(..., description="Operador relacional (ex: '>=', '<', '==', 'BETWEEN', 'FUZZY')")
    threshold_value: Any = Field(..., description="Limiar configurado no arquivo YAML ou norma Bethesda")
    target_level: str = Field(..., description="'SLIDE', 'INSTANCE' ou 'CLUSTER'")
    target_id: Optional[str] = Field(default=None, description="ID do objeto avaliado")
    patch_id: Optional[str] = Field(default=None, description="Patch de localização espacial")
    bbox: Optional[BoundingBox] = Field(default=None, description="BoundingBox do objeto")
    description: str = Field(..., description="Justificativa clínica/normativa detalhada")


class InternalCalibrationSummary(BaseModel):  # noqa: D101
    """Sumário da calibração intra-lâmina realizada no Estágio 1."""
    reference_cells_count: int = Field(..., description="Quantidade de células intermediárias normais utilizadas")
    median_nuclear_area_um2: float = Field(
        ...,
        description="Mediana da área nuclear de referência (A_ref) na unidade indicada por calibration_unit"
    )
    median_optical_density: float = Field(..., description="Mediana da densidade óptica de referência (OD_ref)")
    median_chromatin_entropy: float = Field(..., description="Mediana da entropia de referência da cromatina (E_ref)")
    is_fallback_used: bool = Field(default=False, description="Se utilizou valores de reserva ou calibração parcial (< min_reference_cells_count)")
    calibration_unit: str = Field(
        default="um2",
        description="Unidade espacial efetiva da calibração ('um2' ou 'px2' quando dados legados sem mpp)"
    )
    calibration_method: str = Field(
        default="strict_internal_intermediate_reference",
        description="Método adotado no Estágio 1 (referência estrita, reduzida, fallback µm² ou fallback legado px²)"
    )
    qc_flags: List[str] = Field(
        default_factory=list,
        description="Alertas e marcadores QC da calibração (incluindo flags externas WSI quando presentes)"
    )


# ==============================================================================
# BLOCOS DO SCHEMA CANÔNICO DO LAUDO BETHESDA (ESTRUTURA EM 6 BLOCOS)
# ==============================================================================

class AdequacyBlock(BaseModel):
    """Bloco 2: Adequabilidade da Amostra (Camada A)."""
    status: AdequacyStatus
    reasons: List[str] = Field(default_factory=list, description="Motivos de inadequação")
    transformation_zone_represented: bool = Field(
        ...,
        description="Indica se há componente da Zona de Transformação (>= 10 células endocervicais/metaplásicas)"
    )
    transformation_zone_note: str = Field(..., description="Texto descritivo sobre o componente da JEC")
    partial_obscuration_note: Optional[str] = Field(
        default=None,
        description="Nota de obscurecimento parcial (50% a 75%), quando aplicável"
    )
    revocation_applied: bool = Field(
        default=False,
        description="Se Verdadeiro, indica que o bloqueio de celularidade/obscurecimento foi revogado por atipia epitelial"
    )
    revocation_qualifying_note: Optional[str] = Field(
        default=None,
        description="Nota qualificadora da condição limitante superada pela atipia epitelial (revogação da insatisfatoriedade)"
    )


class InterpretationBlock(BaseModel):
    """Bloco 4: Interpretação / Resultado Citopatológico."""
    bethesda_categories: List[str] = Field(
        ...,
        description="Lista de categorias diagnósticas Bethesda ativadas (multivalorado: Escamosa ∪ Glandular ∪ Outras Neoplasias)"
    )
    squamous_findings: List[str] = Field(default_factory=list, description="Achados na linhagem escamosa")
    glandular_findings: List[str] = Field(default_factory=list, description="Achados na linhagem glandular")
    other_malignant_findings: List[str] = Field(
        default_factory=list,
        description="Achados citopatológicos de outras neoplasias malignas não-epiteliais (TBS 2014, Seção 5.4.3)"
    )
    organisms_detected: List[str] = Field(
        default_factory=list,
        description="Microrganismos identificados que qualificam a interpretação/NILM (Bloco 4)"
    )
    reactive_changes: List[str] = Field(
        default_factory=list,
        description="Alterações celulares reativas/reparativas que qualificam a interpretação/NILM (Bloco 4)"
    )
    endometrial_cells_finding: Optional[str] = Field(
        default=None,
        description="Achado normativo de células endometriais em mulher com 45 anos ou mais (TBS 2014)"
    )
    post_hysterectomy_glandular_finding: Optional[str] = Field(
        default=None,
        description="Presença de células glandulares benignas pós-histerectomia (qualificador obrigatório TBS 2014)"
    )
    inca_classification: List[str] = Field(
        default_factory=list,
        description="Tradução para a Nomenclatura Brasileira para Laudos Citopatológicos (INCA - Tabela 10)"
    )
    summary_narrative: str = Field(..., description="Resumo textual do diagnóstico final")


class AncillaryReviewBlock(BaseModel):
    """Bloco 5: Testes Auxiliares e Revisão Automatizada."""
    ancillary_tests: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Resultados de testes moleculares (se realizados)"
    )
    automated_review: str = Field(
        ...,
        description="Declaração de uso do sistema automatizado de triagem por IA (Bethesda Bloco 6)"
    )


class EducationalNotesBlock(BaseModel):
    """Bloco 6: Notas Educacionais e Comentários Citopatológicos."""
    organisms_detected: List[str] = Field(default_factory=list, description="Microrganismos anotados no laudo")
    reactive_changes: List[str] = Field(default_factory=list, description="Alterações celulares reativas")
    differential_diagnosis_warnings: List[str] = Field(
        default_factory=list,
        description="Alertas para imitadores morfológicos e artefatos"
    )


class AuditLog(BaseModel):
    """Registro consolidado de auditoria e explicabilidade da execução do motor."""
    slide_id: str
    calibration: Optional[InternalCalibrationSummary] = Field(
        default=None,
        description="Sumário da calibração intra-lâmina realizada no Estágio 1 (pode ser Nulo se rejeitada no pré-analítico)"
    )
    rules_fired_count: int
    rules_fired: List[ActivatedRuleTrace]
    execution_timestamp: str
    engine_version: str


# ==============================================================================
# SCHEMA CANÔNICO FINAL: LAUDO BETHESDA DIAGNÓSTICO
# ==============================================================================

class BethesdaDiagnosticReport(BaseModel):
    """
    Schema canônico do laudo emitido pelo Motor de Regras Determinístico.
    Cumpre rigorosamente a ordem e especificação dos blocos do Sistema Bethesda
    (TBS 2014 / Nayar & Wilbur 2015, Seção 5.2 e Apêndice A.2).
    """
    slide_id: str = Field(..., description="Identificador da lâmina avaliada")

    # 1. Tipo de Amostra
    specimen_type: str = Field(
        default="Citopatologia Cervical",
        description="Bloco 1: Tipo de amostra citopatológica (ex.: Citologia Convencional vs. Meio Líquido)"
    )

    # 2. Adequabilidade da Amostra
    adequacy: AdequacyBlock = Field(..., description="Bloco 2: Adequabilidade da amostra e qualificadores")

    # 3. Categorização Geral
    general_categorization: Optional[GeneralCategorization] = Field(
        default=None,
        description="Bloco 3: Triagem de alto nível (NILM vs Anormalidade Epitelial vs Outros). Nulo para amostras insatisfatórias/rejeitadas."
    )

    # 4. Interpretação / Resultado
    interpretation: InterpretationBlock = Field(
        ...,
        description="Bloco 4: Conteúdo diagnóstico detalhado, achados qualificadores e mapeamento INCA"
    )

    # 5. Testes Auxiliares e Revisão Automatizada
    ancillary_testing_and_automated_review: AncillaryReviewBlock = Field(
        ...,
        description="Bloco 5: Revisão automatizada do motor"
    )

    # 6. Notas Educacionais e Comentários Citopatológicos
    educational_notes: EducationalNotesBlock = Field(
        ...,
        description="Bloco 6: Microbiologia, achados reativos, notas técnicas e avisos educacionais"
    )

    # Rastro Completo de Auditoria XAI (Ponte para o Agregador do Objeto de Evidências)
    audit_log: AuditLog = Field(..., description="Log de auditoria determinística e explicabilidade")

    if PYDANTIC_V2:
        model_config = ConfigDict(extra="forbid")
    else:
        class Config:
            extra = "forbid"

