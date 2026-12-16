"""
Módulo do Motor de Regras Determinístico do Sistema Bethesda (Grupo 1).
Implementação dos 6 estágios sequenciais com base nos fundamentos de XAI,
Engenharia Ontológica e Sistemas Especialistas em Citopatologia Cervical.

Normativas e Referências:
- [Ref. 1] Material Regras Bethesda (Documento Interno do Projeto - Apêndice A)
- [Ref. 2] Nayar & Wilbur (2015): The Bethesda System for Reporting Cervical Cytology (3ª ed., Springer)
- [Ref. 3] INCA (2012): Nomenclatura brasileira para laudos citopatológicos cervicais (3ª ed.)
- [Ref. 4] Documento de Trabalho (07/10/2026): Subconjunto Mínimo de Parâmetros Morfométricos para
  Citopatologia Cervical (Papanicolau - Entrada em Sistemas Neurossimbólicos Explicáveis).
"""

from __future__ import annotations
import datetime
import math
import re
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import yaml

from schemas.models import (
    AdequacyStatus,
    GeneralCategorization,
    SpecimenPreparation,
    SPECIMEN_PREPARATION_LABELS,
    SquamousBethesdaCategory,
    GlandularBethesdaCategory,
    OtherMalignantBethesdaCategory,
    BoundingBox,
    CellInstance,
    ClusterInstance,
    SlideInputData,
    ActivatedRuleTrace,
    InternalCalibrationSummary,
    AdequacyBlock,
    InterpretationBlock,
    AncillaryReviewBlock,
    EducationalNotesBlock,
    AuditLog,
    BethesdaDiagnosticReport,
)
from mappings.inca_mapping import (
    map_bethesda_list_to_inca,
    ORGANISMS_INCA_MAP,
    REACTIVE_CHANGES_INCA_MAP,
    format_endometrial_cell_note_inca,
)


def _compute_fuzzy_membership(x: float, t: float, s: float) -> float:
    """Função de pertinência sigmoidal para predicados neurossimbólicos (D9: mu(x) = 1/(1+exp(-(x-t)/s)))."""
    try:
        val = (x - t) / s
        if val > 30.0:
            return 1.0
        if val < -30.0:
            return 0.0
        return round(1.0 / (1.0 + math.exp(-val)), 4)
    except (OverflowError, ZeroDivisionError):
        return 1.0 if x >= t else 0.0


class BethesdaDeterministicRuleEngine:
    """
    Motor de Regras Determinístico para Citopatologia Cervical no Sistema Bethesda (TBS 2014).
    Executa a avaliação formal em 6 estágios sequenciais integrando:
      - Subconjunto Mínimo de Parâmetros Morfométricos (primitivos M1–M8, derivados D1–D10 e patch P1–P10).
      - Calibração intra-lâmina invariante por referência interna estrita de células escamosas intermediárias.
      - Perfis de calibração diferenciados por tipo de preparo (Convencional vs. Meio Líquido).
      - Regra R5 refinada: distinção entre certeza inequívoca isolada, contagem populacional e insuficiência (ASC-H).
      - Espectro completo escamoso e glandular com especificação de origem do adenocarcinoma.
      - Precedência de adequabilidade, qualificadores clínicos (endometrial >= 45 anos, pós-histerectomia) e testes auxiliares.
    """

    def __init__(
        self,
        config_source: Optional[Union[str, Path, Dict[str, Any]]] = None,
        config_path: Optional[Union[str, Path]] = None,
    ):
        """
        Inicializa o motor carregando as constantes e limiares do arquivo YAML versionado.

        Args:
            config_source: Caminho para o arquivo thresholds.yaml ou dicionário de configuração.
            config_path: Alias opcional compatível com a chamada de parte_anterior_pipeline/extract.py.
        """
        effective_source = config_source if config_source is not None else config_path
        default_yaml_path = Path(__file__).resolve().parent.parent / "config" / "thresholds.yaml"

        if effective_source is None:
            effective_source = default_yaml_path

        if isinstance(effective_source, (str, Path)):
            resolved_path = Path(effective_source)
            if not resolved_path.exists():
                if resolved_path.name == "thresholds.yaml" and default_yaml_path.exists():
                    resolved_path = default_yaml_path
                else:
                    raise FileNotFoundError(f"Arquivo de configuração não encontrado: {resolved_path}")
            with open(resolved_path, "r", encoding="utf-8") as f:
                self.config: Dict[str, Any] = yaml.safe_load(f)
        elif isinstance(effective_source, dict):
            self.config = effective_source
        else:
            raise TypeError("config_source deve ser uma string, Path ou dicionário.")

        self.metadata = self.config.get("metadata", {})
        self.universal_constants = self.config.get("bethesda_universal_constants", {})
        self.calibrated_thresholds = self.config.get("calibrated_thresholds", {})
        self.specimen_profiles = self.config.get("specimen_profiles", {})
        self.engine_version = self.metadata.get("version", "2.2.0")

    def _get_specimen_profile(self, profile_name: str) -> Dict[str, Any]:
        """
        Mescla os limiares específicos do preparo ('conventional' vs 'liquid_based')
        sobre a base geral calibrada.
        """
        base = dict(self.calibrated_thresholds)
        if profile_name in self.specimen_profiles:
            specific = self.specimen_profiles[profile_name]
            for k, v in specific.items():
                if isinstance(v, dict) and k in base and isinstance(base[k], dict):
                    merged_sub = dict(base[k])
                    merged_sub.update(v)
                    base[k] = merged_sub
                else:
                    base[k] = v
        return base

    def _is_slide_atrophic(self, data: SlideInputData) -> bool:
        """
        Determina de forma unificada e determinística se a lâmina apresenta padrão atrófico,
        considerando a flag explícita (data.is_atrophic), alterações reativas declaradas
        (data.reactive_changes) ou o predomínio real de células parabasais/basais (Seção 4.2, 5.4.1 e 7.3).
        """
        has_reactive_atrophy = any(
            any(term in r.lower() for term in ("atrofia", "atrófico", "atrofico", "atrófica", "atrofica", "atrophic"))
            for r in data.reactive_changes
        )
        if data.is_atrophic or has_reactive_atrophy:
            return True

        atrophy_cfg = self.universal_constants.get("atrophy", {})
        min_parabasal_for_atrophy = int(atrophy_cfg.get("min_parabasal_cells", 5))
        min_parabasal_ratio = float(atrophy_cfg.get("min_parabasal_predominance_ratio", 0.50))
        nc_high_min = float(
            self.calibrated_thresholds.get("squamous_isolated", {}).get("nc_ratio_high_grade_min", 0.50)
        )

        def _is_annotated_parabasal(cell: CellInstance) -> bool:
            annot = (cell.cell_type_annotation or "").lower()
            if not any(p in annot for p in ("parabasal", "basal")):
                return False
            # P1.5(4): Células com cariomegalia franca (A_rel > 1.45) não devem ser tratadas
            # como parabasais atróficas benignas para evitar falsos bloqueios de HSIL.
            if cell.ratio_area_normalized is not None and cell.ratio_area_normalized > 1.45:
                return False
            return True

        non_hg_cells = [
            c for c in data.cells
            if not c.is_unequivocal_high_grade and (
                _is_annotated_parabasal(c) or (c.nc_ratio or 0.0) < nc_high_min
            )
        ]
        annotated_parabasal_cells = [c for c in non_hg_cells if _is_annotated_parabasal(c)]
        has_parabasal_predominance = (
            len(annotated_parabasal_cells) >= min_parabasal_for_atrophy and
            len(non_hg_cells) > 0 and
            (len(annotated_parabasal_cells) / len(non_hg_cells)) >= min_parabasal_ratio
        )
        return bool(has_parabasal_predominance)

    # ==========================================================================
    # MÉTODO PÚBLICO PRINCIPAL
    # ==========================================================================

    def evaluate_slide(self, slide_input: Union[SlideInputData, Dict[str, Any]]) -> BethesdaDiagnosticReport:
        """
        Ponto de entrada do motor. Executa o pipeline sequencial de 6 estágios sobre a lâmina.

        Args:
            slide_input: Objeto SlideInputData ou dicionário contendo os dados da lâmina.

        Returns:
            BethesdaDiagnosticReport estruturado nos blocos canônicos com rastro auditável.
        """
        if isinstance(slide_input, dict):
            if hasattr(SlideInputData, "model_validate"):
                data = SlideInputData.model_validate(slide_input)
            else:
                data = SlideInputData.parse_obj(slide_input)
        else:
            if hasattr(slide_input, "model_copy"):
                data = slide_input.model_copy(deep=True)
            else:
                data = slide_input.copy(deep=True)

        # Lista de regras ativadas acumuladas para rastreamento XAI
        rules_trace: List[ActivatedRuleTrace] = []

        # ----------------------------------------------------------------------
        # ESTÁGIO 0: Portão Pré-Analítico, Integridade e Seleção de Perfil por Preparo
        # ----------------------------------------------------------------------
        active_thresholds, is_rejected, rejection_reasons = self._stage_0_preanalytic_gate(
            data, rules_trace
        )

        # Trata rejeição pré-analítica imediata: não há processamento morfológico
        if is_rejected:
            return self._build_preanalytic_rejection_report(data, rejection_reasons, rules_trace)

        # ----------------------------------------------------------------------
        # ESTÁGIO 1: Calibração Intra-Lâmina por Referência Interna Estrita (M1-M8 e D1-D10)
        # ----------------------------------------------------------------------
        calibration_summary = self._stage_1_internal_calibration(data, active_thresholds, rules_trace)

        # ----------------------------------------------------------------------
        # ESTÁGIO 2: Morfometria Operacionalizável de Instâncias e Aglomerados
        # ----------------------------------------------------------------------
        candidate_squamous_findings, candidate_glandular_findings = self._stage_2_morphometry_evaluation(
            data, active_thresholds, rules_trace, calibration_summary
        )

        # ----------------------------------------------------------------------
        # ESTÁGIO 3: Acoplamento de Incerteza, Regra R5 e Diagnóstico Diferencial
        # ----------------------------------------------------------------------
        confirmed_squamous_findings, differential_warnings = self._stage_3_uncertainty_and_differential(
            data, candidate_squamous_findings, rules_trace
        )

        # ----------------------------------------------------------------------
        # ESTÁGIO 4: Agregação de Lâmina e Hierarquia de Gravidade (Regras R1 a R4)
        # ----------------------------------------------------------------------
        final_bethesda_categories, squamous_laudo_list, glandular_laudo_list, other_malignant_laudo_list = self._stage_4_slide_aggregation(
            data, confirmed_squamous_findings, candidate_glandular_findings, rules_trace
        )

        # ----------------------------------------------------------------------
        # ESTÁGIO 5: Adequabilidade Dinâmica por Preparo e Qualificadores (Camadas A e D)
        # ----------------------------------------------------------------------
        (
            adequacy_block,
            educational_block,
            general_category,
            specimen_type_label,
            endometrial_finding_text,
            post_hysterectomy_finding
        ) = self._stage_5_adequacy_and_qualifiers(
            data, final_bethesda_categories, differential_warnings, rules_trace
        )

        # ----------------------------------------------------------------------
        # ESTÁGIO 6: Formatação Canônica, Mapeamento INCA e Desacoplamento da Conduta
        # ----------------------------------------------------------------------
        report = self._stage_6_canonical_packaging(
            data=data,
            specimen_type_label=specimen_type_label,
            adequacy_block=adequacy_block,
            general_category=general_category,
            bethesda_categories=final_bethesda_categories,
            squamous_findings=squamous_laudo_list,
            glandular_findings=glandular_laudo_list,
            other_malignant_findings=other_malignant_laudo_list,
            endometrial_finding_text=endometrial_finding_text,
            post_hysterectomy_finding=post_hysterectomy_finding,
            educational_block=educational_block,
            calibration_summary=calibration_summary,
            rules_trace=rules_trace,
        )

        return report

    # ==========================================================================
    # ESTÁGIO 0: PORTÃO PRÉ-ANALÍTICO, INTEGRIDADE E SELEÇÃO DE DOMÍNIO
    # ==========================================================================

    def _stage_0_preanalytic_gate(
        self,
        data: SlideInputData,
        rules_trace: List[ActivatedRuleTrace]
    ) -> Tuple[Dict[str, Any], bool, List[str]]:
        """
        Verifica a integridade física e rastreabilidade pré-analítica do espécime (TBS 2014, Seção 2).
        Se a lâmina estiver quebrada de forma irreparável, sem identificação ou declarada rejeitada,
        bloqueia imediatamente sem classificação epitelial.
        Seleciona o perfil de limiares calibrados específico para o tipo de preparo.
        """
        rejection_reasons: List[str] = []

        if data.is_broken:
            rejection_reasons.append(
                "Lâmina quebrada ou danificada de forma irreparável antes do processamento analítico."
            )

        if not data.has_patient_identification:
            rejection_reasons.append(
                "Ausência ou inconsistência grave de identificação da paciente na lâmina/frasco."
            )

        if data.is_rejected:
            declared = data.rejection_reason or "Amostra rejeitada no recebimento laboratorial pré-analítico."
            if declared not in rejection_reasons:
                rejection_reasons.append(declared)

        if len(rejection_reasons) > 0:
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R_STAGE0_PREANALYTIC_REJECTION",
                    stage=0,
                    rule_name="Rejeição Pré-Analítica de Amostra (TBS 2014)",
                    variable_name="is_broken, has_patient_identification, is_rejected",
                    measured_value={
                        "is_broken": data.is_broken,
                        "has_patient_identification": data.has_patient_identification,
                        "is_rejected": data.is_rejected,
                        "reasons": rejection_reasons,
                    },
                    operator="REJECT",
                    threshold_value="Integridade e identificação física obrigatórias",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        f"Amostra rejeitada e não processada: {'; '.join(rejection_reasons)} "
                        "(Bethesda 2014, Seção 2: Specimen rejected / not processed)."
                    )
                )
            )
            return self.calibrated_thresholds, True, rejection_reasons

        # Seleção do Perfil Morfométrico Calibrado por Tipo de Preparo (Item 3.2 e 7.1 da Auditoria)
        if data.specimen_type == SpecimenPreparation.CONVENTIONAL:
            active_thresholds = self._get_specimen_profile("conventional")
            prep_desc = "Citologia Convencional (CPS)"
        elif data.specimen_type == SpecimenPreparation.LIQUID_BASED:
            active_thresholds = self._get_specimen_profile("liquid_based")
            prep_desc = "Citologia em Meio Líquido (CML)"
        else:
            # Política Explícita para Preparo Desconhecido (Item 7.1 da Auditoria)
            fallback_key = self.universal_constants.get("specimen_policy", {}).get(
                "default_fallback_specimen", "CONVENTIONAL"
            )
            is_lbc_fallback = (fallback_key == "LIQUID_BASED")
            active_thresholds = self._get_specimen_profile(
                "liquid_based" if is_lbc_fallback else "conventional"
            )
            prep_desc = (
                "Não especificado (adotado perfil CML por política de segurança)"
                if is_lbc_fallback
                else "Não especificado (adotado perfil Convencional / CPS como referência morfométrica)"
            )
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R_STAGE0_SPECIMEN_TYPE_UNSPECIFIED",
                    stage=0,
                    rule_name="Política de Preparo Não Especificado no Envio",
                    variable_name="specimen_type",
                    measured_value=None,
                    operator="WARN_FALLBACK",
                    threshold_value="Identificação explícita de preparo requerida",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        f"Tipo de preparo citopatológico não informado na requisição clínica. {prep_desc}. "
                        "Recomenda-se confirmação cadastral do espécime."
                    )
                )
            )

        # Ingestão e validação estrutural do pacote de morfometria
        qc_flags_list = list(data.calibration_qc_flags or [])
        qc_note = (
            f" Alertas QC de calibração externa: {', '.join(qc_flags_list)}."
            if qc_flags_list
            else ""
        )
        rules_trace.append(
            ActivatedRuleTrace(
                rule_id="R_STAGE0_MORPHOMETRY_INGESTION",
                stage=0,
                rule_name="Ingestão do Pacote Morfométrico Papanicolau",
                variable_name="slide_id, cells_count, clusters_count, specimen_type",
                measured_value={
                    "slide_id": data.slide_id,
                    "specimen_type": data.specimen_type.value if data.specimen_type else "NAO_ESPECIFICADO",
                    "cells_count": len(data.cells),
                    "clusters_count": len(data.clusters),
                    "calibration_source": data.calibration_source,
                    "measurement_unit": data.measurement_unit,
                    "rule_profile": data.rule_profile,
                    "calibration_qc_flags": qc_flags_list,
                },
                operator="VALIDATE",
                threshold_value="Subconjunto Mínimo de Morfometria",
                target_level="SLIDE",
                target_id=data.slide_id,
                description=(
                    f"Pacote da lâmina '{data.slide_id}' validado com sucesso. "
                    f"Preparo: {prep_desc}; "
                    f"{len(data.cells)} células e {len(data.clusters)} aglomerados recebidos.{qc_note}"
                )
            )
        )

        return active_thresholds, False, []

    def _build_preanalytic_rejection_report(
        self,
        data: SlideInputData,
        rejection_reasons: List[str],
        rules_trace: List[ActivatedRuleTrace]
    ) -> BethesdaDiagnosticReport:
        """Monta o laudo médico-legal para amostras rejeitadas no pré-analítico (sem categorização geral)."""
        now_str = datetime.datetime.now().isoformat()
        specimen_label = (
            SPECIMEN_PREPARATION_LABELS.get(data.specimen_type, "Citopatologia Cervical")
            if data.specimen_type else "Citopatologia Cervical"
        )

        adequacy = AdequacyBlock(
            status=AdequacyStatus.REJECTED,
            reasons=rejection_reasons,
            transformation_zone_represented=False,
            transformation_zone_note="Não avaliada (amostra rejeitada / não processada).",
            partial_obscuration_note=None,
            revocation_applied=False,
        )

        interpretation = InterpretationBlock(
            bethesda_categories=[],
            squamous_findings=[],
            glandular_findings=[],
            organisms_detected=[],
            reactive_changes=[],
            endometrial_cells_finding=None,
            post_hysterectomy_glandular_finding=None,
            inca_classification=[f"Rejeitada: {'; '.join(rejection_reasons)}"],
            summary_narrative=(
                "Amostra rejeitada e não processada para avaliação citopatológica. "
                f"Motivo: {'; '.join(rejection_reasons)}"
            ),
        )

        educational = EducationalNotesBlock(
            organisms_detected=[],
            reactive_changes=[],
            differential_diagnosis_warnings=[],
        )

        ancillary = AncillaryReviewBlock(
            ancillary_tests=data.ancillary_tests,
            automated_review="Processamento analítico suspenso no Estágio 0 por rejeição pré-analítica."
        )

        audit = AuditLog(
            slide_id=data.slide_id,
            calibration=None,
            rules_fired_count=len(rules_trace),
            rules_fired=rules_trace,
            execution_timestamp=now_str,
            engine_version=self.engine_version,
        )

        return BethesdaDiagnosticReport(
            slide_id=data.slide_id,
            specimen_type=specimen_label,
            adequacy=adequacy,
            general_categorization=None,  # Amostra rejeitada NÃO pode ser classificada como NEGATIVE
            interpretation=interpretation,
            ancillary_testing_and_automated_review=ancillary,
            educational_notes=educational,
            audit_log=audit,
        )

    # ==========================================================================
    # ESTÁGIO 1: CALIBRAÇÃO INTRA-LÂMINA POR REFERÊNCIA INTERNA ESTRITA (M1-M8 e D1-D10)
    # ==========================================================================

    def _resolve_scale_and_profile(
        self,
        data: SlideInputData,
        active_thresholds: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Resolve de forma pura (sem estado mutável) a unidade espacial, o fator de escala
        para µm² e o perfil de limiares, priorizando os campos explícitos do handshake WSI
        (measurement_unit, rule_profile, calibration_source) com fallback legado.
        """
        ref_cell_cfg = active_thresholds.get("reference_cell", {})
        pixel_scale_min_an = float(ref_cell_cfg.get("pixel_scale_detection_min_nuclear_area", 150.0))
        legacy_px_cfg = ref_cell_cfg.get("legacy_pixel_fallback", {})

        has_mpp = bool(data.microns_per_pixel and data.microns_per_pixel > 0)
        explicit_unit = (
            data.measurement_unit.strip().lower()
            if isinstance(data.measurement_unit, str) and data.measurement_unit.strip()
            else None
        )
        explicit_profile = (
            data.rule_profile.strip().lower()
            if isinstance(data.rule_profile, str) and data.rule_profile.strip()
            else None
        )
        is_external_wsi = bool(
            isinstance(data.calibration_source, str)
            and data.calibration_source.strip().lower() == "external_wsi"
        )
        is_upstream_extract_payload = len(data.cells) > 0 and any(
            c.instance_id.startswith(f"{c.patch_id}_C")
            or c.instance_id.startswith(f"{c.patch_id}_ORPHAN_N")
            for c in data.cells
        )

        if explicit_unit == "px2":
            raw_areas_in_px = len(data.cells) > 0
            area_to_um2 = (float(data.microns_per_pixel) ** 2) if has_mpp else 1.0
            is_pixel_scale = not has_mpp
            calib_unit = "px2" if is_pixel_scale else "um2"
        elif explicit_unit == "um2":
            raw_areas_in_px = False
            area_to_um2 = 1.0
            is_pixel_scale = False
            calib_unit = "um2"
        else:
            all_areas_integer_px = len(data.cells) > 0 and all(
                round(float(c.area_nuclear) * int(c.num_nuclei or 1), 2).is_integer()
                and (c.area_cell is None or round(float(c.area_cell), 2).is_integer())
                for c in data.cells
            )
            raw_areas_in_px = (
                len(data.cells) > 0
                and all_areas_integer_px
                and min(c.area_nuclear for c in data.cells) >= pixel_scale_min_an
            )
            area_to_um2 = (float(data.microns_per_pixel) ** 2) if (has_mpp and raw_areas_in_px) else 1.0
            is_pixel_scale = (not has_mpp and raw_areas_in_px)
            calib_unit = "px2" if is_pixel_scale else "um2"

        use_wsi_calibrated_profile = bool(explicit_profile == "upstream_wsi_calibrated")
        if explicit_profile in (
            "upstream_calibrated",
            "upstream_wsi_calibrated",
            "upstream",
            "upstream_pipeline",
            "upstream_pixel",
        ):
            is_upstream_pipeline = True
        elif explicit_profile in ("standard_bethesda", "standard", "bethesda"):
            is_upstream_pipeline = False
        else:
            is_upstream_pipeline = is_pixel_scale or is_upstream_extract_payload

        px_scale_k = 1.0
        if is_upstream_pipeline:
            k_ratios = [
                (c.area_nuclear * c.optical_density_mean) / c.iod
                for c in data.cells
                if c.iod is not None and c.iod > 0 and c.optical_density_mean > 0
            ]
            if k_ratios:
                med_k = statistics.median(k_ratios)
                if abs(med_k - 1.0) < 0.05:
                    px_scale_k = 1.0
                elif med_k > 0.1:
                    px_scale_k = round(med_k, 4)

        effective_mpp = (
            float(data.microns_per_pixel)
            if has_mpp
            else float(legacy_px_cfg.get("cric_official_mpp", 0.228))
        )
        upstream_unit_scale = px_scale_k if is_pixel_scale else ((effective_mpp ** 2) * px_scale_k)
        default_px_anchor = max(
            float(legacy_px_cfg.get("typical_intermediate_nucleus_area_px2", 750.0)) * upstream_unit_scale,
            1.0,
        )

        return {
            "has_mpp": has_mpp,
            "explicit_unit": explicit_unit,
            "explicit_profile": explicit_profile,
            "is_external_wsi": is_external_wsi,
            "raw_areas_in_px": raw_areas_in_px,
            "area_to_um2": area_to_um2,
            "is_pixel_scale": is_pixel_scale,
            "calib_unit": calib_unit,
            "is_upstream_pipeline": is_upstream_pipeline,
            "use_wsi_calibrated_profile": use_wsi_calibrated_profile,
            "px_scale_k": px_scale_k,
            "effective_mpp": effective_mpp,
            "upstream_unit_scale": upstream_unit_scale,
            "default_px_anchor": default_px_anchor,
        }

    def _stage_1_internal_calibration(
        self,
        data: SlideInputData,
        active_thresholds: Dict[str, Any],
        rules_trace: List[ActivatedRuleTrace]
    ) -> InternalCalibrationSummary:
        """
        Filtra estritamente células escamosas intermediárias normais da própria lâmina/patch
        e calcula as medianas A_ref (~35 µm²), OD_ref e E_ref.
        Deriva e documenta todos os parâmetros do subconjunto D1 a D10 com pertinências fuzzy (D9).
        Nunca preserva razões pré-computadas contaminadas pela mediana global do patch quando
        há evidência ou necessidade de calibração estrita por referência intermediária normal.
        [Documento de Trabalho Morfometria Papanicolau, Seções 1, 3 e 4; Apêndice A.5 e A.8]
        """
        ref_cell_cfg = active_thresholds.get("reference_cell", {})
        typical_area = float(ref_cell_cfg.get("typical_intermediate_nucleus_area_um2", 35.0))
        typical_od = float(ref_cell_cfg.get("typical_intermediate_od", 1.0))
        typical_entropy = float(ref_cell_cfg.get("typical_intermediate_entropy", 2.5))
        min_ref_cells = int(ref_cell_cfg.get("min_reference_cells_count", 5))
        min_ref_nuclear_area = float(ref_cell_cfg.get("min_intermediate_nuclear_area_um2", 15.0))
        max_ref_nuclear_area = float(ref_cell_cfg.get("max_intermediate_nuclear_area_um2", 65.0))
        max_ref_nc = float(ref_cell_cfg.get("max_reference_nc_ratio", 0.14))
        superficial_rel_area_min = float(ref_cell_cfg.get("superficial_relative_area_min", 11.4))
        mature_cytoplasm_rel_min = float(ref_cell_cfg.get("mature_cytoplasm_relative_area_min", 7.0))
        pixel_scale_min_an = float(ref_cell_cfg.get("pixel_scale_detection_min_nuclear_area", 150.0))
        legacy_px_cfg = ref_cell_cfg.get("legacy_pixel_fallback", {})

        fuzzy_cfg = active_thresholds.get("fuzzy_parameters", {})

        scale_ctx = self._resolve_scale_and_profile(data, active_thresholds)
        explicit_unit = scale_ctx["explicit_unit"]
        is_external_wsi = scale_ctx["is_external_wsi"]
        area_to_um2 = scale_ctx["area_to_um2"]
        is_pixel_scale = scale_ctx["is_pixel_scale"]
        calib_unit = scale_ctx["calib_unit"]
        is_upstream_pipeline = scale_ctx["is_upstream_pipeline"]
        use_wsi_calibrated_profile = scale_ctx["use_wsi_calibrated_profile"]
        upstream_unit_scale = scale_ctx["upstream_unit_scale"]

        # ----------------------------------------------------------------------
        # PASSO 1: Pré-derivação de métricas morfométricas independentes da escala
        # (D2: N/C, D4: Ic, D7: Hal, D8: IOD, D10: Icel)
        # Executado antes da seleção da referência para garantir integridade do filtro morfológico.
        # ----------------------------------------------------------------------
        for cell in data.cells:
            # Sincroniza binucleação com num_nuclei antes do cálculo de D2
            if cell.num_nuclei >= 2 and not cell.is_binucleated:
                cell.is_binucleated = True
            elif cell.is_binucleated and cell.num_nuclei == 1:
                cell.num_nuclei = 2

            # D2: Razão Núcleo/Célula N/C = (An * nn) / Ac quando <= 1.0, ou An / Ac caso An * nn > Ac
            # Para núcleos órfãos (area_cell=None e area_cytoplasmic=None), preserva nc_ratio=None
            if cell.area_cell is not None:
                ac = cell.area_cell
            elif cell.area_cytoplasmic is not None:
                ac = cell.area_nuclear + cell.area_cytoplasmic
            else:
                ac = 0.0
            if ac > 0:
                nc_computed = round((cell.area_nuclear * cell.num_nuclei) / ac, 4)
                if nc_computed > 1.0:
                    nc_computed = round(cell.area_nuclear / ac, 4)
                if (
                    cell.nc_ratio is None
                    or bool(ref_cell_cfg.get("recompute_nc_ratio", False))
                    or (cell.num_nuclei > 1 and cell.nc_ratio == round(cell.area_nuclear / ac, 4))
                ):
                    cell.nc_ratio = nc_computed

            # D4: Irregularidade de contorno nuclear Ic = 1 - Sn
            if cell.irregularity_contour is None:
                cell.irregularity_contour = round(max(0.0, 1.0 - cell.solidity), 4)

            # D7: Halo perinuclear / coilocitose Hal
            if cell.has_perinuclear_halo and cell.perinuclear_halo_ratio is None:
                cell.perinuclear_halo_ratio = 1.5

            # D8: Densidade Óptica Integrada IOD = An * ODn
            if cell.iod is None:
                cell.iod = round((cell.area_nuclear * area_to_um2) * cell.optical_density_mean, 2)

            # D10: Irregularidade do contorno citoplasmático/celular Icel = 1 - Sc
            if cell.irregularity_contour_cell is None:
                cell.irregularity_contour_cell = round(max(0.0, 1.0 - cell.solidity_cell), 4)

        # ----------------------------------------------------------------------
        # PASSO 2: Seleção estrita de células de referência intermediárias normais
        # (Exclui parabasais, basais, superficiais picnóticas, metaplásicas, glandulares, leucócitos e lesões)
        # ----------------------------------------------------------------------
        excluded_terms = (
            "parabasal", "basal", "metaplastic", "metaplasia", "endocervical",
            "endometrial", "neutrophil", "neutrófilo", "lymphocyte", "linfócito", "histiocyte",
            "lsil", "hsil", "ascus", "asc-us", "asch", "asc-h", "atypical", "atípica"
        )
        intermediate_annots = {
            "intermediate_squamous", "célula escamosa intermediária",
            "celula escamosa intermediaria", "célula intermediária",
            "celula intermediaria", "normal_intermediate", "intermediate"
        }

        min_px_area = float(legacy_px_cfg.get("min_intermediate_nuclear_area_px2", 300.0)) * upstream_unit_scale
        max_px_area = float(legacy_px_cfg.get("max_intermediate_nuclear_area_px2", 1150.0)) * upstream_unit_scale
        max_ref_nc_px = float(legacy_px_cfg.get("max_reference_nc_ratio_px", 0.08))
        min_ref_solidity_px = float(legacy_px_cfg.get("min_reference_solidity_px", 0.92))

        ref_candidates: List[CellInstance] = []
        for cell in data.cells:
            cell_annot = (cell.cell_type_annotation or "").lower().strip()
            cell_mat = (cell.cellular_maturity or "").lower().strip()

            if is_upstream_pipeline:
                # Na parte anterior do pipeline (extract.py com mpp=0 ou mpp=0.228), cellular_maturity é derivada
                # apenas de nc_ratio (<= 0.03 -> "superficial", <= 0.08 -> "intermediária") e
                # is_poorly_preserved reflete sobreposição citoplasmática >= 20% ou contato com borda.
                is_excluded_type = any(bad in cell_annot for bad in excluded_terms)
                is_non_mature_px = cell_mat in ("basal", "parabasal", "basal/parabasal")
                if is_excluded_type or is_non_mature_px:
                    continue
                if (
                    cell.has_perinuclear_halo or
                    cell.num_nuclei != 1 or
                    cell.has_macronucleolus or
                    cell.is_pleomorphic or
                    cell.has_drying_artifact or
                    cell.is_reparative or
                    cell.is_atypical_metaplastic or
                    cell.is_unequivocal_high_grade or
                    cell.is_abstained or
                    cell.is_qualitatively_insufficient
                ):
                    continue
                if (
                    cell.nc_ratio is not None
                    and cell.nc_ratio <= max_ref_nc_px
                    and min_px_area <= (cell.area_nuclear * area_to_um2) <= max_px_area
                    and cell.solidity >= min_ref_solidity_px
                ):
                    ref_candidates.append(cell)
                continue

            # Rejeição explícita de tipos não-intermediários por anotação ou maturidade (escala em µm²)
            is_excluded_type = any(bad in cell_annot for bad in excluded_terms)
            is_non_intermediate_maturity = cell_mat in (
                "basal", "parabasal", "basal/parabasal", "superficial"
            )
            if is_excluded_type or is_non_intermediate_maturity:
                continue

            # Para ser candidata a referência morfológica, JAMAIS pode ter estigmas de atipia, coilocitose,
            # artefatos de dessecamento, má preservação, reparo, metaplasia atípica ou incerteza/abstenção
            if (
                cell.has_perinuclear_halo or
                cell.num_nuclei != 1 or
                cell.has_macronucleolus or
                cell.is_pleomorphic or
                cell.has_drying_artifact or
                cell.is_poorly_preserved or
                cell.is_reparative or
                cell.is_atypical_metaplastic or
                cell.is_unequivocal_high_grade or
                cell.is_abstained or
                cell.is_qualitatively_insufficient
            ):
                continue

            # Teto estrito de N/C (< nc_ratio_ascus_min) impede que células ASC-US/LSIL contaminem a referência
            if cell.nc_ratio is not None and cell.nc_ratio > max_ref_nc:
                continue

            is_annotated_intermediate = cell_annot in intermediate_annots

            # Se possuir anotação explícita de intermediária ou for marcada como candidata a referência:
            # restaura invariância de escala (Seção 6.1, 6.3 e Apêndice A.5), sem bloqueio por faixa absoluta de area_nuclear
            if cell.is_reference_candidate or is_annotated_intermediate:
                if cell.solidity >= 0.92:
                    ref_candidates.append(cell)
                continue

            # Para células sem anotação de tipo:
            an_um2 = cell.area_nuclear * area_to_um2
            ac_val = (cell.area_cell * area_to_um2) if cell.area_cell is not None else None
            morpho_intermediate = (
                cell.solidity >= 0.94 and
                cell.nc_ratio is not None and cell.nc_ratio <= max_ref_nc and
                (ac_val is None or ac_val >= 200.0) and
                (min_ref_nuclear_area <= an_um2 <= max_ref_nuclear_area) and
                0.7 <= cell.optical_density_mean <= 1.4
            )

            if morpho_intermediate:
                ref_candidates.append(cell)

        # Proteção contra outliers grosseiros (ex.: células atípicas rotuladas erroneamente como candidatas)
        if not is_upstream_pipeline and len(ref_candidates) >= 3:
            med_an_cand = statistics.median([c.area_nuclear * area_to_um2 for c in ref_candidates])
            trimmed_refs = [
                c for c in ref_candidates
                if 0.4 * med_an_cand <= (c.area_nuclear * area_to_um2) <= 2.2 * med_an_cand
            ]
            if trimmed_refs:
                ref_candidates = trimmed_refs

        # ----------------------------------------------------------------------
        # PASSO 3: Cálculo das medianas intra-lâmina A_ref, OD_ref e E_ref
        # Quando calibration_source == "external_wsi" com referências válidas (> 0),
        # preserva diretamente os valores pré-calibrados sem shrinkage ao CRIC.
        # Aceita aliases retrocompatíveis da main (reference_nuclear_area /
        # reference_optical_density / reference_chromatin_entropy) quando os
        # campos canônicos (reference_a_um2 / reference_od / reference_entropy)
        # não forem informados.
        # ----------------------------------------------------------------------
        ext_a_val = data.reference_a_um2 if data.reference_a_um2 is not None else data.reference_nuclear_area
        ext_a_from_legacy_alias = (data.reference_a_um2 is None and data.reference_nuclear_area is not None)
        ext_od_val = data.reference_od if data.reference_od is not None else data.reference_optical_density
        ext_e_val = data.reference_entropy if data.reference_entropy is not None else data.reference_chromatin_entropy

        has_ext_a = (
            ext_a_val is not None
            and math.isfinite(ext_a_val)
            and ext_a_val > 0
        )
        has_ext_od = (
            ext_od_val is not None
            and math.isfinite(ext_od_val)
            and ext_od_val > 0
        )
        has_ext_e = (
            ext_e_val is not None
            and math.isfinite(ext_e_val)
            and ext_e_val > 0
        )
        effective_ref_cells_count = len(ref_candidates)

        if is_external_wsi and (has_ext_a or has_ext_od or has_ext_e):
            if ext_a_from_legacy_alias:
                ext_a_scale = area_to_um2
            else:
                ext_a_scale = area_to_um2 if explicit_unit == "px2" else 1.0

            if has_ext_a:
                a_ref = float(ext_a_val) * ext_a_scale
            elif ref_candidates:
                a_ref = statistics.median([c.area_nuclear * area_to_um2 for c in ref_candidates])
            else:
                a_ref = typical_area

            if has_ext_od:
                od_ref = float(ext_od_val)
            elif ref_candidates:
                od_ref = statistics.median([c.optical_density_mean for c in ref_candidates])
            else:
                od_ref = typical_od

            if has_ext_e:
                e_ref = float(ext_e_val)
            elif ref_candidates:
                e_ref = statistics.median([c.chromatin_entropy for c in ref_candidates])
            else:
                e_ref = typical_entropy

            is_fallback = False
            calibration_method = "external_wsi_calibration"
            if data.reference_cells_count is not None:
                effective_ref_cells_count = int(data.reference_cells_count)
        elif is_upstream_pipeline:
            anchor_an = float(legacy_px_cfg.get("typical_intermediate_nucleus_area_px2", 750.0)) * upstream_unit_scale
            anchor_od = float(legacy_px_cfg.get("typical_intermediate_od", 0.49))
            anchor_ent = float(legacy_px_cfg.get("typical_intermediate_entropy", 3.35))
            w_full = float(legacy_px_cfg.get("cohort_anchor_weight_full", 0.0))
            w_partial = float(legacy_px_cfg.get("cohort_anchor_weight_partial", 0.70))

            if len(ref_candidates) >= min_ref_cells:
                med_an = statistics.median([c.area_nuclear * area_to_um2 for c in ref_candidates])
                med_od = statistics.median([c.optical_density_mean for c in ref_candidates])
                med_ent = statistics.median([c.chromatin_entropy for c in ref_candidates])
                a_ref = (1.0 - w_full) * med_an + w_full * anchor_an
                od_ref = (1.0 - w_full) * med_od + w_full * anchor_od
                e_ref = (1.0 - w_full) * med_ent + w_full * anchor_ent
                is_fallback = False
                calibration_method = "strict_internal_intermediate_reference"
            elif len(ref_candidates) >= 1:
                med_an = statistics.median([c.area_nuclear * area_to_um2 for c in ref_candidates])
                med_od = statistics.median([c.optical_density_mean for c in ref_candidates])
                med_ent = statistics.median([c.chromatin_entropy for c in ref_candidates])
                a_ref = (1.0 - w_partial) * med_an + w_partial * anchor_an
                od_ref = (1.0 - w_partial) * med_od + w_partial * anchor_od
                e_ref = (1.0 - w_partial) * med_ent + w_partial * anchor_ent
                is_fallback = False
                calibration_method = (
                    "hybrid_internal_cohort_reference_px"
                    if is_pixel_scale
                    else "hybrid_internal_cohort_reference_cric_um2"
                )
            else:
                a_ref = anchor_an
                od_ref = anchor_od
                e_ref = anchor_ent
                is_fallback = False
                calibration_method = (
                    "cohort_calibrated_reference_px"
                    if is_pixel_scale
                    else "cohort_calibrated_reference_cric_um2"
                )
        elif len(ref_candidates) >= min_ref_cells:
            a_ref = statistics.median([c.area_nuclear * area_to_um2 for c in ref_candidates])
            od_ref = statistics.median([c.optical_density_mean for c in ref_candidates])
            e_ref = statistics.median([c.chromatin_entropy for c in ref_candidates])
            is_fallback = False
            calibration_method = "strict_internal_intermediate_reference"
        else:
            is_fallback = True
            a_ref = typical_area
            od_ref = typical_od
            e_ref = typical_entropy
            calibration_method = "yaml_typical_um2_fallback"

        a_ref = max(a_ref, 1.0)
        od_ref = max(od_ref, 0.01)
        e_ref = max(e_ref, 0.01)

        # ----------------------------------------------------------------------
        # PASSO 4: Normalização relativa intra-lâmina, D6 (invariante) e graus fuzzy D9
        # ----------------------------------------------------------------------
        f_nc = fuzzy_cfg.get("nc_high_grade", {"threshold_t": 0.50, "scale_s": 0.08})
        f_area = dict(fuzzy_cfg.get("ratio_area_lsil", {"threshold_t": 3.00, "scale_s": 0.40}))
        if (
            calibration_method == "external_wsi_calibration"
            and is_upstream_pipeline
            and use_wsi_calibrated_profile
        ):
            wsi_cfg = active_thresholds.get(
                "external_wsi_calibration",
                self.calibrated_thresholds.get("external_wsi_calibration", {}),
            )
            if isinstance(wsi_cfg, dict) and wsi_cfg.get("fuzzy_ratio_area_lsil_t") is not None:
                f_area["threshold_t"] = float(wsi_cfg["fuzzy_ratio_area_lsil_t"])
        f_irreg = fuzzy_cfg.get("irregularity_high_grade", {"threshold_t": 0.12, "scale_s": 0.03})
        f_hyper = fuzzy_cfg.get("hyperchromasia_high_grade", {"threshold_t": 1.50, "scale_s": 0.15})

        for cell in data.cells:
            an_scaled = cell.area_nuclear * area_to_um2
            ac_scaled = (cell.area_cell * area_to_um2) if cell.area_cell is not None else None

            # D1: Tamanho nuclear relativo Arel = An / Aref
            cell.ratio_area_normalized = round(an_scaled / a_ref, 3)

            # D3: Hipercromasia relativa Hrel = ODn / ODref
            cell.ratio_od_normalized = round(cell.optical_density_mean / od_ref, 3)

            # D5: Heterogeneidade de cromatina relativa Erel = En / Eref
            # Nota empírica (CRIC): E_rel sobre transmitância quantizada exibe comportamento inverso
            # em HSIL (AUC = 0.348 < 0.50) por compressão de níveis escuros; cell.cv_od é ingerido
            # opcionalmente como descritor complementar sem alterar limiares vigentes.
            cell.ratio_entropy_normalized = round(cell.chromatin_entropy / e_ref, 3)

            # D6: Maturidade celular estimada Mc de forma invariante à escala
            # Sob calibração externa WSI, preserva cellular_maturity válida fornecida a montante.
            valid_external_maturities = {
                "superficial", "intermediária", "intermediaria", "parabasal", "basal", "basal/parabasal"
            }
            curr_mat_norm = str(cell.cellular_maturity or "").strip().lower()
            should_compute_maturity = (
                not curr_mat_norm
                or curr_mat_norm == "indefinido"
                or (is_upstream_pipeline and not is_external_wsi)
                or (is_external_wsi and curr_mat_norm not in valid_external_maturities)
            )
            if should_compute_maturity:
                nc_val = cell.nc_ratio or 0.0
                rel_ac = (ac_scaled / a_ref) if (ac_scaled is not None and ac_scaled > 0) else 0.0
                if cell.area_cell is None and cell.area_cytoplasmic is None:
                    cell.cellular_maturity = "indefinido"
                elif nc_val >= 0.50 or (0.0 < rel_ac < mature_cytoplasm_rel_min):
                    cell.cellular_maturity = "basal/parabasal"
                elif rel_ac >= superficial_rel_area_min and nc_val <= 0.15:
                    cell.cellular_maturity = "superficial"
                else:
                    cell.cellular_maturity = "intermediária"

            # D9: Graus Fuzzy mu_k(x)
            nc_val = cell.nc_ratio if cell.nc_ratio is not None else 0.0
            irreg_val = cell.irregularity_contour or 0.0

            cell.fuzzy_scores = {
                "mu_nc_high": _compute_fuzzy_membership(nc_val, f_nc["threshold_t"], f_nc["scale_s"]),
                "mu_area_lsil": _compute_fuzzy_membership(cell.ratio_area_normalized, f_area["threshold_t"], f_area["scale_s"]),
                "mu_irregularity_high": _compute_fuzzy_membership(irreg_val, f_irreg["threshold_t"], f_irreg["scale_s"]),
                "mu_hyperchromasia_high": _compute_fuzzy_membership(cell.ratio_od_normalized, f_hyper["threshold_t"], f_hyper["scale_s"]),
            }

        unit_label = "px²" if calib_unit == "px2" else "µm²"
        calib_qc_flags = list(data.calibration_qc_flags or [])
        qc_desc_suffix = (
            f" Flags QC: {', '.join(calib_qc_flags)}." if calib_qc_flags else ""
        )
        rules_trace.append(
            ActivatedRuleTrace(
                rule_id="R_STAGE1_CALIBRATION",
                stage=1,
                rule_name="Calibração Intra-Lâmina por Referência Interna Estrita",
                variable_name="A_ref, OD_ref, E_ref",
                measured_value={
                    "ref_cells_count": effective_ref_cells_count,
                    "median_nuclear_area_A_ref": round(a_ref, 2),
                    "median_optical_density_OD_ref": round(od_ref, 2),
                    "median_chromatin_entropy_E_ref": round(e_ref, 2),
                    "fallback_applied": is_fallback,
                    "calibration_unit": calib_unit,
                    "calibration_method": calibration_method,
                    "qc_flags": calib_qc_flags,
                },
                operator="MEDIAN",
                threshold_value={"expected_area_um2": typical_area, "min_reference_cells_count": min_ref_cells},
                target_level="SLIDE",
                target_id=data.slide_id,
                description=(
                    f"Calibração interna realizada com {effective_ref_cells_count} células escamosas intermediárias "
                    f"normais (método={calibration_method}, fallback={is_fallback}). "
                    f"A_ref={round(a_ref, 2)} {unit_label}, OD_ref={round(od_ref, 2)}, E_ref={round(e_ref, 2)}. "
                    f"Todas as métricas primitivas M1–M8 e derivadas D1–D10 foram calculadas e normalizadas.{qc_desc_suffix}"
                )
            )
        )

        summary = InternalCalibrationSummary(
            reference_cells_count=effective_ref_cells_count,
            median_nuclear_area_um2=round(a_ref, 2),
            median_optical_density=round(od_ref, 2),
            median_chromatin_entropy=round(e_ref, 2),
            is_fallback_used=is_fallback,
            calibration_unit=calib_unit,
            calibration_method=calibration_method,
            qc_flags=calib_qc_flags,
        )
        return summary

    # ==========================================================================
    # ESTÁGIO 2: AVALIAÇÃO MORFOMÉTRICA DE INSTÂNCIAS E CLUSTERS (CAMADA C)
    # ==========================================================================

    def _stage_2_morphometry_evaluation(
        self,
        data: SlideInputData,
        active_thresholds: Dict[str, Any],
        rules_trace: List[ActivatedRuleTrace],
        calibration_summary: Optional[InternalCalibrationSummary] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Executa as regras da Camada C e Tabela 5 com critérios morfológicos ampliados (Seção 4 da Auditoria):
          - Ramo 2A: Células isoladas da linhagem escamosa (eixo epidérmico vs. basal).
            ASC-US, LSIL, Candidata a Alto Grau (com flag de certeza inequívoca), HSIL com suspeita de invasão e CEC.
          - Ramo 2B: Aglomerados celulares e clusters (P1–P10).
            Adenocarcinoma (com origem endocervical, endometrial, extrauterina ou NOS), AIS, AGC e variantes.
        """
        candidate_squamous_findings: List[Dict[str, Any]] = []
        candidate_glandular_findings: List[Dict[str, Any]] = []

        ref_cell_cfg = active_thresholds.get("reference_cell", {})
        squamous_cfg = active_thresholds.get("squamous_isolated", {})
        gland_cfg = active_thresholds.get("glandular", {})

        a_ref = float(calibration_summary.median_nuclear_area_um2) if calibration_summary else float(
            ref_cell_cfg.get("typical_intermediate_nucleus_area_um2", 35.0)
        )
        a_ref = max(a_ref, 1.0)
        scale_ctx = self._resolve_scale_and_profile(data, active_thresholds)
        calib_unit = calibration_summary.calibration_unit if calibration_summary else scale_ctx["calib_unit"]
        unit_label = "px²" if calib_unit == "px2" else "µm²"
        is_upstream_pipeline = scale_ctx["is_upstream_pipeline"]
        use_wsi_calibrated_profile = scale_ctx["use_wsi_calibrated_profile"]
        area_to_um2 = scale_ctx["area_to_um2"]
        is_ext_calib = bool(
            calibration_summary is not None
            and calibration_summary.calibration_method == "external_wsi_calibration"
        )
        is_wsi_calibrated_active = bool(
            is_ext_calib and is_upstream_pipeline and use_wsi_calibrated_profile
        )
        px_anchor_resolved = a_ref if is_ext_calib else scale_ctx["default_px_anchor"]
        mature_cytoplasm_rel_min = float(ref_cell_cfg.get("mature_cytoplasm_relative_area_min", 7.0))

        px_calib = active_thresholds.get(
            "upstream_pipeline_pixel_calibration",
            self.calibrated_thresholds.get("upstream_pipeline_pixel_calibration", {}),
        )
        cec_px = dict(px_calib.get("cec", {}))
        hg_px = dict(px_calib.get("high_grade", {}))
        lg_px = dict(px_calib.get("low_grade", {}))
        if is_wsi_calibrated_active:
            wsi_calib = active_thresholds.get(
                "external_wsi_calibration",
                self.calibrated_thresholds.get("external_wsi_calibration", {}),
            )
            if isinstance(wsi_calib, dict):
                cec_px.update(wsi_calib.get("cec") or {})
                hg_px.update(wsi_calib.get("high_grade") or {})
                lg_px.update(wsi_calib.get("low_grade") or {})
        obsc_pct = float(data.obscuration_percentage or 0.0)

        ratio_area_ascus_min = float(squamous_cfg.get("ratio_area_ascus_min", 2.5))
        ratio_area_ascus_max = float(squamous_cfg.get("ratio_area_ascus_max", 3.0))
        ratio_area_lsil_min = float(squamous_cfg.get("ratio_area_lsil_min", 3.0))

        nc_ascus_min = float(squamous_cfg.get("nc_ratio_ascus_min", 0.15))
        nc_ascus_max = float(squamous_cfg.get("nc_ratio_ascus_max", 0.40))
        nc_high_min = float(squamous_cfg.get("nc_ratio_high_grade_min", 0.50))
        nc_high_marked = float(squamous_cfg.get("nc_ratio_high_grade_marked", 0.65))

        solidity_high_max = float(squamous_cfg.get("solidity_high_grade_max", 0.88))
        irreg_high_min = float(squamous_cfg.get("irregularity_contour_min", 0.12))

        hyperchromasia_ascus_min = float(squamous_cfg.get("hyperchromasia_ratio_ascus_min", 1.15))
        hyperchromasia_lsil_min = float(squamous_cfg.get("hyperchromasia_ratio_lsil_min", 1.30))
        aspect_ratio_cec_min = float(squamous_cfg.get("aspect_ratio_pleomorphism_cec_min", 2.2))

        # Parâmetros glandulares obtidos do YAML (não hardcoded - Item 5.2 da Auditoria)
        overlapping_ratio_min = float(gland_cfg.get("overlapping_ratio_min", 0.30))
        favor_neoplasia_overlapping_min = float(gland_cfg.get("favor_neoplasia_overlapping_min", 0.40))
        ais_elongation_min = float(gland_cfg.get("ais_elongation_min", 1.80))

        # Parâmetros universais para decisão de alto e baixo grau (Regra R5)
        universal_cfg = self.universal_constants
        high_grade_cfg = universal_cfg.get("high_grade_count", {})
        low_grade_cfg = universal_cfg.get("low_grade_count", {})
        min_mu_area_lsil_without_cytopathy = float(
            low_grade_cfg.get("min_mu_area_lsil_without_cytopathy", 0.55)
        )
        min_cells_hsil = int(high_grade_cfg.get("min_cells_for_hsil", 10))
        allow_morpho_unequivocal = bool(high_grade_cfg.get("allow_morphometric_unequivocal_single_cell", False))
        unequivocal_nc_min = float(high_grade_cfg.get("unequivocal_single_cell_nc_min", 0.80))
        unequivocal_mu_nc_min = float(high_grade_cfg.get("unequivocal_single_cell_mu_nc_min", 0.95))
        unequivocal_irreg_min = float(high_grade_cfg.get("unequivocal_single_cell_irreg_min", 0.25))
        unequivocal_od_ratio_min = float(high_grade_cfg.get("unequivocal_single_cell_od_ratio_min", 1.60))

        # Diátese tumoral global (presente no nível de lâmina ou em algum cluster com P9)
        slide_has_tumor_diathesis = data.has_tumor_diathesis or any(
            cl.has_dirty_background_diathesis for cl in data.clusters
        )

        # ----------------------------------------------------------------------
        # RAMO 2A: Células Isoladas (Linhagem Escamosa)
        # ----------------------------------------------------------------------
        for cell in data.cells:
            ratio_area = cell.ratio_area_normalized or 1.0
            ratio_od = cell.ratio_od_normalized or 1.0
            ratio_ent = cell.ratio_entropy_normalized or 1.0
            nc = cell.nc_ratio if cell.nc_ratio is not None else 0.1
            ic = cell.irregularity_contour or (1.0 - cell.solidity)

            if is_upstream_pipeline:
                # Calibração específica para a parte anterior do pipeline (extract.py / CRIC em px² ou µm² com mpp=0.228)
                cell_has_drying = bool(cell.has_drying_artifact or data.has_drying_artifact)
                is_cell_uncertain = bool(
                    cell.classifier_uncertainty is True or
                    (isinstance(cell.classifier_uncertainty, float) and cell.classifier_uncertainty > 0.30) or
                    cell.is_abstained is True or
                    cell.is_qualitatively_insufficient is True
                )

                # Tratamento explícito de núcleos órfãos (sem citoplasma associado: area_cell=None, nc_ratio=None)
                is_orphan_nucleus = (
                    cell.area_cell is None
                    and cell.area_cytoplasmic is None
                    and (cell.nc_ratio is None or "_ORPHAN_N" in cell.instance_id)
                )
                if is_orphan_nucleus:
                    min_orphan_sol = float(px_calib.get("min_orphan_nucleus_solidity_asch", 0.75))
                    if cell.solidity >= min_orphan_sol and not cell.is_reparative:
                        candidate_squamous_findings.append({
                            "category": "CANDIDATA_ASC_H",
                            "cell": cell,
                            "is_high_grade": True,
                            "is_invasive": False,
                            "is_unequivocal": False,
                            "is_qualitatively_insufficient": True,
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2A_BASAL_QUALITATIVE_ASCH",
                                stage=2,
                                rule_name="Morfometria de ASC-H por Insuficiência Qualitativa / Núcleo Órfão (Regra R5)",
                                variable_name="area_cell, solidity, is_qualitatively_insufficient",
                                measured_value={
                                    "nc_ratio": None,
                                    "solidity_Sn": round(cell.solidity, 3),
                                    "irregularity_contour_Ic": round(ic, 3),
                                    "has_drying_artifact": cell_has_drying,
                                    "is_cell_uncertain": True,
                                },
                                operator="WARN_DOWNGRADE",
                                threshold_value="Núcleo órfão preservado sem citoplasma mensurável -> ASC-H",
                                target_level="INSTANCE",
                                target_id=cell.instance_id,
                                patch_id=cell.patch_id,
                                bbox=cell.bbox,
                                description=(
                                    f"Núcleo isolado sem citoplasma delimitado (solidez={round(cell.solidity, 3)}, "
                                    f"A_rel={round(ratio_area, 2)}x, H_rel={round(ratio_od, 2)}), apresentando insuficiência "
                                    "qualitativa para confirmação de HSIL. Enquadrado como candidato a ASC-H."
                                ),
                            )
                        )
                    continue

                ac_val = (cell.area_cell * area_to_um2) if cell.area_cell is not None else 0.0
                px_anchor = px_anchor_resolved
                rel_ac = (ac_val / px_anchor) if (ac_val > 0 and px_anchor > 0) else 10.0
                ic_c = (
                    cell.irregularity_contour_cell
                    if cell.irregularity_contour_cell is not None
                    else (1.0 - (cell.solidity_cell if cell.solidity_cell is not None else 1.0))
                )
                circ = cell.circularity if cell.circularity is not None else 0.85
                ar = cell.aspect_ratio if cell.aspect_ratio is not None else 1.2

                # 1. Carcinoma Epidermoide (CEC) no pipeline upstream
                cond_tadpole = (
                    obsc_pct >= float(cec_px.get("tadpole_min_obscuration_pct", 30.0)) and
                    ic_c >= float(cec_px.get("tadpole_min_irregularity_cell", 0.20)) and
                    rel_ac <= float(cec_px.get("tadpole_max_rel_cell_area", 30.0)) and
                    ratio_area <= float(cec_px.get("tadpole_max_ratio_area", 3.80)) and
                    nc >= float(cec_px.get("tadpole_min_nc_ratio", 0.04)) and
                    ic >= float(cec_px.get("tadpole_min_irregularity_nucleus", 0.050)) and
                    (
                        ratio_od >= float(cec_px.get("tadpole_min_ratio_od", 1.05)) or
                        ic_c >= float(cec_px.get("tadpole_bypass_irregularity_cell", 0.22))
                    )
                )
                cond_bizarre_pleo = (
                    obsc_pct >= float(cec_px.get("bizarre_min_obscuration_pct", 35.0)) and
                    ic >= float(cec_px.get("bizarre_min_irregularity_nucleus", 0.11)) and
                    circ <= float(cec_px.get("bizarre_max_circularity", 0.55)) and
                    ar >= float(cec_px.get("bizarre_min_aspect_ratio", 2.00)) and
                    rel_ac <= float(cec_px.get("bizarre_max_rel_cell_area", 9.0)) and
                    float(cec_px.get("bizarre_min_nc_ratio", 0.09)) <= nc <= 0.45 and
                    ratio_od >= float(cec_px.get("bizarre_min_ratio_od", 1.30))
                )
                cond_diathesis_macronuc = bool(slide_has_tumor_diathesis and cell.has_macronucleolus)
                cond_bizarre_nuc = cond_bizarre_pleo or cond_diathesis_macronuc
                cond_basaloid_cec = (
                    obsc_pct >= float(cec_px.get("basaloid_min_obscuration_pct", 38.0)) and
                    float(cec_px.get("basaloid_min_nc_ratio", 0.13)) <= nc <= float(cec_px.get("basaloid_max_nc_ratio", 0.29)) and
                    rel_ac <= float(cec_px.get("basaloid_max_rel_cell_area", 7.5)) and
                    ratio_area <= float(cec_px.get("basaloid_max_ratio_area", 1.85)) and
                    ratio_od >= float(cec_px.get("basaloid_min_ratio_od", 1.35)) and
                    ic >= float(cec_px.get("basaloid_min_irregularity_nucleus", 0.065))
                )

                if (cond_tadpole or cond_bizarre_nuc or cond_basaloid_cec) and not cell.is_reparative and not cell_has_drying:
                    cec_pathways: List[str] = []
                    if cond_tadpole:
                        cec_pathways.append("tadpole_keratinizing")
                    if cond_bizarre_pleo:
                        cec_pathways.append("bizarre_pleomorphic")
                    if cond_diathesis_macronuc:
                        cec_pathways.append("diathesis_macronucleolus")
                    if cond_basaloid_cec:
                        cec_pathways.append("basaloid_compact")

                    # Garante fidelidade do rastro XAI: R2A_BASAL_CEC_DIATHESIS somente é emitido
                    # quando há evidência efetiva de diátese tumoral na lâmina; pleomorfismo bizarro,
                    # girino ou morfologia basaloide sem diátese usa o identificador morfológico/queratinizante
                    # acompanhado do campo explícito `cec_pathways` (preservando cobertura ontológica 45/45).
                    use_diathesis_rule = bool(
                        cond_diathesis_macronuc
                        or (slide_has_tumor_diathesis and not cond_tadpole and not cond_bizarre_pleo)
                    )
                    cec_rule_id = "R2A_BASAL_CEC_DIATHESIS" if use_diathesis_rule else "R2A_BASAL_CEC_KERATINIZING"
                    cec_rule_name = (
                        "Morfometria de Carcinoma Epidermoide (CEC com Diátese Tumoral)"
                        if use_diathesis_rule
                        else "Morfometria de Carcinoma Epidermoide (CEC — Morfologia Pleomórfica/Queratinizante)"
                    )
                    candidate_squamous_findings.append({
                        "category": SquamousBethesdaCategory.CEC,
                        "cell": cell,
                        "is_high_grade": True,
                        "is_invasive": True,
                    })
                    rules_trace.append(
                        ActivatedRuleTrace(
                            rule_id=cec_rule_id,
                            stage=2,
                            rule_name=cec_rule_name,
                            variable_name="N/C, Ic, Icel, circularidade, razão de eixos, fundo/diátese",
                            measured_value={
                                "cec_pathways": cec_pathways,
                                "slide_has_tumor_diathesis": slide_has_tumor_diathesis,
                                "nc_ratio": round(nc, 3),
                                "irregularity_contour_Ic": round(ic, 3),
                                "irregularity_contour_cell_Icel": round(ic_c, 3),
                                "circularity": round(circ, 3),
                                "aspect_ratio": round(ar, 2),
                                "H_rel": round(ratio_od, 2),
                                "obscuration_percentage": round(obsc_pct, 1),
                            },
                            operator="AND",
                            threshold_value={"cec_pathways_triggered": cec_pathways},
                            target_level="INSTANCE",
                            target_id=cell.instance_id,
                            patch_id=cell.patch_id,
                            bbox=cell.bbox,
                            description=(
                                f"Célula com morfologia de CEC no pipeline upstream (via={', '.join(cec_pathways)}, "
                                f"diátese={slide_has_tumor_diathesis}): N/C={round(nc, 3)}, "
                                f"Ic={round(ic, 3)}, Icel={round(ic_c, 3)}, circularidade={round(circ, 3)}, "
                                f"H_rel={round(ratio_od, 2)} (Bethesda 2014, Seção 6.2)."
                            ),
                        )
                    )
                    continue

                # 2. Eixo Basal / Metaplásico (Alto Grau: HSIL vs ASC-H) no pipeline upstream
                is_high_grade_axis = (
                    nc >= float(hg_px.get("nc_ratio_direct_min", 0.48)) or
                    (
                        nc >= float(hg_px.get("nc_ratio_small_cell_min", 0.35)) and
                        rel_ac < float(hg_px.get("small_cell_max_rel_area", 7.5))
                    ) or
                    (
                        nc >= float(hg_px.get("nc_ratio_very_small_cell_min", 0.30)) and
                        rel_ac < float(hg_px.get("very_small_cell_max_rel_area", 5.0)) and
                        ratio_area >= float(hg_px.get("very_small_cell_min_ratio_area", 1.15))
                    )
                )
                if is_high_grade_axis:
                    if cell.is_reparative:
                        continue
                    is_unequivocal = bool(
                        (
                            cell.is_unequivocal_high_grade or
                            (
                                nc >= float(hg_px.get("unequivocal_nc_min_primary", 0.68)) and
                                ratio_od >= float(hg_px.get("unequivocal_od_min_primary", 1.40))
                            ) or
                            (
                                nc >= float(hg_px.get("unequivocal_nc_min_secondary", 0.62)) and
                                ratio_od >= float(hg_px.get("unequivocal_od_min_secondary", 1.60))
                            )
                        ) and not cell_has_drying and not is_cell_uncertain
                    )
                    is_high_grade_hsil = bool(
                        (
                            (
                                nc >= float(hg_px.get("hsil_nc_min_primary", 0.56)) and
                                ratio_od >= float(hg_px.get("hsil_od_min_primary", 1.20))
                            ) or
                            (
                                nc >= float(hg_px.get("hsil_nc_min_secondary", 0.64)) and
                                ratio_od >= float(hg_px.get("hsil_od_min_secondary", 1.00))
                            ) or
                            (
                                nc >= float(hg_px.get("hsil_nc_min_tertiary", 0.50)) and
                                ratio_od >= float(hg_px.get("hsil_od_min_tertiary", 1.45))
                            )
                        ) and not cell_has_drying and not is_cell_uncertain
                    )

                    if is_unequivocal:
                        candidate_squamous_findings.append({
                            "category": "CANDIDATA_ALTO_GRAU",
                            "cell": cell,
                            "is_high_grade": True,
                            "is_invasive": False,
                            "is_unequivocal": True,
                            "is_qualitatively_insufficient": False,
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2A_BASAL_HIGH_GRADE_UNEQUIVOCAL",
                                stage=2,
                                rule_name="Morfometria do Eixo Basal/Alto Grau (Célula Inequívoca)",
                                variable_name="N/C, Sn, Ic, is_unequivocal",
                                measured_value={
                                    "nc_ratio": round(nc, 3),
                                    "irregularity_contour_Ic": round(ic, 3),
                                    "solidity_Sn": round(cell.solidity, 3),
                                    "H_rel": round(ratio_od, 2),
                                    "mu_nc_high_D9": cell.fuzzy_scores.get("mu_nc_high", 0.0),
                                    "is_unequivocal": True,
                                },
                                operator="AND",
                                threshold_value={"nc_min": float(hg_px.get("unequivocal_nc_min_secondary", 0.62))},
                                target_level="INSTANCE",
                                target_id=cell.instance_id,
                                patch_id=cell.patch_id,
                                bbox=cell.bbox,
                                description=(
                                    f"Célula com características inequívocas de alto grau: razão N/C={round(nc, 3)}, "
                                    f"H_rel={round(ratio_od, 2)}, irregularidade Ic={round(ic, 3)}."
                                ),
                            )
                        )
                    elif is_high_grade_hsil:
                        candidate_squamous_findings.append({
                            "category": "CANDIDATA_ALTO_GRAU",
                            "cell": cell,
                            "is_high_grade": True,
                            "is_invasive": False,
                            "is_unequivocal": False,
                            "is_qualitatively_insufficient": False,
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2A_BASAL_HIGH_GRADE",
                                stage=2,
                                rule_name="Morfometria do Eixo Basal/Alto Grau (Candidata HSIL/ASC-H)",
                                variable_name="N/C, Sn, Ic, is_unequivocal",
                                measured_value={
                                    "nc_ratio": round(nc, 3),
                                    "irregularity_contour_Ic": round(ic, 3),
                                    "solidity_Sn": round(cell.solidity, 3),
                                    "A_rel": round(ratio_area, 2),
                                    "H_rel": round(ratio_od, 2),
                                    "iod_D8": cell.iod,
                                    "mu_nc_high_D9": cell.fuzzy_scores.get("mu_nc_high", 0.0),
                                    "is_unequivocal": False,
                                },
                                operator="AND",
                                threshold_value={"nc_min": float(hg_px.get("hsil_nc_min_tertiary", 0.50))},
                                target_level="INSTANCE",
                                target_id=cell.instance_id,
                                patch_id=cell.patch_id,
                                bbox=cell.bbox,
                                description=(
                                    f"Célula com características morfométricas de alto grau: razão N/C={round(nc, 3)}, "
                                    f"H_rel={round(ratio_od, 2)}, Ic={round(ic, 3)} (inequívoca=False). "
                                    "Submetida à consolidação da Regra R5 no Estágio 3."
                                ),
                            )
                        )
                    else:
                        candidate_squamous_findings.append({
                            "category": "CANDIDATA_ASC_H",
                            "cell": cell,
                            "is_high_grade": True,
                            "is_invasive": False,
                            "is_unequivocal": False,
                            "is_qualitatively_insufficient": True,
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2A_BASAL_QUALITATIVE_ASCH",
                                stage=2,
                                rule_name="Morfometria de ASC-H por Insuficiência Qualitativa / Incerteza (Regra R5)",
                                variable_name="N/C, Ic, has_drying_artifact, is_cell_uncertain",
                                measured_value={
                                    "nc_ratio": round(nc, 3),
                                    "irregularity_contour_Ic": round(ic, 3),
                                    "has_drying_artifact": cell_has_drying,
                                    "is_cell_uncertain": is_cell_uncertain,
                                    "mu_nc_high_D9": cell.fuzzy_scores.get("mu_nc_high", 0.0),
                                },
                                operator="WARN_DOWNGRADE",
                                threshold_value="Insuficiência qualitativa de alto grau",
                                target_level="INSTANCE",
                                target_id=cell.instance_id,
                                patch_id=cell.patch_id,
                                bbox=cell.bbox,
                                description=(
                                    f"Célula com alta relação N/C ({round(nc, 3)}) ou citoplasma imaturo/metaplásico, "
                                    f"apresentando insuficiência qualitativa para HSIL. Enquadrada como candidata a ASC-H."
                                ),
                            )
                        )
                    continue

                # 3. Eixo Epidérmico (Maduro - LSIL e ASC-US) no pipeline upstream
                px_ratio_ascus_min = float(lg_px.get("ratio_area_ascus_min", 1.65))
                px_nc_ascus_min = float(lg_px.get("nc_ratio_ascus_min", 0.06))
                if ratio_area >= px_ratio_ascus_min and nc >= px_nc_ascus_min:
                    has_hpv = bool(
                        (cell.has_perinuclear_halo or cell.num_nuclei > 1 or cell.is_binucleated) and
                        (
                            ratio_od >= float(lg_px.get("hpv_cytopathy_min_ratio_od", 0.60)) or
                            ratio_area >= float(lg_px.get("hpv_cytopathy_min_ratio_area", 2.60))
                        )
                    )
                    cv_od_val = float(cell.cv_od) if (cell.cv_od is not None and math.isfinite(cell.cv_od)) else None
                    lsil_min_cv_od = float(lg_px.get("lsil_min_cv_od", 0.30))
                    is_lsil_px = bool(
                        has_hpv or
                        (
                            ratio_area >= float(lg_px.get("ratio_area_lsil_min", 2.00)) and
                            ratio_od >= float(lg_px.get("lsil_min_ratio_od", 0.74)) and
                            (
                                # No perfil opt-in upstream_wsi_calibrated sob calibração WSI externa,
                                # permite cv_od (espaço OD) além de Ic e H_rel forte, reduzindo
                                # dependência de E_rel ruidoso sob normalização I0.
                                (is_wsi_calibrated_active and cv_od_val is not None and cv_od_val >= lsil_min_cv_od) or
                                ratio_ent >= float(lg_px.get("lsil_min_ratio_entropy", 1.08)) or
                                ic >= float(lg_px.get("lsil_min_irregularity_nucleus", 0.050)) or
                                ratio_od >= float(lg_px.get("lsil_strong_ratio_od", 0.86))
                            )
                        )
                    )
                    if is_lsil_px:
                        if cell_has_drying or is_cell_uncertain:
                            candidate_squamous_findings.append({
                                "category": SquamousBethesdaCategory.ASC_US,
                                "cell": cell,
                                "is_high_grade": False,
                                "is_invasive": False,
                            })
                            rules_trace.append(
                                ActivatedRuleTrace(
                                    rule_id="R2A_EPID_UNCERTAINTY_ROUTED_ASCUS",
                                    stage=2,
                                    rule_name="Roteamento para ASC-US por Incerteza do Classificador / Dessecamento",
                                    variable_name="A_rel, classifier_uncertainty, drying_artifact",
                                    measured_value={
                                        "A_rel": round(ratio_area, 2),
                                        "has_drying_artifact": cell_has_drying,
                                        "is_cell_uncertain": is_cell_uncertain,
                                    },
                                    operator="ROUTED_ASCUS",
                                    threshold_value="LSIL com incerteza qualitativa -> ASC-US",
                                    target_level="INSTANCE",
                                    target_id=cell.instance_id,
                                    patch_id=cell.patch_id,
                                    bbox=cell.bbox,
                                    description=(
                                        f"Célula madura com aumento nuclear (A_rel={round(ratio_area, 2)}x), "
                                        f"porém associada a incerteza do classificador ({is_cell_uncertain}) ou artefato "
                                        f"de dessecamento ({cell_has_drying}). Roteada deterministicamente para ASC-US."
                                    ),
                                )
                            )
                        else:
                            mu_area_lsil = max(cell.fuzzy_scores.get("mu_area_lsil", 0.0), 0.75)
                            candidate_squamous_findings.append({
                                "category": SquamousBethesdaCategory.LSIL,
                                "cell": cell,
                                "is_high_grade": False,
                                "is_invasive": False,
                                "has_classic_hpv_cytopathy": True,
                                "is_qualitatively_insufficient": False,
                                "cell_has_drying": cell_has_drying,
                                "is_cell_uncertain": is_cell_uncertain,
                                "mu_area_lsil": mu_area_lsil,
                            })
                            rules_trace.append(
                                ActivatedRuleTrace(
                                    rule_id="R2A_EPID_LSIL",
                                    stage=2,
                                    rule_name="Morfometria de Lesão de Baixo Grau (LSIL - TBS 2014 / Regra R2)",
                                    variable_name="A_rel, N/C, citoplasma maduro, halo, multinucleação",
                                    measured_value={
                                        "A_rel": round(ratio_area, 2),
                                        "nc_ratio": round(nc, 3),
                                        "area_cell_Ac": cell.area_cell,
                                        "num_nuclei_nn": cell.num_nuclei,
                                        "has_perinuclear_halo": cell.has_perinuclear_halo,
                                        "has_classic_hpv_cytopathy": has_hpv,
                                        "H_rel": round(ratio_od, 2),
                                        "cv_od": round(cv_od_val, 3) if cv_od_val is not None else None,
                                        "mu_area_lsil_D9": mu_area_lsil,
                                    },
                                    operator="AND",
                                    threshold_value={"A_rel_min": float(lg_px.get("ratio_area_lsil_min", 2.00)), "nc_max": 0.48},
                                    target_level="INSTANCE",
                                    target_id=cell.instance_id,
                                    patch_id=cell.patch_id,
                                    bbox=cell.bbox,
                                    description=(
                                        f"Célula escamosa madura (Ac={cell.area_cell} {unit_label}) com cariomegalia "
                                        f"(A_rel={round(ratio_area, 2)}x), razão N/C={round(nc, 3)}, H_rel={round(ratio_od, 2)}, "
                                        f"coilocitose={cell.has_perinuclear_halo}, multinucleação={cell.num_nuclei > 1}, "
                                        "compatível com candidata a LSIL."
                                    ),
                                )
                            )
                    else:
                        candidate_squamous_findings.append({
                            "category": SquamousBethesdaCategory.ASC_US,
                            "cell": cell,
                            "is_high_grade": False,
                            "is_invasive": False,
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2A_EPID_ASCUS",
                                stage=2,
                                rule_name="Morfometria de ASC-US (TBS 2014 / Regra R1)",
                                variable_name="A_rel, N/C, H_rel, Ic, incerteza/artefato",
                                measured_value={
                                    "A_rel": round(ratio_area, 2),
                                    "nc_ratio": round(nc, 3),
                                    "H_rel": round(ratio_od, 2),
                                    "irregularity_contour_Ic": round(ic, 3),
                                    "is_cell_uncertain": is_cell_uncertain,
                                    "has_drying_artifact": cell_has_drying,
                                },
                                operator="AND",
                                threshold_value={"A_rel_min": px_ratio_ascus_min, "nc_min": px_nc_ascus_min},
                                target_level="INSTANCE",
                                target_id=cell.instance_id,
                                patch_id=cell.patch_id,
                                bbox=cell.bbox,
                                description=(
                                    f"Célula com aumento nuclear limítrofe (A_rel={round(ratio_area, 2)}x), "
                                    f"razão N/C={round(nc, 3)}, H_rel={round(ratio_od, 2)}, compatível com ASC-US."
                                ),
                            )
                        )
                continue

            # Acoplamento de incerteza do classificador e artefatos (Regra R5 / Itens 4 e 5 da Auditoria)
            cell_has_drying = cell.has_drying_artifact or cell.is_poorly_preserved or data.has_drying_artifact
            is_cell_uncertain = (
                cell.classifier_uncertainty is True or
                (isinstance(cell.classifier_uncertainty, float) and cell.classifier_uncertainty > 0.30) or
                cell.is_abstained is True or
                cell.is_qualitatively_insufficient is True
            )

            # --- SUB-RAMO 2A.1: Eixo Basal / Metaplásico (Alto Grau, Invasão e CEC) ---
            is_high_nc = nc >= nc_high_min
            has_irregular_contour = (cell.solidity <= solidity_high_max) or (ic >= irreg_high_min)
            is_hyperchromatic = ratio_od >= hyperchromasia_ascus_min

            if is_high_nc:
                # Se for célula identificada em processo de reparo/regeneração exuberante, não enquadra como lesão
                if cell.is_reparative:
                    continue

                has_cec_pleomorphism = (
                    cell.is_pleomorphic or
                    (
                        cell.aspect_ratio is not None
                        and cell.aspect_ratio >= aspect_ratio_cec_min
                        and (has_irregular_contour and is_hyperchromatic)
                    )
                )

                # Carcinoma Epidermoide (CEC): critérios de malignidade invasora (Item 4.2 da Auditoria)
                is_cec = False
                cec_rule_id = "R2A_BASAL_CEC"
                cec_desc = ""

                if slide_has_tumor_diathesis and (cell.has_macronucleolus or has_cec_pleomorphism) and not cell_has_drying:
                    is_cec = True
                    cec_rule_id = "R2A_BASAL_CEC_DIATHESIS"
                    cec_desc = (
                        f"Célula com morfologia de CEC: N/C={round(nc, 3)}, irregularidade Ic={round(ic, 3)}, "
                        "macronucléolo/pleomorfismo e diátese tumoral de fundo (Bethesda 2014, Seção 6.2)."
                    )
                elif (
                    cell.is_pleomorphic
                    and cell.aspect_ratio is not None
                    and cell.aspect_ratio >= aspect_ratio_cec_min
                    and not cell_has_drying
                ):
                    is_cec = True
                    cec_rule_id = "R2A_BASAL_CEC_KERATINIZING"
                    cec_desc = (
                        f"Célula com pleomorfismo bizarro em fibra/girino (razão de eixos={cell.aspect_ratio} >= {aspect_ratio_cec_min}) "
                        "compatível com CEC queratinizante clássico (Bethesda 2014, Seção 6.2)."
                    )

                if is_cec:
                    candidate_squamous_findings.append({
                        "category": SquamousBethesdaCategory.CEC,
                        "cell": cell,
                        "is_high_grade": True,
                        "is_invasive": True
                    })
                    rules_trace.append(
                        ActivatedRuleTrace(
                            rule_id=cec_rule_id,
                            stage=2,
                            rule_name="Morfometria de Carcinoma Epidermoide (CEC)",
                            variable_name="N/C, Ic, macronucléolo, pleomorfismo, diátese",
                            measured_value={
                                "nc_ratio": round(nc, 3),
                                "irregularity_contour_Ic": round(ic, 3),
                                "has_macronucleolus": cell.has_macronucleolus,
                                "is_pleomorphic": cell.is_pleomorphic,
                                "aspect_ratio": cell.aspect_ratio,
                                "slide_has_tumor_diathesis": slide_has_tumor_diathesis,
                            },
                            operator="AND",
                            threshold_value={"nc_min": nc_high_min, "irreg_min": irreg_high_min},
                            target_level="INSTANCE",
                            target_id=cell.instance_id,
                            patch_id=cell.patch_id,
                            bbox=cell.bbox,
                            description=cec_desc
                        )
                    )
                elif slide_has_tumor_diathesis and not (cell.has_macronucleolus or has_cec_pleomorphism) and not cell_has_drying and has_irregular_contour and is_hyperchromatic:
                    # HSIL com características suspeitas de invasão (TBS 2014, Seção 6.1)
                    candidate_squamous_findings.append({
                        "category": SquamousBethesdaCategory.HSIL_SUSPECT_INVASION,
                        "cell": cell,
                        "is_high_grade": True,
                        "is_invasive": True
                    })
                    rules_trace.append(
                        ActivatedRuleTrace(
                            rule_id="R2A_BASAL_HSIL_SUSPECT_INVASION",
                            stage=2,
                            rule_name="Morfometria de HSIL com Suspeita de Invasão",
                            variable_name="N/C, Ic, diátese tumoral",
                            measured_value={
                                "nc_ratio": round(nc, 3),
                                "irregularity_contour_Ic": round(ic, 3),
                                "slide_has_tumor_diathesis": slide_has_tumor_diathesis,
                            },
                            operator="AND",
                            threshold_value={"nc_min": nc_high_min, "tumor_diathesis": True},
                            target_level="INSTANCE",
                            target_id=cell.instance_id,
                            patch_id=cell.patch_id,
                            bbox=cell.bbox,
                            description=(
                                f"Célula de alto grau (N/C={round(nc, 3)}, Ic={round(ic, 3)}) em fundo com diátese tumoral, "
                                "sem estigmas bizarros de CEC queratinizante clássico. Enquadrada como "
                                "'HSIL com características suspeitas de invasão' (Bethesda 2014, Seção 6.1)."
                            )
                        )
                    )
                else:
                    # Avaliação de certeza inequívoca isolada (Item 2 da Auditoria)
                    is_unequivocal = False
                    if cell.is_unequivocal_high_grade and not cell_has_drying and not is_cell_uncertain:
                        is_unequivocal = True
                    elif allow_morpho_unequivocal and not cell.is_atypical_metaplastic and not self._is_slide_atrophic(data) and not cell_has_drying and not is_cell_uncertain:
                        if (
                            nc >= unequivocal_nc_min
                            and cell.fuzzy_scores.get("mu_nc_high", 0.0) >= unequivocal_mu_nc_min
                            and ic >= unequivocal_irreg_min
                            and ratio_od >= unequivocal_od_ratio_min
                        ):
                            is_unequivocal = True

                    if is_unequivocal:
                        candidate_squamous_findings.append({
                            "category": "CANDIDATA_ALTO_GRAU",
                            "cell": cell,
                            "is_high_grade": True,
                            "is_invasive": False,
                            "is_unequivocal": True,
                            "is_qualitatively_insufficient": False
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2A_BASAL_HIGH_GRADE_UNEQUIVOCAL",
                                stage=2,
                                rule_name="Morfometria do Eixo Basal/Alto Grau (Célula Inequívoca)",
                                variable_name="N/C, Sn, Ic, is_unequivocal",
                                measured_value={
                                    "nc_ratio": round(nc, 3),
                                    "irregularity_contour_Ic": round(ic, 3),
                                    "solidity_Sn": round(cell.solidity, 3),
                                    "mu_nc_high_D9": cell.fuzzy_scores.get("mu_nc_high", 0.0),
                                    "is_unequivocal": True,
                                },
                                operator="AND",
                                threshold_value={"nc_min": nc_high_min, "solidity_max": solidity_high_max},
                                target_level="INSTANCE",
                                target_id=cell.instance_id,
                                patch_id=cell.patch_id,
                                bbox=cell.bbox,
                                description=(
                                    f"Célula com características inequívocas de alto grau: razão N/C={round(nc, 3)}, "
                                    f"irregularidade Ic={round(ic, 3)}, suporte fuzzy D9={cell.fuzzy_scores.get('mu_nc_high', 0.0)}."
                                )
                            )
                        )
                    elif (
                        (
                            (has_irregular_contour and is_hyperchromatic)
                            or (nc >= nc_high_marked and (is_hyperchromatic or has_irregular_contour))
                        )
                        and not cell_has_drying
                        and not is_cell_uncertain
                    ):
                        candidate_squamous_findings.append({
                            "category": "CANDIDATA_ALTO_GRAU",
                            "cell": cell,
                            "is_high_grade": True,
                            "is_invasive": False,
                            "is_unequivocal": False,
                            "is_qualitatively_insufficient": False
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2A_BASAL_HIGH_GRADE",
                                stage=2,
                                rule_name="Morfometria do Eixo Basal/Alto Grau (Candidata HSIL/ASC-H)",
                                variable_name="N/C, Sn, Ic, is_unequivocal",
                                measured_value={
                                    "nc_ratio": round(nc, 3),
                                    "irregularity_contour_Ic": round(ic, 3),
                                    "solidity_Sn": round(cell.solidity, 3),
                                    "A_rel": round(ratio_area, 2),
                                    "iod_D8": cell.iod,
                                    "mu_nc_high_D9": cell.fuzzy_scores.get("mu_nc_high", 0.0),
                                    "is_unequivocal": False,
                                },
                                operator="AND",
                                threshold_value={"nc_min": nc_high_min, "solidity_max": solidity_high_max},
                                target_level="INSTANCE",
                                target_id=cell.instance_id,
                                patch_id=cell.patch_id,
                                bbox=cell.bbox,
                                description=(
                                    f"Célula com características morfométricas de alto grau: razão N/C={round(nc, 3)}, "
                                    f"irregularidade Ic={round(ic, 3)}, suporte fuzzy D9={cell.fuzzy_scores.get('mu_nc_high', 0.0)} "
                                    f"(inequívoca=False). Submetida à consolidação da Regra R5 no Estágio 3."
                                )
                            )
                        )
                    else:
                        # Toda célula não-reparativa com N/C >= nc_high_min (eixo basal/imaturo) sem critérios
                        # completos de HSIL ou sob incerteza/artefato é retida em ASC-H (monotônico em N/C)
                        candidate_squamous_findings.append({
                            "category": "CANDIDATA_ASC_H",
                            "cell": cell,
                            "is_high_grade": True,
                            "is_invasive": False,
                            "is_unequivocal": False,
                            "is_qualitatively_insufficient": True
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2A_BASAL_QUALITATIVE_ASCH",
                                stage=2,
                                rule_name="Morfometria de ASC-H por Insuficiência Qualitativa / Incerteza (Regra R5)",
                                variable_name="N/C, Ic, has_drying_artifact, is_cell_uncertain",
                                measured_value={
                                    "nc_ratio": round(nc, 3),
                                    "irregularity_contour_Ic": round(ic, 3),
                                    "has_drying_artifact": cell_has_drying,
                                    "is_cell_uncertain": is_cell_uncertain,
                                    "mu_nc_high_D9": cell.fuzzy_scores.get("mu_nc_high", 0.0),
                                },
                                operator="WARN_DOWNGRADE",
                                threshold_value="Insuficiência qualitativa de alto grau",
                                target_level="INSTANCE",
                                target_id=cell.instance_id,
                                patch_id=cell.patch_id,
                                bbox=cell.bbox,
                                description=(
                                    f"Célula com alta relação N/C ({round(nc, 3)}), porém apresentando insuficiência qualitativa "
                                    f"(preservação/dessecamento={cell_has_drying}, incerteza do classificador={is_cell_uncertain} "
                                    f"ou morfologia limítrofe). Enquadrada como candidata restrita a ASC-H (TBS 2014, Seção 6.1 e Tabela 7)."
                                )
                            )
                        )
                continue

            # --- SUB-RAMO 2A.2: Eixo Epidérmico (Maduro - LSIL e ASC-US) (Item 4.1 da Auditoria) ---
            cell_mat = (cell.cellular_maturity or "").lower().strip()
            cell_ac_scaled = (cell.area_cell * area_to_um2) if cell.area_cell is not None else 0.0
            if cell_mat in ("basal", "parabasal", "basal/parabasal"):
                is_mature_cytoplasm = False
            elif cell_mat in ("intermediária", "intermediaria", "superficial"):
                is_mature_cytoplasm = True
            else:
                is_mature_cytoplasm = (cell_ac_scaled / a_ref) >= mature_cytoplasm_rel_min
            has_classic_hpv_cytopathy = bool(
                cell.has_perinuclear_halo or
                cell.num_nuclei > 1 or
                cell.is_binucleated
            )
            has_lsil_cytopathy = (
                has_classic_hpv_cytopathy or
                ratio_od >= hyperchromasia_lsil_min
            )
            mu_area_lsil = cell.fuzzy_scores.get("mu_area_lsil", 0.0)
            is_borderline_lsil_without_cytopathy = (
                not has_classic_hpv_cytopathy and mu_area_lsil < min_mu_area_lsil_without_cytopathy
            )

            # Critérios morfológicos completos de LSIL (Tabela A.3 / TBS 2014; alinhado com N/C >= nc_high_min em alto grau)
            if ratio_area > ratio_area_lsil_min and is_mature_cytoplasm and nc < nc_high_min and has_lsil_cytopathy:
                if cell_has_drying or is_cell_uncertain:
                    # Roteamento determinístico para ASC-US por incerteza / dessecamento (Regra R5 / Tabela 8)
                    candidate_squamous_findings.append({
                        "category": SquamousBethesdaCategory.ASC_US,
                        "cell": cell,
                        "is_high_grade": False,
                        "is_invasive": False
                    })
                    rules_trace.append(
                        ActivatedRuleTrace(
                            rule_id="R2A_EPID_UNCERTAINTY_ROUTED_ASCUS",
                            stage=2,
                            rule_name="Roteamento para ASC-US por Incerteza do Classificador / Dessecamento",
                            variable_name="A_rel, classifier_uncertainty, drying_artifact",
                            measured_value={
                                "A_rel": round(ratio_area, 2),
                                "has_drying_artifact": cell_has_drying,
                                "is_cell_uncertain": is_cell_uncertain,
                            },
                            operator="ROUTED_ASCUS",
                            threshold_value="LSIL com incerteza qualitativa -> ASC-US",
                            target_level="INSTANCE",
                            target_id=cell.instance_id,
                            patch_id=cell.patch_id,
                            bbox=cell.bbox,
                            description=(
                                f"Célula madura com aumento nuclear (A_rel={round(ratio_area, 2)}x), "
                                f"porém associada a incerteza do classificador ({is_cell_uncertain}) ou artefato "
                                f"de dessecamento ({cell_has_drying}). Roteada deterministicamente para ASC-US "
                                "(Bethesda TBS 2014, Tabela 8 e Regra R5)."
                            )
                        )
                    )
                else:
                    candidate_squamous_findings.append({
                        "category": SquamousBethesdaCategory.LSIL,
                        "cell": cell,
                        "is_high_grade": False,
                        "is_invasive": False,
                        "has_classic_hpv_cytopathy": has_classic_hpv_cytopathy,
                        "is_qualitatively_insufficient": bool(
                            cell.is_qualitatively_insufficient or is_borderline_lsil_without_cytopathy
                        ),
                        "cell_has_drying": cell_has_drying,
                        "is_cell_uncertain": is_cell_uncertain,
                        "mu_area_lsil": mu_area_lsil,
                    })
                    rules_trace.append(
                        ActivatedRuleTrace(
                            rule_id="R2A_EPID_LSIL",
                            stage=2,
                            rule_name="Morfometria de Lesão de Baixo Grau (LSIL - TBS 2014 / Regra R2)",
                            variable_name="A_rel, N/C, citoplasma maduro, halo, multinucleação",
                            measured_value={
                                "A_rel": round(ratio_area, 2),
                                "nc_ratio": round(nc, 3),
                                "area_cell_Ac": cell.area_cell,
                                "num_nuclei_nn": cell.num_nuclei,
                                "has_perinuclear_halo": cell.has_perinuclear_halo,
                                "has_classic_hpv_cytopathy": has_classic_hpv_cytopathy,
                                "H_rel": round(ratio_od, 2),
                                "mu_area_lsil_D9": mu_area_lsil,
                            },
                            operator="AND",
                            threshold_value={"A_rel_min": ratio_area_lsil_min, "nc_max": nc_high_min},
                            target_level="INSTANCE",
                            target_id=cell.instance_id,
                            patch_id=cell.patch_id,
                            bbox=cell.bbox,
                            description=(
                                f"Célula escamosa madura (Ac={cell.area_cell} {unit_label}) com aumento nuclear marcante "
                                f"(A_rel={round(ratio_area, 2)}x > {ratio_area_lsil_min}x), razão N/C moderada ({round(nc, 3)}), "
                                f"coilocitose={cell.has_perinuclear_halo}, multinucleação={cell.num_nuclei > 1} "
                                f"(efeito citopático clássico HPV={has_classic_hpv_cytopathy}), compatível com candidata a LSIL."
                            )
                        )
                    )
            # Critérios morfológicos completos de ASC-US (inclui cariomegalia madura >= 2.5x mesmo normo/hipocrômica)
            elif (
                ratio_area >= ratio_area_ascus_min and
                nc_ascus_min <= nc < max(nc_ascus_max, nc_high_min) and
                (
                    is_mature_cytoplasm or
                    ratio_od >= hyperchromasia_ascus_min or
                    has_lsil_cytopathy or
                    is_cell_uncertain or
                    cell_has_drying
                )
            ):
                candidate_squamous_findings.append({
                    "category": SquamousBethesdaCategory.ASC_US,
                    "cell": cell,
                    "is_high_grade": False,
                    "is_invasive": False
                })
                rules_trace.append(
                    ActivatedRuleTrace(
                        rule_id="R2A_EPID_ASCUS",
                        stage=2,
                        rule_name="Morfometria de ASC-US (TBS 2014 / Regra R1)",
                        variable_name="A_rel, N/C, H_rel, Ic, incerteza/artefato",
                        measured_value={
                            "A_rel": round(ratio_area, 2),
                            "nc_ratio": round(nc, 3),
                            "H_rel": round(ratio_od, 2),
                            "irregularity_contour_Ic": round(ic, 3),
                            "is_cell_uncertain": is_cell_uncertain,
                            "has_drying_artifact": cell_has_drying,
                        },
                        operator="AND",
                        threshold_value={
                            "A_rel_min": ratio_area_ascus_min,
                            "nc": [nc_ascus_min, max(nc_ascus_max, nc_high_min)],
                        },
                        target_level="INSTANCE",
                        target_id=cell.instance_id,
                        patch_id=cell.patch_id,
                        bbox=cell.bbox,
                        description=(
                            f"Célula com aumento nuclear (A_rel={round(ratio_area, 2)}x), razão N/C={round(nc, 3)}, "
                            f"Ic={round(ic, 3)}, H_rel={round(ratio_od, 2)} (incerteza={is_cell_uncertain}, "
                            f"dessecamento={cell_has_drying}), compatível com ASC-US."
                        )
                    )
                )

        # ----------------------------------------------------------------------
        # RAMO 2B: Aglomerados Celulares / Clusters (Linhagem Glandular e P1–P10)
        # ----------------------------------------------------------------------
        min_upstream_cluster_cells = int(px_calib.get("min_upstream_cluster_cells", 4))
        for cluster in data.clusters:
            # Ignora aglomerados identificados como reparo típico com macronucléolos regulares
            if cluster.is_reparative_syncytium:
                continue

            # Na parte anterior do pipeline (extract.py), DBSCAN agrupa pares/trios escamosos próximos
            # (especialmente com eps=30µm em mpp=0.228); restringe avaliação glandular a clusters HCG densos (>= 4 células)
            if is_upstream_pipeline and (
                not cluster.is_hyperchromatic_crowded_group
                or cluster.num_cells < min_upstream_cluster_cells
            ):
                continue

            # Distinção clínica entre HCG escamoso (sincício de HSIL) e aglomerado glandular (P0.3)
            has_3d_overlap = bool(
                cluster.is_3d_overlapping or cluster.nuclear_overlapping_ratio >= overlapping_ratio_min
            )
            has_glandular_arch_signal = bool(
                cluster.loss_of_honeycomb
                or cluster.has_palisading
                or cluster.has_feathering
                or cluster.has_rosettes
            )
            has_explicit_glandular_origin = any(
                term in (cluster.glandular_origin or "").lower()
                for term in ("endocervic", "endometrial", "extrauterin")
            )
            has_positive_glandular_architecture = bool(
                (has_3d_overlap and has_glandular_arch_signal) or has_explicit_glandular_origin
            )
            has_marked_atypia = bool(cluster.has_marked_nuclear_atypia or cluster.has_macronucleoli)

            # Verificação de má preservação, dessecamento ou incerteza do classificador no cluster (Item 6.1)
            cluster_uncertainty_val = getattr(cluster, "classifier_uncertainty", None)
            is_cluster_uncertain = (
                cluster_uncertainty_val is True or
                (isinstance(cluster_uncertainty_val, (int, float)) and not isinstance(cluster_uncertainty_val, bool) and cluster_uncertainty_val > 0.30) or
                getattr(cluster, "is_abstained", False) is True or
                getattr(cluster, "is_qualitatively_insufficient", False) is True or
                getattr(cluster, "is_inconclusive", False) is True
            )
            cluster_poorly_preserved = (
                getattr(cluster, "is_poorly_preserved", False) is True or
                getattr(cluster, "is_well_preserved", True) is False or
                getattr(cluster, "has_drying_artifact", False) is True or
                data.has_drying_artifact is True
            )
            cluster_has_artifact_or_uncertainty = is_cluster_uncertain or cluster_poorly_preserved
            has_unequivocal_diathesis_and_macronucleoli = bool(
                cluster.has_macronucleoli and (cluster.has_dirty_background_diathesis or data.has_tumor_diathesis)
            )

            if has_positive_glandular_architecture or has_marked_atypia:
                # 1. Adenocarcinoma Invasor com especificação formal de origem (Item 5.3 da Auditoria)
                if cluster.has_macronucleoli and (
                    cluster.has_dirty_background_diathesis or
                    data.has_tumor_diathesis or
                    cluster.has_marked_nuclear_atypia
                ):
                    if cluster_has_artifact_or_uncertainty and not has_unequivocal_diathesis_and_macronucleoli:
                        candidate_glandular_findings.append({
                            "category": GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA,
                            "cluster": cluster
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2B_GLAND_ARTIFACT_UNCERTAINTY_DOWNGRADE",
                                stage=2,
                                rule_name="Retenção Glandular em AGC Favor Neoplasia por Má Preservação / Incerteza",
                                variable_name="is_poorly_preserved, classifier_uncertainty, has_drying_artifact",
                                measured_value={
                                    "cluster_id": cluster.cluster_id,
                                    "cluster_poorly_preserved": cluster_poorly_preserved,
                                    "is_cluster_uncertain": is_cluster_uncertain,
                                    "has_unequivocal_diathesis_and_macronucleoli": False,
                                },
                                operator="WARN_DOWNGRADE",
                                threshold_value="Ausência de diátese tumoral combinada com macronucléolos sob artefato/incerteza",
                                target_level="CLUSTER",
                                target_id=cluster.cluster_id,
                                patch_id=cluster.patch_id,
                                bbox=cluster.bbox,
                                description=(
                                    "Aglomerado glandular com atipia acentuada, porém associado a má preservação, dessecamento "
                                    "ou incerteza do classificador e sem diátese tumoral inequívoca combinada a macronucléolos. "
                                    "Retido em AGC favorecendo neoplasia por segurança diagnóstica (Bethesda 2014, Seção 7.3 e Seção 8)."
                                )
                            )
                        )
                    else:
                        origin = (cluster.glandular_origin or "").lower()
                        if "endocervic" in origin:
                            adeno_cat = GlandularBethesdaCategory.ADENOCARCINOMA_ENDOCERVICAL
                        elif "endometrial" in origin:
                            adeno_cat = GlandularBethesdaCategory.ADENOCARCINOMA_ENDOMETRIAL
                        elif "extrauterin" in origin:
                            adeno_cat = GlandularBethesdaCategory.ADENOCARCINOMA_EXTRAUTERINE
                        elif bool(re.search(r"\bnos\b", origin)) or "sem outra" in origin:
                            adeno_cat = GlandularBethesdaCategory.ADENOCARCINOMA_NOS
                        else:
                            adeno_cat = GlandularBethesdaCategory.ADENOCARCINOMA

                        candidate_glandular_findings.append({
                            "category": adeno_cat,
                            "cluster": cluster
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2B_GLAND_ADENOCARCINOMA",
                                stage=2,
                                rule_name=f"Arquitetura e Atipia de {adeno_cat.value}",
                                variable_name="sobreposição 3D, perda de favo de mel, macronucléolos, diátese, origem",
                                measured_value={
                                    "cluster_id": cluster.cluster_id,
                                    "has_macronucleoli": cluster.has_macronucleoli,
                                    "has_dirty_background_diathesis": cluster.has_dirty_background_diathesis,
                                    "has_marked_nuclear_atypia": cluster.has_marked_nuclear_atypia,
                                    "glandular_origin": cluster.glandular_origin,
                                    "category_emitted": adeno_cat.value,
                                },
                                operator="AND",
                                threshold_value="Macronucléolos em cluster 3D com perda de favo e atipia marcante",
                                target_level="CLUSTER",
                                target_id=cluster.cluster_id,
                                patch_id=cluster.patch_id,
                                bbox=cluster.bbox,
                                description=(
                                    f"Aglomerado glandular com sobreposição 3D densa, macronucléolos proeminentes, "
                                    f"perda de favo e atipia nuclear acentuada, enquadrado como {adeno_cat.value} "
                                    "(Bethesda Seção 7.5 / Apêndice A.4)."
                                )
                            )
                        )
                # 2. Adenocarcinoma In Situ (AIS): exige arquitetura glandular positiva, nunca apenas alongamento isolado
                elif (
                    has_positive_glandular_architecture
                    or (
                        (cluster.has_mitoses or cluster.has_apoptotic_bodies)
                        and has_3d_overlap
                        and (cluster.loss_of_honeycomb or cluster.has_rosettes or cluster.has_feathering)
                    )
                ) and (
                    cluster.has_mitoses
                    or cluster.has_apoptotic_bodies
                    or cluster.nuclear_elongation_ratio >= ais_elongation_min
                ):
                    if cluster_has_artifact_or_uncertainty and not has_unequivocal_diathesis_and_macronucleoli:
                        candidate_glandular_findings.append({
                            "category": GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA,
                            "cluster": cluster
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2B_GLAND_AIS_ARTIFACT_UNCERTAINTY_DOWNGRADE",
                                stage=2,
                                rule_name="Retenção de Candidato a AIS em AGC Favor Neoplasia por Artefato / Incerteza",
                                variable_name="is_poorly_preserved, classifier_uncertainty, has_drying_artifact",
                                measured_value={
                                    "cluster_id": cluster.cluster_id,
                                    "cluster_poorly_preserved": cluster_poorly_preserved,
                                    "is_cluster_uncertain": is_cluster_uncertain,
                                    "has_mitoses": cluster.has_mitoses,
                                    "nuclear_elongation_ratio": cluster.nuclear_elongation_ratio,
                                },
                                operator="WARN_DOWNGRADE",
                                threshold_value="Critérios de AIS sob má preservação ou incerteza do classificador -> AGC favor neoplasia",
                                target_level="CLUSTER",
                                target_id=cluster.cluster_id,
                                patch_id=cluster.patch_id,
                                bbox=cluster.bbox,
                                description=(
                                    f"Aglomerado com arquitetura sugestiva de AIS, porém sob má preservação/dessecamento "
                                    f"({cluster_poorly_preserved}) ou incerteza do classificador ({is_cluster_uncertain}). "
                                    "Retido em AGC favorecendo neoplasia (Bethesda 2014, Seção 7.3 e Seção 8)."
                                )
                            )
                        )
                    else:
                        candidate_glandular_findings.append({
                            "category": GlandularBethesdaCategory.AIS,
                            "cluster": cluster
                        })
                        rules_trace.append(
                            ActivatedRuleTrace(
                                rule_id="R2B_GLAND_AIS",
                                stage=2,
                                rule_name="Arquitetura de Adenocarcinoma in situ (AIS)",
                                variable_name="sobreposição 3D, favo de mel, feathering/rosetas/paliçada, mitoses, alongamento",
                                measured_value={
                                    "cluster_id": cluster.cluster_id,
                                    "is_3d_overlapping": cluster.is_3d_overlapping,
                                    "loss_of_honeycomb": cluster.loss_of_honeycomb,
                                    "has_palisading": cluster.has_palisading,
                                    "has_mitoses": cluster.has_mitoses,
                                    "nuclear_elongation_ratio": cluster.nuclear_elongation_ratio,
                                },
                                operator="AND",
                                threshold_value={"elongation_min": ais_elongation_min, "mitoses": True},
                                target_level="CLUSTER",
                                target_id=cluster.cluster_id,
                                patch_id=cluster.patch_id,
                                bbox=cluster.bbox,
                                description=(
                                    f"Cluster com arquitetura de AIS: perda de favo de mel, pseudoestratificação com "
                                    f"alongamento nuclear ({cluster.nuclear_elongation_ratio} >= {ais_elongation_min}), "
                                    "rosetas/feathering e figuras de mitose (Bethesda Seção 7.4)."
                                )
                            )
                        )
                # 3. AGC Favorecendo Neoplasia
                elif cluster.has_marked_nuclear_atypia or (
                    cluster.nuclear_overlapping_ratio >= favor_neoplasia_overlapping_min and
                    cluster.loss_of_honeycomb and
                    (cluster.has_rosettes or cluster.has_feathering or cluster.has_palisading)
                ):
                    candidate_glandular_findings.append({
                        "category": GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA,
                        "cluster": cluster
                    })
                    rules_trace.append(
                        ActivatedRuleTrace(
                            rule_id="R2B_GLAND_AGC_FAVOR_NEOPLASIA",
                            stage=2,
                            rule_name="Arquitetura de AGC Favorecendo Neoplasia",
                            variable_name="sobreposição acentuada, rosetas/feathering/paliçada, atipia nuclear marcante",
                            measured_value={
                                "cluster_id": cluster.cluster_id,
                                "nuclear_overlapping_ratio": cluster.nuclear_overlapping_ratio,
                                "has_marked_nuclear_atypia": cluster.has_marked_nuclear_atypia,
                                "has_palisading": cluster.has_palisading,
                            },
                            operator="AND",
                            threshold_value={"overlapping_min": favor_neoplasia_overlapping_min},
                            target_level="CLUSTER",
                            target_id=cluster.cluster_id,
                            patch_id=cluster.patch_id,
                            bbox=cluster.bbox,
                            description=(
                                "Cluster com arquitetura glandular marcadamente atípica favorecendo processo "
                                "neoplásico (Bethesda 2014, Seção 7.3: AGC favor neoplasia)."
                            )
                        )
                    )
                # 4. AGC com Origem Especificada ou NOS
                else:
                    origin = (cluster.glandular_origin or "").lower()
                    if "endocervical" in origin:
                        target_cat = GlandularBethesdaCategory.AGC_ENDOCERVICAL
                        rule_code = "R2B_GLAND_AGC_ENDOCERVICAL"
                        rule_label = "AGC de Origem Endocervical"
                    elif "endometrial" in origin:
                        target_cat = GlandularBethesdaCategory.AGC_ENDOMETRIAL
                        rule_code = "R2B_GLAND_AGC_ENDOMETRIAL"
                        rule_label = "AGC de Origem Endometrial"
                    else:
                        target_cat = GlandularBethesdaCategory.AGC_NOS
                        rule_code = "R2B_GLAND_AGC_NOS"
                        rule_label = "AGC sem outra especificação (NOS)"

                    candidate_glandular_findings.append({
                        "category": target_cat,
                        "cluster": cluster
                    })
                    rules_trace.append(
                        ActivatedRuleTrace(
                            rule_id=rule_code,
                            stage=2,
                            rule_name=rule_label,
                            variable_name="sobreposição 3D (P6), perda de favo de mel (P8) e origem glandular",
                            measured_value={
                                "cluster_id": cluster.cluster_id,
                                "has_feathering": cluster.has_feathering,
                                "has_rosettes": cluster.has_rosettes,
                                "has_palisading": cluster.has_palisading,
                                "glandular_origin": cluster.glandular_origin,
                            },
                            operator="AND",
                            threshold_value="Critérios arquiteturais glandulares",
                            target_level="CLUSTER",
                            target_id=cluster.cluster_id,
                            patch_id=cluster.patch_id,
                            bbox=cluster.bbox,
                            description=(
                                f"Aglomerado celular com sobreposição tridimensional (P6), perda do favo de mel "
                                f"e arranjos atípicos, enquadrado como {target_cat.value} (Bethesda Seção 7.2)."
                            )
                        )
                    )
        # ----------------------------------------------------------------------
        # ATIVAÇÃO DE AGC ENDOMETRIAL POR CÉLULAS ENDOMETRIAIS ATÍPICAS (Item 7)
        # ----------------------------------------------------------------------
        if (data.has_endometrial_cells or data.endometrial_cells_count > 0) and data.is_endometrial_cytologically_benign is False:
            candidate_glandular_findings.append({
                "category": GlandularBethesdaCategory.AGC_ENDOMETRIAL,
                "cluster": None,
                "source": "atypical_endometrial_cells",
            })
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R2B_GLAND_AGC_ENDOMETRIAL_ATYPICAL",
                    stage=2,
                    rule_name="Ativação de AGC Endometrial por Células Endometriais Atípicas",
                    variable_name="is_endometrial_cytologically_benign",
                    measured_value={"is_benign": False, "count": data.endometrial_cells_count},
                    operator="==",
                    threshold_value=False,
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        "Identificada presença de células endometriais atípicas na entrada. "
                        "Ativação mandatória da categoria AGC de origem endometrial, "
                        "independentemente da idade da paciente (Bethesda 2014, Seção 7.2)."
                    )
                )
            )

        return candidate_squamous_findings, candidate_glandular_findings

    # ==========================================================================
    # ESTÁGIO 3: INCERTEZA, REGRA R5 REFINADA E DIAGNÓSTICO DIFERENCIAL
    # ==========================================================================

    def _stage_3_uncertainty_and_differential(
        self,
        data: SlideInputData,
        candidate_squamous_findings: List[Dict[str, Any]],
        rules_trace: List[ActivatedRuleTrace]
    ) -> Tuple[List[SquamousBethesdaCategory], List[str]]:
        """
        Executa a Regra R5 refinada do Bethesda (Seção 2 da Auditoria) e a blindagem ativa contra imitadores:
          - Situação 1: Confirmação de HSIL por certeza qualitativa inequívoca (mesmo com contagem baixa: >= 1 célula).
          - Situação 2: Confirmação de HSIL por contagem populacional consolidada (>= 10 células).
          - Situação 3: Rebaixamento mandatório para ASC-H por insuficiência quantitativa (< 10) ou qualitativa.
          - Alertas determinísticos para imitadores morfológicos: atrofia, metaplasia imatura, reparo exuberante, HPV e inflamação.
        """
        confirmed_findings: List[SquamousBethesdaCategory] = []
        differential_warnings: List[str] = []

        min_cells_hsil = int(
            self.universal_constants.get("high_grade_count", {}).get("min_cells_for_hsil", 10)
        )

        high_grade_candidates = [
            f for f in candidate_squamous_findings if f.get("category") == "CANDIDATA_ALTO_GRAU"
        ]
        unequivocal_high_grade_candidates = [
            f for f in high_grade_candidates if f.get("is_unequivocal", False)
        ]
        hsil_suspect_invasion_candidates = [
            f for f in candidate_squamous_findings
            if f.get("category") == SquamousBethesdaCategory.HSIL_SUSPECT_INVASION
        ]
        cec_candidates = [
            f for f in candidate_squamous_findings if f.get("category") == SquamousBethesdaCategory.CEC
        ]
        lsil_candidates = [
            f for f in candidate_squamous_findings if f.get("category") == SquamousBethesdaCategory.LSIL
        ]
        ascus_candidates = [
            f for f in candidate_squamous_findings if f.get("category") == SquamousBethesdaCategory.ASC_US
        ]

        # 1. Carcinoma Epidermoide (CEC)
        if len(cec_candidates) > 0:
            confirmed_findings.append(SquamousBethesdaCategory.CEC)

        # 2. HSIL com Suspeita de Invasão
        if len(hsil_suspect_invasion_candidates) > 0:
            confirmed_findings.append(SquamousBethesdaCategory.HSIL_SUSPECT_INVASION)

        # 3. Alto Grau: HSIL vs. ASC-H pela Regra R5 Refinada (Itens 1, 4 e 5 da Auditoria)
        count_high_grade = len(high_grade_candidates)
        count_unequivocal = len(unequivocal_high_grade_candidates)
        asch_candidates = [
            f for f in candidate_squamous_findings
            if f.get("category") == "CANDIDATA_ASC_H" or (
                f.get("is_high_grade", False) and f.get("is_qualitatively_insufficient", False)
            )
        ]
        count_asch_qualitative = len(asch_candidates)

        # Verificação ativa de imitadores e artefatos (Seção 4.2 / Tabela 3 e Seção 7.3 - Item 1)
        is_atrophic_slide = self._is_slide_atrophic(data)
        is_unconfirmed_atrophic_mimic = is_atrophic_slide and (count_unequivocal == 0)
        all_metaplastic = (count_high_grade > 0 and all(f["cell"].is_atypical_metaplastic for f in high_grade_candidates))

        # ESTRUTURA MUTUAMENTE EXCLUSIVA (if / elif / elif - Correção do Bug Lógico Item 1):
        # SITUAÇÃO 1: Certeza Qualitativa Inequívoca (1 ou mais células inequívocas sustentam HSIL)
        if count_unequivocal >= 1:
            if SquamousBethesdaCategory.HSIL not in confirmed_findings:
                confirmed_findings.append(SquamousBethesdaCategory.HSIL)
            top_cell = unequivocal_high_grade_candidates[0]["cell"]
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R5_HIGH_GRADE_UNEQUIVOCAL_HSIL",
                    stage=3,
                    rule_name="Regra R5: Confirmação de HSIL por Célula de Alto Grau Inequívoca",
                    variable_name="unequivocal_cells_count, N/C, mu_nc_high",
                    measured_value={
                        "count_unequivocal": count_unequivocal,
                        "total_high_grade_candidates": count_high_grade,
                        "sample_cell_nc": top_cell.nc_ratio,
                        "sample_cell_mu_nc": top_cell.fuzzy_scores.get("mu_nc_high", 0.0),
                    },
                    operator=">=",
                    threshold_value=1,
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        f"Identificada(s) {count_unequivocal} célula(s) com morfologia de alto grau inequívoca "
                        f"(razão N/C marcadamente elevada, contorno irregular acentuado e alto suporte fuzzy D9). "
                        "Conforme o Sistema Bethesda (TBS 2014, Seção 6.1 e Apêndice A.4), uma única célula inequívoca "
                        "é suficiente para sustentar o laudo de HSIL, independentemente da contagem populacional total."
                    )
                )
            )
        # SITUAÇÃO 2: Certeza Quantitativa por Contagem Populacional Consolidada (>= 10 células não-mimetizadoras)
        elif count_high_grade >= min_cells_hsil and not (all_metaplastic or is_unconfirmed_atrophic_mimic):
            if SquamousBethesdaCategory.HSIL not in confirmed_findings:
                confirmed_findings.append(SquamousBethesdaCategory.HSIL)
            avg_mu_nc = statistics.mean([
                f["cell"].fuzzy_scores.get("mu_nc_high", 0.8) for f in high_grade_candidates
            ]) if count_high_grade > 0 else 0.8
            avg_iod = statistics.mean([
                f["cell"].iod or 0.0 for f in high_grade_candidates
            ]) if count_high_grade > 0 else 0.0

            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R5_HIGH_GRADE_CONFIRMED_HSIL",
                    stage=3,
                    rule_name="Regra R5: Confirmação de HSIL por Contagem Mínima Populacional",
                    variable_name="contagem_celular_alto_grau, mu_nc_high, iod",
                    measured_value={
                        "count_high_grade": count_high_grade,
                        "avg_mu_nc_D9": round(avg_mu_nc, 3),
                        "avg_iod_D8": round(avg_iod, 2),
                    },
                    operator=">=",
                    threshold_value=min_cells_hsil,
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        f"População com morfologia de alto grau atinge {count_high_grade} células "
                        f"(limiar >= {min_cells_hsil}; suporte fuzzy médio D9={round(avg_mu_nc, 3)}). "
                        "Confirma-se deterministicamente a categoria HSIL (Bethesda TBS 2014, Regra R5)."
                    )
                )
            )
        # SITUAÇÃO 3: Insuficiência Quantitativa ou Qualitativa -> Rebaixamento para ASC-H
        elif (count_high_grade >= 1) or (count_asch_qualitative >= 1):
            if SquamousBethesdaCategory.ASC_H not in confirmed_findings:
                confirmed_findings.append(SquamousBethesdaCategory.ASC_H)
            has_atypical_meta = any(f["cell"].is_atypical_metaplastic for f in high_grade_candidates)
            if is_unconfirmed_atrophic_mimic:
                reason_qualifier = "insuficiência qualitativa por padrão atrófico com prevalência de células parabasais mimetizadoras sem certeza inequívoca"
            elif all_metaplastic:
                reason_qualifier = "insuficiência qualitativa por padrão predominante de metaplasia escamosa atípica"
            elif count_asch_qualitative > 0 and count_high_grade == 0:
                reason_qualifier = "insuficiência qualitativa / incerteza do classificador em células de alta relação N/C"
            elif has_atypical_meta:
                reason_qualifier = "insuficiência quantitativa (< 10 células) associada a padrão de metaplasia atípica"
            else:
                reason_qualifier = f"insuficiência quantitativa (< {min_cells_hsil} células) e incerteza qualitativa/morfológica"

            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R5_HIGH_GRADE_DOWNGRADE_ASCH",
                    stage=3,
                    rule_name="Regra R5: Rebaixamento Determinístico para ASC-H por Incerteza Quantitativa/Qualitativa",
                    variable_name="contagem_celular_alto_grau, count_unequivocal",
                    measured_value={"count_high_grade": count_high_grade, "count_unequivocal": count_unequivocal, "count_asch_qualitative": count_asch_qualitative},
                    operator="<",
                    threshold_value=min_cells_hsil,
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        f"Detectadas {count_high_grade + count_asch_qualitative} célula(s) com alterações sugestivas de alto grau, justificando "
                        f"o enquadramento em ASC-H por {reason_qualifier} "
                        "(Bethesda TBS 2014, Seção 6.1 e Regra R5)."
                    )
                )
            )

        # 4. Baixo Grau: LSIL vs. ASC-US (Distinção Quantitativa/Qualitativa - Item 4 / Tabelas 5, 7 e Regra R5)
        low_grade_cfg = self.universal_constants.get("low_grade_count", {})
        min_cells_lsil = int(
            low_grade_cfg.get(
                "min_cells_for_lsil",
                self.universal_constants.get("high_grade_count", {}).get("min_cells_for_lsil", 1)
                if "min_cells_for_lsil" in self.universal_constants.get("high_grade_count", {})
                else 1
            )
        )
        min_mu_area_lsil = float(low_grade_cfg.get("min_mu_area_lsil_without_cytopathy", 0.55))

        valid_lsil_candidates = []
        classic_hpv_lsil_candidates = []
        downgraded_lsil_to_ascus = []

        for f in lsil_candidates:
            c = f["cell"]
            has_classic_hpv = f.get(
                "has_classic_hpv_cytopathy",
                bool(c.has_perinuclear_halo or c.num_nuclei > 1 or c.is_binucleated)
            )
            c_drying = f.get("cell_has_drying", bool(c.has_drying_artifact or c.is_poorly_preserved or data.has_drying_artifact))
            c_uncertain = f.get(
                "is_cell_uncertain",
                bool(
                    c.classifier_uncertainty is True or
                    (isinstance(c.classifier_uncertainty, float) and c.classifier_uncertainty > 0.30) or
                    c.is_abstained is True or
                    c.is_qualitatively_insufficient is True
                )
            )
            mu_area = c.fuzzy_scores.get("mu_area_lsil", f.get("mu_area_lsil", 1.0))
            is_qual_insuff = bool(
                f.get("is_qualitatively_insufficient", False) or
                c.is_qualitatively_insufficient or
                c_uncertain or
                c_drying or
                (not has_classic_hpv and mu_area < min_mu_area_lsil)
            )
            if is_qual_insuff:
                downgraded_lsil_to_ascus.append(f)
            else:
                valid_lsil_candidates.append(f)
                if has_classic_hpv:
                    classic_hpv_lsil_candidates.append(f)

        if len(classic_hpv_lsil_candidates) >= 1 or (len(valid_lsil_candidates) >= min_cells_lsil and len(valid_lsil_candidates) > 0):
            if SquamousBethesdaCategory.LSIL not in confirmed_findings:
                confirmed_findings.append(SquamousBethesdaCategory.LSIL)
        elif len(lsil_candidates) > 0:
            if SquamousBethesdaCategory.ASC_US not in confirmed_findings:
                confirmed_findings.append(SquamousBethesdaCategory.ASC_US)
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R5_LOW_GRADE_DOWNGRADE_ASCUS",
                    stage=3,
                    rule_name="Regra R5: Rebaixamento Determinístico de LSIL para ASC-US por Insuficiência Qualitativa/Quantitativa",
                    variable_name="lsil_candidates_count, has_classic_hpv_cytopathy, mu_area_lsil",
                    measured_value={
                        "total_lsil_candidates": len(lsil_candidates),
                        "classic_hpv_count": len(classic_hpv_lsil_candidates),
                        "valid_lsil_count": len(valid_lsil_candidates),
                        "downgraded_count": len(downgraded_lsil_to_ascus),
                    },
                    operator="<",
                    threshold_value={"min_cells_for_lsil": min_cells_lsil, "min_mu_area_lsil": min_mu_area_lsil},
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        "Alterações em células escamosas maduras com aumento nuclear sugestivo de baixo grau, porém "
                        "insuficientes em qualidade ou quantidade (ausência de estigma citopático clássico de HPV "
                        "com aumento nuclear limítrofe ou incerteza/artefato). Rebaixadas deterministicamente para ASC-US "
                        "(Bethesda TBS 2014, Tabelas 5, 7, Tabela A.3 e Regra R5)."
                    )
                )
            )

        if len(ascus_candidates) > 0 and SquamousBethesdaCategory.ASC_US not in confirmed_findings:
            confirmed_findings.append(SquamousBethesdaCategory.ASC_US)

        # ----------------------------------------------------------------------
        # DETECÇÃO ATIVA DE IMITADORES E ALERTAS DE DIAGNÓSTICO DIFERENCIAL (Seção 10)
        # ----------------------------------------------------------------------
        # Alerta 1: Atrofia mimetizando lesão de alto grau
        has_high_nc_finding = (
            SquamousBethesdaCategory.HSIL in confirmed_findings or
            SquamousBethesdaCategory.ASC_H in confirmed_findings or
            count_high_grade > 0
        )
        if has_high_nc_finding and is_atrophic_slide:
            warning_msg = (
                "Possível interferência de padrão atrófico mimetizando lesão de alto grau (HSIL). "
                "Recomenda-se correlação com estado estrogênico e repetição pós-estrogenização se clinicamente indicado."
            )
            differential_warnings.append(warning_msg)
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R_DIFF_ATROPHY_MIMIC",
                    stage=3,
                    rule_name="Alerta de Diagnóstico Diferencial: Padrão Atrófico vs. Alto Grau",
                    variable_name="is_atrophic, cellular_maturity",
                    measured_value={"is_atrophic": data.is_atrophic, "high_nc_present": True},
                    operator="WARN",
                    threshold_value="Padrão atrófico concomitante a alta razão N/C",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=warning_msg
                )
            )

        # Alerta de Artefato de Dessecamento / Má Preservação (Item 5 da Auditoria)
        has_drying_artifact_slide = (
            data.has_drying_artifact or
            any(c.has_drying_artifact or c.is_poorly_preserved for c in data.cells)
        )
        if has_drying_artifact_slide:
            drying_msg = (
                "Artefato de dessecamento ao ar ou má preservação celular detectado na lâmina. "
                "Aumento nuclear e hipercromasia podem ser espúrios; alterações celulares sem critérios inequívocos "
                "foram retidas em categorias de atipia indeterminada (ASC-US / ASC-H) (TBS 2014, Seção 8)."
            )
            differential_warnings.append(drying_msg)
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R_DIFF_DRYING_ARTIFACT_MIMIC",
                    stage=3,
                    rule_name="Alerta de Diagnóstico Diferencial: Artefato de Dessecamento vs. Atipia Verdadeira",
                    variable_name="has_drying_artifact, is_poorly_preserved",
                    measured_value={"has_drying_artifact": has_drying_artifact_slide},
                    operator="WARN",
                    threshold_value="Dessecamento ao ar ou má preservação presente",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=drying_msg
                )
            )

        # Alerta 2: Metaplasia Escamosa Imatura vs. HSIL/ASC-H
        has_immature_metaplasia = any(
            c.is_atypical_metaplastic or "metaplas" in (c.cell_type_annotation or "").lower()
            for c in data.cells
        )
        if has_immature_metaplasia and has_high_nc_finding:
            meta_msg = (
                "Possível interferência de metaplasia escamosa imatura mimetizando HSIL/ASC-H. "
                "Células com alta relação N/C porém contornos nucleares regulares e cromatina fina (TBS 2014, Seção 6.1)."
            )
            differential_warnings.append(meta_msg)
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R_DIFF_IMMATURE_METAPLASIA_MIMIC",
                    stage=3,
                    rule_name="Alerta de Diagnóstico Diferencial: Metaplasia Imatura vs. Lesão Intraepitelial",
                    variable_name="is_atypical_metaplastic",
                    measured_value=True,
                    operator="WARN",
                    threshold_value="Metaplasia imatura atípica",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=meta_msg
                )
            )

        # Alerta 3: Alterações Reparativas Típicas vs. Carcinoma / AGC
        has_reparative_cells = any(
            c.is_reparative for c in data.cells
        ) or any(
            cl.is_reparative_syncytium for cl in data.clusters
        )
        if has_reparative_cells:
            repair_msg = (
                "Alterações celulares compatíveis com processo regenerativo/reparativo exuberante (reparo típico). "
                "Presença de macronucléolos em folhetos coesos; diagnóstico diferencial importante contra CEC e AGC."
            )
            differential_warnings.append(repair_msg)
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R_DIFF_REPAIR_MIMIC",
                    stage=3,
                    rule_name="Alerta de Diagnóstico Diferencial: Processo Reparativo vs. Malignidade",
                    variable_name="is_reparative",
                    measured_value=True,
                    operator="WARN",
                    threshold_value="Reparo típico presente",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=repair_msg
                )
            )

        # Alerta 4: Coilocitose e efeito citopático por HPV em células maduras
        has_hpv_cytopathy = any(
            c.has_perinuclear_halo and (c.is_binucleated or c.num_nuclei > 1)
            for c in data.cells
        )
        if has_hpv_cytopathy:
            hpv_note = (
                "Alterações morfológicas características de efeito citopático por HPV identificadas: "
                "coilocitose nítida associada a bi/multinucleação em células escamosas maduras (compatível com LSIL)."
            )
            differential_warnings.append(hpv_note)

        # Alerta 5: Incerteza limítrofe por grau fuzzy (D9)
        borderline_cells = [
            c for c in data.cells
            if 0.45 <= c.fuzzy_scores.get("mu_nc_high", 0.0) <= 0.55
        ]
        if len(borderline_cells) >= 3:
            differential_warnings.append(
                f"Identificadas {len(borderline_cells)} células com grau de pertinência morfológica limítrofe "
                "para alto grau (fuzzy score D9 mu_nc_high entre 0.45 e 0.55). Recomenda-se atenção especial."
            )

        # Alerta 6: Inflamação Intensa / Artefatos como potenciais interferentes de ASC-US
        if (
            SquamousBethesdaCategory.ASC_US in confirmed_findings and
            (data.obscuration_percentage >= 40.0 or any("inflamação" in r.lower() for r in data.reactive_changes))
        ):
            inflam_msg = (
                "Achado de ASC-US em contexto de exsudato inflamatório relevante; "
                "possível atipia inflamatória/degenerativa mimetizando lesão escamosa intraepitelial."
            )
            differential_warnings.append(inflam_msg)

        return confirmed_findings, differential_warnings

    # ==========================================================================
    # ESTÁGIO 4: AGREGAÇÃO DE LÂMINA E HIERARQUIA DE GRAVIDADE (REGRAS R1 A R4)
    # ==========================================================================

    def _stage_4_slide_aggregation(
        self,
        data: SlideInputData,
        squamous_findings: List[SquamousBethesdaCategory],
        glandular_candidates: List[Dict[str, Any]],
        rules_trace: List[ActivatedRuleTrace]
    ) -> Tuple[List[str], List[str], List[str], List[str]]:
        """
        Executa as regras formais da Camada B:
          - Regra R1 (Máximo, não maioria): gravidade é o pico máximo, não mean pooling.
          - Regra R2 (Exclusão intra-linhagem): suprime ASC-US por LSIL+; suprime ASC-H por HSIL+.
          - Regra R3 (Exceção Legítima): Preserva LSIL + ASC-H simultaneamente se não houver HSIL+.
          - Regra R4 (Independência entre linhagens): Escamosa, Glandular e Outras Neoplasias coexistem no laudo.
          - Resolução determinística e reprodutível na linhagem glandular com desempate explícito de origens anatômicas.
        """
        squamous_gravity_rank = {
            SquamousBethesdaCategory.NILM: 0,
            SquamousBethesdaCategory.ASC_US: 1,
            SquamousBethesdaCategory.LSIL: 2,
            SquamousBethesdaCategory.ASC_H: 3,
            SquamousBethesdaCategory.HSIL: 4,
            SquamousBethesdaCategory.HSIL_SUSPECT_INVASION: 5,
            SquamousBethesdaCategory.CEC: 6,
        }

        active_squamous_set = set(squamous_findings)
        final_squamous: List[str] = []

        has_hsil_plus = any(
            squamous_gravity_rank.get(cat, 0) >= squamous_gravity_rank[SquamousBethesdaCategory.HSIL]
            for cat in active_squamous_set
        )
        has_lsil = SquamousBethesdaCategory.LSIL in active_squamous_set
        has_asch = SquamousBethesdaCategory.ASC_H in active_squamous_set
        has_ascus = SquamousBethesdaCategory.ASC_US in active_squamous_set

        if len(active_squamous_set) == 0:
            pass
        elif has_hsil_plus:
            max_cat = max(active_squamous_set, key=lambda c: squamous_gravity_rank.get(c, 0))
            final_squamous.append(max_cat.value)
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R1_R2_SQUAMOUS_MAX_GRAVITY",
                    stage=4,
                    rule_name="Regra R1/R2: Gravidade Máxima com Supressão de Atipias Menores",
                    variable_name="max_squamous_lesion",
                    measured_value=max_cat.value,
                    operator="MAX",
                    threshold_value="HSIL+",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        f"Achado de alto grau/malignidade ({max_cat.value}) detectado. "
                        "Conforme regras R1 e R2, atipias de menor gravidade são suprimidas na emissão do laudo."
                    )
                )
            )
        elif has_lsil and has_asch and not has_hsil_plus:
            # REGRA R3 (EXCEÇÃO LEGÍTIMA OBRIGATÓRIA):
            final_squamous.extend([SquamousBethesdaCategory.LSIL.value, SquamousBethesdaCategory.ASC_H.value])
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R3_EXCEPTION_LSIL_ASCH",
                    stage=4,
                    rule_name="Regra R3: Exceção Legítima de Coexistência LSIL + ASC-H",
                    variable_name="linhagem_escamosa_coexistencia",
                    measured_value=["LSIL", "ASC-H"],
                    operator="AND",
                    threshold_value="LSIL ativo E ASC-H ativo E HSIL+ inativo",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        "Exceção legítima à regra de exclusão (R3 ativada): a lâmina apresenta população "
                        "de LSIL clássica acompanhada de subpopulação minoritária suspeita de alto grau (ASC-H). "
                        "Ambos os diagnósticos são formalmente preservados no laudo (Bethesda 2014, Apêndice A.4)."
                    )
                )
            )
        elif has_asch:
            final_squamous.append(SquamousBethesdaCategory.ASC_H.value)
            if has_ascus:
                rules_trace.append(
                    ActivatedRuleTrace(
                        rule_id="R2_SUPPRESSION_ASCUS_BY_ASCH",
                        stage=4,
                        rule_name="Regra R2: Supressão de ASC-US por ASC-H",
                        variable_name="ASC-US suprimido",
                        measured_value="ASC-H",
                        operator=">",
                        threshold_value="ASC-US",
                        target_level="SLIDE",
                        target_id=data.slide_id,
                        description="ASC-US suprimido no laudo pela presença de atipia de maior risco (ASC-H)."
                    )
                )
        elif has_lsil:
            final_squamous.append(SquamousBethesdaCategory.LSIL.value)
            if has_ascus:
                rules_trace.append(
                    ActivatedRuleTrace(
                        rule_id="R2_SUPPRESSION_ASCUS_BY_LSIL",
                        stage=4,
                        rule_name="Regra R2: Supressão de ASC-US por LSIL",
                        variable_name="ASC-US suprimido",
                        measured_value="LSIL",
                        operator=">",
                        threshold_value="ASC-US",
                        target_level="SLIDE",
                        target_id=data.slide_id,
                        description="ASC-US suprimido no laudo pela presença de lesão definida mais grave (LSIL)."
                    )
                )
        elif has_ascus:
            final_squamous.append(SquamousBethesdaCategory.ASC_US.value)

        # Avaliação da Linhagem Glandular (com resolução determinística estrita - Item 3 da Auditoria)
        glandular_gravity_rank = {
            GlandularBethesdaCategory.NILM: 0,
            GlandularBethesdaCategory.AGC_NOS: 1,
            GlandularBethesdaCategory.AGC_ENDOCERVICAL: 1,
            GlandularBethesdaCategory.AGC_ENDOMETRIAL: 1,
            GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA: 2,
            GlandularBethesdaCategory.AIS: 3,
            GlandularBethesdaCategory.ADENOCARCINOMA: 4,
            GlandularBethesdaCategory.ADENOCARCINOMA_NOS: 4,
            GlandularBethesdaCategory.ADENOCARCINOMA_ENDOCERVICAL: 4,
            GlandularBethesdaCategory.ADENOCARCINOMA_ENDOMETRIAL: 4,
            GlandularBethesdaCategory.ADENOCARCINOMA_EXTRAUTERINE: 4,
        }

        # Especificidade anatômica: Origem especificada (3) > NOS (2) > Rótulo genérico (1)
        glandular_specificity_rank = {
            GlandularBethesdaCategory.ADENOCARCINOMA_ENDOCERVICAL: 3,
            GlandularBethesdaCategory.ADENOCARCINOMA_ENDOMETRIAL: 3,
            GlandularBethesdaCategory.ADENOCARCINOMA_EXTRAUTERINE: 3,
            GlandularBethesdaCategory.ADENOCARCINOMA_NOS: 2,
            GlandularBethesdaCategory.ADENOCARCINOMA: 1,
            GlandularBethesdaCategory.AIS: 3,
            GlandularBethesdaCategory.AGC_FAVOR_NEOPLASIA: 3,
            GlandularBethesdaCategory.AGC_ENDOCERVICAL: 3,
            GlandularBethesdaCategory.AGC_ENDOMETRIAL: 3,
            GlandularBethesdaCategory.AGC_NOS: 2,
            GlandularBethesdaCategory.NILM: 0,
        }

        # Extração ordenada e determinística dos candidatos glandulares (sem iterar sobre set não-ordenado)
        unique_glandular_cats: List[GlandularBethesdaCategory] = []
        for f in glandular_candidates:
            cat = f.get("category")
            if cat and cat not in unique_glandular_cats:
                unique_glandular_cats.append(cat)

        final_glandular: List[str] = []

        if len(unique_glandular_cats) > 0:
            max_grav = max(glandular_gravity_rank.get(c, 0) for c in unique_glandular_cats)
            # Candidatos restritos ao nível máximo de gravidade glandular
            top_candidates = [c for c in unique_glandular_cats if glandular_gravity_rank.get(c, 0) == max_grav]

            # Origens anatômicas específicas presentes no nível máximo
            specific_origins = [c for c in top_candidates if glandular_specificity_rank.get(c, 0) == 3]

            if len(specific_origins) > 0:
                # Se origens específicas estiverem presentes, suprimem NOS e rótulos genéricos.
                # Se coexistirem atipias glandulares de origens anatômicas distintas (ex.: Endocervical e Endometrial),
                # preserva ambas de forma determinística ordenadas pelo nome canônico (Apêndice A.1 / Item 3)
                selected_cats = sorted(specific_origins, key=lambda c: c.value)
            else:
                max_spec = max(glandular_specificity_rank.get(c, 0) for c in top_candidates)
                selected_cats = sorted(
                    [c for c in top_candidates if glandular_specificity_rank.get(c, 0) == max_spec],
                    key=lambda c: c.value
                )

            for cat in selected_cats:
                if cat.value not in final_glandular:
                    final_glandular.append(cat.value)

            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R1_GLANDULAR_DETERMINISTIC_RESOLUTION",
                    stage=4,
                    rule_name="Regra R1 (Glandular): Resolução Determinística por Gravidade e Origem Anatômica",
                    variable_name="max_glandular_lesions",
                    measured_value=final_glandular,
                    operator="MAX_WITH_TIEBREAKER",
                    threshold_value={"max_gravity": max_grav},
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        f"Achados glandulares resolvidos deterministicamente por pico de gravidade (nível {max_grav}) "
                        f"e precedência de origem anatômica: {final_glandular}."
                    )
                )
            )

        # Avaliação de 'Outras neoplasias malignas' (Item 6.2 e Item 7 da Auditoria / TBS 2014, Seção 5.4.3)
        final_other_malignant: List[str] = []
        if data.has_other_malignant_neoplasms:
            if data.other_malignant_neoplasms_details and data.other_malignant_neoplasms_details.strip():
                detail_str = f"{OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value}: {data.other_malignant_neoplasms_details.strip()}"
                final_other_malignant.append(detail_str)
            else:
                final_other_malignant.append(OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value)
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R4_OTHER_MALIGNANT_NEOPLASMS",
                    stage=4,
                    rule_name="Registro de Outras Neoplasias Malignas Não-Epiteliais Cervicais",
                    variable_name="has_other_malignant_neoplasms",
                    measured_value=data.other_malignant_neoplasms_details or "Outras neoplasias malignas",
                    operator="==",
                    threshold_value=True,
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        "Identificada evidência de neoplasia maligna não-epitelial cervical ou metastática "
                        f"(detalhes: {data.other_malignant_neoplasms_details or 'não especificados'}). "
                        "Classificação canônica enquadrada conforme Bethesda 2014, Seção 5.4.3."
                    )
                )
            )

        # REGRA R4: Multivaloração independente
        final_bethesda_categories: List[str] = []
        final_bethesda_categories.extend(final_squamous)
        final_bethesda_categories.extend(final_glandular)
        if data.has_other_malignant_neoplasms:
            final_bethesda_categories.append(OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value)

        active_lineages_count = sum([
            len(final_squamous) > 0,
            len(final_glandular) > 0,
            len(final_other_malignant) > 0,
        ])

        if len(final_bethesda_categories) == 0:
            final_bethesda_categories = [SquamousBethesdaCategory.NILM.value]
        elif active_lineages_count >= 2:
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R4_MULTIVALUED_INDEPENDENCE",
                    stage=4,
                    rule_name="Regra R4: Independência entre Linhagens (Multivaloração)",
                    variable_name="resultado_multivalorado",
                    measured_value=final_bethesda_categories,
                    operator="UNION",
                    threshold_value="Escamosa ∪ Glandular ∪ Outras Neoplasias",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        "As linhagens escamosa, glandular e outras neoplasias malignas coexistem de forma independente no mesmo laudo "
                        f"(Bethesda Seção 5.4 / Apêndice A.4, Regra R4). Resultado: {final_bethesda_categories}."
                    )
                )
            )

        return final_bethesda_categories, final_squamous, final_glandular, final_other_malignant

    # ==========================================================================
    # ESTÁGIO 5: QUALIFICADORES (CAMADAS A E D) E ADEQUAÇÃO DINÂMICA
    # ==========================================================================

    def _stage_5_adequacy_and_qualifiers(
        self,
        data: SlideInputData,
        final_bethesda_categories: List[str],
        differential_warnings: List[str],
        rules_trace: List[ActivatedRuleTrace]
    ) -> Tuple[AdequacyBlock, EducationalNotesBlock, Optional[GeneralCategorization], str, Optional[str], Optional[str]]:
        """
        Executa:
          1. Identificação dinâmica do tipo de preparação e aplicação dos limiares de celularidade
             (8.000 células para Convencional vs. 5.000 células para Meio Líquido).
          2. Camada A (Adequação com Precedência Revogável por Atipia Epitelial).
          3. Componente da Zona de Transformação (JEC >= 10 células).
          4. Regra Numérica Estrita: Células Endometriais em Mulheres >= 45 anos, com verificação de benignidade.
          5. Células Glandulares Pós-Histerectomia (Item 8.2 da Auditoria).
          6. Categorização Geral Médica Segura: NULA em insatisfatórias; "Outros" em células endometriais >= 45 anos.
        """
        cellularity_cfg = self.universal_constants.get("cellularity", {})
        obscuration_cfg = self.universal_constants.get("obscuration", {})
        tz_cfg = self.universal_constants.get("transformation_zone", {})
        endometrial_cfg = self.universal_constants.get("endometrial", {})

        # Determinação dinâmica do limiar de celularidade pelo tipo de preparo
        if data.specimen_type == SpecimenPreparation.CONVENTIONAL:
            min_squamous = int(cellularity_cfg.get("min_squamous_cells_conventional", 8000))
            specimen_type_label = SPECIMEN_PREPARATION_LABELS[SpecimenPreparation.CONVENTIONAL]
        elif data.specimen_type == SpecimenPreparation.LIQUID_BASED:
            min_squamous = int(cellularity_cfg.get("min_squamous_cells_liquid_based", 5000))
            specimen_type_label = SPECIMEN_PREPARATION_LABELS[SpecimenPreparation.LIQUID_BASED]
        else:
            # Fallback seguro quando o tipo de preparo não é informado
            min_squamous = int(cellularity_cfg.get("min_squamous_cells", 5000))
            specimen_type_label = "Citopatologia Cervical"

        partial_obsc_threshold = float(obscuration_cfg.get("partial_obscuration_min_pct", 50.0))
        unsat_obsc_threshold = float(obscuration_cfg.get("unsatisfactory_obscuration_min_pct", 75.0))
        min_tz_cells = int(tz_cfg.get("min_cells", 10))
        reporting_age_endometrial = int(endometrial_cfg.get("reporting_age_min", 45))

        has_other_malignant = OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value in final_bethesda_categories
        is_epithelial_abnormal = any(cat not in ["NILM", OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value] for cat in final_bethesda_categories)
        has_atypia_or_malignancy = is_epithelial_abnormal or has_other_malignant

        adequacy_status = AdequacyStatus.SATISFACTORY
        adequacy_reasons: List[str] = []
        partial_obsc_note: Optional[str] = None
        revocation_applied = False
        revocation_qualifying_note: Optional[str] = None

        is_hypocellular = data.squamous_cellularity_count < min_squamous
        is_heavily_obscured = data.obscuration_percentage > unsat_obsc_threshold
        is_partially_obscured = (partial_obsc_threshold <= data.obscuration_percentage <= unsat_obsc_threshold)

        if has_atypia_or_malignancy:
            # Precedência da Atipia Epitelial / Malignidade: lesão revoga insatisfatoriedade (TBS 2014, Seção 5.3)
            adequacy_status = AdequacyStatus.SATISFACTORY
            if is_hypocellular or is_heavily_obscured:
                revocation_applied = True
                limiting_conditions = []
                if is_hypocellular:
                    limiting_conditions.append(
                        f"baixa celularidade escamosa ({data.squamous_cellularity_count} células, limiar mínimo de {min_squamous} para {specimen_type_label})"
                    )
                if is_heavily_obscured:
                    limiting_conditions.append(
                        f"obscurecimento acentuado ({data.obscuration_percentage}%, limiar > {unsat_obsc_threshold}%)"
                    )

                revocation_qualifying_note = (
                    f"Amostra satisfatória para avaliação devido à detecção de anormalidade/malignidade ({final_bethesda_categories}), "
                    f"superando condição limitante prévia: {'; '.join(limiting_conditions)} "
                    "(TBS 2014, Seção 2 e Seção 5.3)."
                )

                if is_heavily_obscured:
                    partial_obsc_note = (
                        f"Amostra com obscurecimento severo ({data.obscuration_percentage}%): avaliada "
                        "exclusivamente devido à presença de atipia epitelial ou neoplasia celular."
                    )

                rules_trace.append(
                    ActivatedRuleTrace(
                        rule_id="STAGE5_ADEQUACY_REVOKED_BY_ATYPIA",
                        stage=5,
                        rule_name="Precedência Crítica: Adequação Revogável por Anormalidade Epitelial / Neoplasia",
                        variable_name="adequacy_status",
                        measured_value=final_bethesda_categories,
                        operator="REVOKE",
                        threshold_value="Atipia Epitelial ou Neoplasia Presente",
                        target_level="SLIDE",
                        target_id=data.slide_id,
                        description=revocation_qualifying_note
                    )
                )
        else:
            if is_hypocellular:
                adequacy_status = AdequacyStatus.UNSATISFACTORY
                adequacy_reasons.append(
                    f"Celularidade escamosa insuficiente: detectadas aproximadamente {data.squamous_cellularity_count} "
                    f"células escamosas (mínimo normativo para {specimen_type_label}: {min_squamous} células)."
                )
                rules_trace.append(
                    ActivatedRuleTrace(
                        rule_id="STAGE5_UNSATISFACTORY_HYPOCELLULARITY",
                        stage=5,
                        rule_name=f"Amostra Insatisfatória por Baixa Celularidade ({specimen_type_label})",
                        variable_name="squamous_cellularity_count",
                        measured_value=data.squamous_cellularity_count,
                        operator="<",
                        threshold_value=min_squamous,
                        target_level="SLIDE",
                        target_id=data.slide_id,
                        description=(
                            f"Celularidade escamosa de {data.squamous_cellularity_count} inferior ao limiar "
                            f"de {min_squamous} células estipulado para {specimen_type_label} (TBS 2014, Seção 2)."
                        )
                    )
                )

            if is_heavily_obscured:
                adequacy_status = AdequacyStatus.UNSATISFACTORY
                adequacy_reasons.append(
                    f"Obscurecimento acentuado: {data.obscuration_percentage}% da amostra obscurecida "
                    f"por sangue, inflamação ou artefatos (limiar de insatisfatoriedade: > {unsat_obsc_threshold}%)."
                )
                rules_trace.append(
                    ActivatedRuleTrace(
                        rule_id="STAGE5_UNSATISFACTORY_OBSCURATION",
                        stage=5,
                        rule_name="Amostra Insatisfatória por Obscurecimento Acentuado",
                        variable_name="obscuration_percentage",
                        measured_value=data.obscuration_percentage,
                        operator=">",
                        threshold_value=unsat_obsc_threshold,
                        target_level="SLIDE",
                        target_id=data.slide_id,
                        description=f"Obscurecimento de {data.obscuration_percentage}% superior ao limiar de {unsat_obsc_threshold}%."
                    )
                )

        if is_partially_obscured and adequacy_status == AdequacyStatus.SATISFACTORY and not partial_obsc_note:
            partial_obsc_note = (
                f"Amostra satisfatória com obscurecimento parcial: aproximadamente {data.obscuration_percentage}% "
                "do campo está obscurecido por exsudato inflamatório, hemácias ou artefato de sobreposição."
            )

        # Zona de Transformação (JEC)
        tz_represented = data.transformation_zone_cells_count >= min_tz_cells
        if tz_represented:
            tz_note = (
                f"Componente da zona de transformação (endocervical/metaplásica) PRESENTE "
                f"(contagem: {data.transformation_zone_cells_count} células bem preservadas, limiar >= {min_tz_cells})."
            )
        else:
            tz_note = (
                f"Componente da zona de transformação (endocervical/metaplásica) AUSENTE ou escasso "
                f"(contagem: {data.transformation_zone_cells_count} células, limiar >= {min_tz_cells}). "
                "Nota: a ausência de células da ZT não torna o exame insatisfatório (Bethesda 2014)."
            )

        rules_trace.append(
            ActivatedRuleTrace(
                rule_id="STAGE5_TRANSFORMATION_ZONE_ASSESSMENT",
                stage=5,
                rule_name="Avaliação do Componente da Zona de Transformação (JEC)",
                variable_name="transformation_zone_cells_count",
                measured_value=data.transformation_zone_cells_count,
                operator=">=" if tz_represented else "<",
                threshold_value=min_tz_cells,
                target_level="SLIDE",
                target_id=data.slide_id,
                description=tz_note
            )
        )

        adequacy_block = AdequacyBlock(
            status=adequacy_status,
            reasons=adequacy_reasons,
            transformation_zone_represented=tz_represented,
            transformation_zone_note=tz_note,
            partial_obscuration_note=partial_obsc_note,
            revocation_applied=revocation_applied,
            revocation_qualifying_note=revocation_qualifying_note,
        )

        # ----------------------------------------------------------------------
        # REGRA NUMÉRICA DE CÉLULAS ENDOMETRIAIS EM MULHERES >= 45 ANOS (TBS 2014)
        # Com verificação de benignidade e contexto menstrual (Item 5 / Tabela 2 / Seção 4.1)
        # ----------------------------------------------------------------------
        has_endometrial_cells = data.has_endometrial_cells or (data.endometrial_cells_count > 0)
        is_endometrial_reported = False
        endometrial_finding_text: Optional[str] = None

        if (
            data.patient_age is not None and
            data.patient_age >= reporting_age_endometrial and
            has_endometrial_cells
        ):
            has_endometrial_atypia = (
                data.is_endometrial_cytologically_benign is False or
                GlandularBethesdaCategory.AGC_ENDOMETRIAL.value in final_bethesda_categories or
                GlandularBethesdaCategory.ADENOCARCINOMA_ENDOMETRIAL.value in final_bethesda_categories
            )

            # Se estiver em período menstrual e as células endometriais não forem atípicas,
            # a presença é fisiológica (Tabela 2, Seção 4.1): não dispara relato patológico nem altera categoria para OTHER
            if data.is_menstrual_phase is True and not has_endometrial_atypia:
                is_endometrial_reported = False
                endometrial_finding_text = None
                rules_trace.append(
                    ActivatedRuleTrace(
                        rule_id="R_ENDOMETRIAL_CELLS_MENSTRUAL_PHYSIOLOGICAL",
                        stage=5,
                        rule_name="Células Endometriais Benignas em Fase Menstrual (Achado Fisiológico)",
                        variable_name="patient_age, has_endometrial_cells, is_menstrual_phase",
                        measured_value={
                            "patient_age": data.patient_age,
                            "has_endometrial_cells": True,
                            "is_menstrual_phase": True,
                            "is_endometrial_cytologically_benign": data.is_endometrial_cytologically_benign,
                        },
                        operator="INFO",
                        threshold_value="Presença fisiológica durante período menstrual",
                        target_level="SLIDE",
                        target_id=data.slide_id,
                        description=(
                            f"Presença de células endometriais sem atipia em mulher com {data.patient_age} anos "
                            "durante fase menstrual ativa informada. Achado fisiológico (Tabela 2, Seção 4.1); "
                            "não altera a categorização geral para 'Outros'."
                        )
                    )
                )
            else:
                is_endometrial_reported = True
                if has_endometrial_atypia:
                    benign_qualifier = "atípicas / suspeitas"
                    benign_confirmed = False
                    endometrial_finding_text = (
                        f"Presença de células endometriais atípicas em mulher com {data.patient_age} anos ou mais "
                        "(classificadas como AGC de origem endometrial)"
                    )
                elif data.is_endometrial_cytologically_benign is True:
                    benign_qualifier = "citologicamente benignas"
                    benign_confirmed = True
                    menstrual_suffix = " (fora do período menstrual)" if data.is_menstrual_phase is False else ""
                    endometrial_finding_text = (
                        f"Células endometriais citologicamente benignas em mulher com {data.patient_age} anos ou mais{menstrual_suffix}"
                    )
                else:
                    # Não presume benignidade formal sem anotação explícita no contrato de entrada
                    benign_qualifier = "sem atipias óbvias descritas"
                    benign_confirmed = False
                    menstrual_suffix = " (fora do período menstrual)" if data.is_menstrual_phase is False else ""
                    endometrial_finding_text = (
                        f"Presença de células endometriais em mulher com {data.patient_age} anos ou mais "
                        f"(sem atipias morfológicas óbvias descritas na triagem){menstrual_suffix}"
                    )

                rules_trace.append(
                    ActivatedRuleTrace(
                        rule_id="R_ENDOMETRIAL_CELLS_GE_45",
                        stage=5,
                        rule_name="Regra Numérica Determinística: Células Endometriais em Mulheres ≥ 45 anos",
                        variable_name="patient_age, has_endometrial_cells, is_benign, is_menstrual_phase",
                        measured_value={
                            "patient_age": data.patient_age,
                            "has_endometrial_cells": True,
                            "endometrial_cells_count": data.endometrial_cells_count,
                            "is_benign_confirmed": benign_confirmed,
                            "is_menstrual_phase": data.is_menstrual_phase,
                        },
                        operator="AND",
                        threshold_value={"age_min": reporting_age_endometrial, "endometrial_cells_present": True},
                        target_level="SLIDE",
                        target_id=data.slide_id,
                        description=(
                            f"Presença de células endometriais ({benign_qualifier}) em mulher com "
                            f"{data.patient_age} anos (critério normativo: idade ≥ {reporting_age_endometrial} anos). "
                            "Relato mandatório no laudo conforme Bethesda 2014, Seção 7 / Apêndice A.4."
                        )
                    )
                )

        # ----------------------------------------------------------------------
        # CÉLULAS GLANDULARES PÓS-HISTERECTOMIA (Item 8.2 da Auditoria)
        # ----------------------------------------------------------------------
        post_hysterectomy_finding: Optional[str] = None
        if data.patient_is_post_hysterectomy and data.has_post_hysterectomy_benign_glandular_cells:
            post_hysterectomy_finding = "Presença de células glandulares benignas pós-histerectomia"
            rules_trace.append(
                ActivatedRuleTrace(
                    rule_id="R_POST_HYSTERECTOMY_GLANDULAR_CELLS",
                    stage=5,
                    rule_name="Qualificador Obrigatório: Células Glandulares Pós-Histerectomia",
                    variable_name="patient_is_post_hysterectomy, has_post_hysterectomy_benign_glandular_cells",
                    measured_value={"is_post_hysterectomy": True, "glandular_cells": True},
                    operator="WARN",
                    threshold_value="Histerectomia prévia com células glandulares",
                    target_level="SLIDE",
                    target_id=data.slide_id,
                    description=(
                        "Presença de células glandulares benignas em paciente pós-histerectomia. "
                        "Relato obrigatório como achado qualificador independente conforme Bethesda 2014, Seção 7."
                    )
                )
            )

        # ----------------------------------------------------------------------
        # CATEGORIZAÇÃO GERAL DE ALTO NÍVEL (BLOCO 3)
        # ----------------------------------------------------------------------
        # CORREÇÃO MÉDICO-LEGAL: Amostras insatisfatórias não possuem categorização geral
        if adequacy_status in [AdequacyStatus.UNSATISFACTORY, AdequacyStatus.REJECTED]:
            general_category: Optional[GeneralCategorization] = None
        elif is_epithelial_abnormal:
            general_category = GeneralCategorization.EPITHELIAL_ABNORMALITY
        elif has_other_malignant or is_endometrial_reported:
            general_category = GeneralCategorization.OTHER
        else:
            general_category = GeneralCategorization.NEGATIVE

        effective_reactive_changes = list(data.reactive_changes)
        if self._is_slide_atrophic(data) and not any(
            any(term in r.lower() for term in ("atrofia", "atrófico", "atrofico", "atrófica", "atrofica", "atrophic"))
            for r in effective_reactive_changes
        ):
            effective_reactive_changes.append("Atrofia")

        educational_block = EducationalNotesBlock(
            organisms_detected=list(data.detected_organisms),
            reactive_changes=effective_reactive_changes,
            differential_diagnosis_warnings=differential_warnings,
        )

        return (
            adequacy_block,
            educational_block,
            general_category,
            specimen_type_label,
            endometrial_finding_text,
            post_hysterectomy_finding
        )

    # ==========================================================================
    # ESTÁGIO 6: FORMATAÇÃO CANÔNICA, MAPEAMENTO INCA E DESACOPLAMENTO DA CONDUTA
    # ==========================================================================

    def _stage_6_canonical_packaging(
        self,
        data: SlideInputData,
        specimen_type_label: str,
        adequacy_block: AdequacyBlock,
        general_category: Optional[GeneralCategorization],
        bethesda_categories: List[str],
        squamous_findings: List[str],
        glandular_findings: List[str],
        other_malignant_findings: Optional[List[str]],
        endometrial_finding_text: Optional[str],
        post_hysterectomy_finding: Optional[str],
        educational_block: EducationalNotesBlock,
        calibration_summary: Optional[InternalCalibrationSummary],
        rules_trace: List[ActivatedRuleTrace]
    ) -> BethesdaDiagnosticReport:
        """
        Consolida os blocos canônicos obrigatórios do Sistema Bethesda:
          - Bloco 1: Tipo real de espécime avaliado (Citologia Convencional vs. CML).
          - Bloco 2: Adequabilidade e motivos de insatisfatoriedade (com nota de revogação por atipia, se aplicável).
          - Bloco 3: Categorização Geral (None se insatisfatória, Outros se endometrial >= 45 anos ou neoplasia não-epitelial).
          - Bloco 4: Interpretação/Resultado incorporando microrganismos e achados reativos em todas as categorias.
          - Bloco 5: Testes auxiliares externos e declaração de revisão automatizada do motor.
          - Bloco 6: Notas educacionais e alertas de diagnóstico diferencial.
        """
        now_str = datetime.datetime.now().isoformat()

        if adequacy_block.status in [AdequacyStatus.UNSATISFACTORY, AdequacyStatus.REJECTED]:
            inca_list = [f"{adequacy_block.status.value}: {'; '.join(adequacy_block.reasons)}"]
            narrative = (
                f"Amostra {adequacy_block.status.value.lower()}. "
                f"Motivo(s): {'; '.join(adequacy_block.reasons)}"
            )
            interpretation_categories: List[str] = []
            interpretation_squamous: List[str] = []
            interpretation_glandular: List[str] = []
            interpretation_other_malignant: List[str] = []
            interpretation_organisms: List[str] = []
            interpretation_reactive: List[str] = []
        else:
            interpretation_categories = list(bethesda_categories)
            interpretation_squamous = list(squamous_findings)
            interpretation_glandular = list(glandular_findings)
            interpretation_other_malignant = list(other_malignant_findings or [])
            if data.has_other_malignant_neoplasms and data.other_malignant_neoplasms_details and data.other_malignant_neoplasms_details.strip():
                generic_other = OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value
                other_detail_str = f"{generic_other}: {data.other_malignant_neoplasms_details.strip()}"
                interpretation_other_malignant = [
                    item for item in interpretation_other_malignant if item != generic_other
                ]
                if other_detail_str not in interpretation_other_malignant:
                    interpretation_other_malignant.append(other_detail_str)
            interpretation_organisms = list(data.detected_organisms)
            interpretation_reactive = list(data.reactive_changes)
            if self._is_slide_atrophic(data) and not any(
                any(term in r.lower() for term in ("atrofia", "atrófico", "atrofico", "atrófica", "atrofica", "atrophic"))
                for r in interpretation_reactive
            ):
                interpretation_reactive.append("Atrofia")

            # Mapeamento oficial para a Nomenclatura Brasileira do INCA (Tabela 10)
            inca_list = map_bethesda_list_to_inca(interpretation_categories)
            if data.has_other_malignant_neoplasms and data.other_malignant_neoplasms_details and data.other_malignant_neoplasms_details.strip():
                generic_other = OtherMalignantBethesdaCategory.OTHER_MALIGNANT_NEOPLASMS.value
                other_detail_inca = f"{generic_other}: {data.other_malignant_neoplasms_details.strip()}"
                if generic_other in inca_list:
                    idx = inca_list.index(generic_other)
                    inca_list[idx] = other_detail_inca
                elif other_detail_inca not in inca_list:
                    inca_list.append(other_detail_inca)

            # Incorpora microrganismos e alterações reativas no mapeamento INCA e na narrativa
            # em QUALQUER contexto (NILM ou Anormalidade Epitelial) - Item 8 da Auditoria
            for org in interpretation_organisms:
                inca_org = ORGANISMS_INCA_MAP.get(org, f"Microrganismo: {org}")
                if inca_org not in inca_list:
                    inca_list.append(inca_org)
            for rc in interpretation_reactive:
                inca_rc = REACTIVE_CHANGES_INCA_MAP.get(rc, f"Alteração reativa: {rc}")
                if inca_rc not in inca_list:
                    inca_list.append(inca_rc)

            # Incorpora nota de células endometriais >= 45 anos na Nomenclatura Brasileira
            if endometrial_finding_text and data.patient_age is not None:
                has_endometrial_atypia_cat = (
                    data.is_endometrial_cytologically_benign is False
                    or GlandularBethesdaCategory.AGC_ENDOMETRIAL.value in interpretation_categories
                    or GlandularBethesdaCategory.ADENOCARCINOMA_ENDOMETRIAL.value in interpretation_categories
                )
                effective_endo_benign: Optional[bool] = (
                    False if has_endometrial_atypia_cat else data.is_endometrial_cytologically_benign
                )
                endometrial_inca = format_endometrial_cell_note_inca(
                    data.patient_age,
                    is_benign=effective_endo_benign,
                )
                if endometrial_inca not in inca_list:
                    inca_list.append(endometrial_inca)

            # Incorpora achado de células glandulares pós-histerectomia
            if post_hysterectomy_finding:
                if post_hysterectomy_finding not in inca_list:
                    inca_list.append(post_hysterectomy_finding)

            # Construção da narrativa clínica completa do Bloco 4
            is_nilm = (interpretation_categories == ["NILM"])
            if is_nilm:
                narrative_parts = ["Negativo para lesão intraepitelial ou malignidade (NILM)"]
                if interpretation_reactive:
                    narrative_parts.append(
                        f"com alterações celulares reativas associadas a: {', '.join(interpretation_reactive)}"
                    )
                if interpretation_organisms:
                    narrative_parts.append(
                        f"com presença de microrganismos: {', '.join(interpretation_organisms)}"
                    )
                if endometrial_finding_text:
                    narrative_parts.append(
                        f"observando-se {endometrial_finding_text.lower()}"
                    )
                if post_hysterectomy_finding:
                    narrative_parts.append(
                        f"observando-se {post_hysterectomy_finding.lower()}"
                    )
                narrative = "; ".join(narrative_parts) + "."
            else:
                cat_desc = ", ".join(interpretation_categories)
                narrative_parts = [f"Laudo Citopatológico Estruturado: Categoria(s) Bethesda: {cat_desc}"]
                if data.has_other_malignant_neoplasms and data.other_malignant_neoplasms_details:
                    narrative_parts.append(
                        f"Outras neoplasias malignas: {data.other_malignant_neoplasms_details.strip()}"
                    )
                if interpretation_reactive:
                    narrative_parts.append(f"com alterações reativas concomitantes: {', '.join(interpretation_reactive)}")
                if interpretation_organisms:
                    narrative_parts.append(f"com presença de microrganismos: {', '.join(interpretation_organisms)}")
                if endometrial_finding_text:
                    narrative_parts.append(f"Nota: {endometrial_finding_text}")
                if post_hysterectomy_finding:
                    narrative_parts.append(f"Nota: {post_hysterectomy_finding}")
                narrative_parts.append(f"Correspondência Nomenclatura Brasileira (INCA): {'; '.join(inca_list)}")
                narrative = ". ".join(narrative_parts) + "."

        rules_trace.append(
            ActivatedRuleTrace(
                rule_id="STAGE6_INCA_MAPPING",
                stage=6,
                rule_name="Mapeamento para Nomenclatura Brasileira (INCA)",
                variable_name="bethesda_categories",
                measured_value=interpretation_categories,
                operator="MAP",
                threshold_value="INCA 2012 / Tabela 10",
                target_level="SLIDE",
                target_id=data.slide_id,
                description=f"Categorias e qualificadores traduzidos para o padrão brasileiro: {inca_list}."
            )
        )

        interpretation_block = InterpretationBlock(
            bethesda_categories=interpretation_categories,
            squamous_findings=interpretation_squamous,
            glandular_findings=interpretation_glandular,
            other_malignant_findings=interpretation_other_malignant,
            organisms_detected=interpretation_organisms,
            reactive_changes=interpretation_reactive,
            endometrial_cells_finding=endometrial_finding_text,
            post_hysterectomy_glandular_finding=post_hysterectomy_finding,
            inca_classification=inca_list,
            summary_narrative=narrative,
        )

        ancillary_and_review = AncillaryReviewBlock(
            ancillary_tests=data.ancillary_tests,
            automated_review=(
                "Exame triado por Sistema de IA Híbrido Confiável (XAI - Grupo 1 / Grupo 2). "
                "Classificação morfológica enquadrada pelo Motor de Regras Determinístico Bethesda v"
                f"{self.engine_version} com calibração interna intra-lâmina."
            )
        )

        audit_log = AuditLog(
            slide_id=data.slide_id,
            calibration=calibration_summary,
            rules_fired_count=len(rules_trace),
            rules_fired=rules_trace,
            execution_timestamp=now_str,
            engine_version=self.engine_version,
        )

        report = BethesdaDiagnosticReport(
            slide_id=data.slide_id,
            specimen_type=specimen_type_label,
            adequacy=adequacy_block,
            general_categorization=general_category,
            interpretation=interpretation_block,
            ancillary_testing_and_automated_review=ancillary_and_review,
            educational_notes=educational_block,
            audit_log=audit_log,
        )

        return report
