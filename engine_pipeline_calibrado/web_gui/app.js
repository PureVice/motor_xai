/**
 * XAI BETHESDA ENGINE - INTERFACE GRÁFICA INTERATIVA
 * Aplicação cliente para ingestão de morfometria, drag & drop,
 * editor JSON e visualização explicável do laudo canônico Bethesda (TBS 2014 / INCA).
 */

document.addEventListener("DOMContentLoaded", () => {
  // Estado da aplicação
  let presetsCache = {};
  let currentReport = null;
  let currentInputData = null;

  // Elementos do DOM - Cabeçalho e Presets
  const engineVersionBadge = document.getElementById("engine-version-badge");
  const serverStatusText = document.getElementById("server-status-text");
  const btnQuickEvaluate = document.getElementById("btn-quick-evaluate");
  const presetsContainer = document.getElementById("presets-container");

  // Elementos do DOM - Entrada JSON e Dropzone
  const jsonEditor = document.getElementById("json-editor");
  const jsonStats = document.getElementById("json-stats");
  const jsonValidationStatus = document.getElementById("json-validation-status");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const btnFormatJson = document.getElementById("btn-format-json");
  const btnClearJson = document.getElementById("btn-clear-json");
  const btnSubmit = document.getElementById("btn-submit");

  // Elementos do DOM - Seções de Saída
  const outputEmptyState = document.getElementById("output-empty-state");
  const outputLoadingState = document.getElementById("output-loading-state");
  const outputContent = document.getElementById("output-content");

  // Banner Diagnóstico
  const reportSlideId = document.getElementById("report-slide-id");
  const reportAdequacyBadge = document.getElementById("report-adequacy-badge");
  const reportBethesdaCategories = document.getElementById("report-bethesda-categories");
  const reportIncaList = document.getElementById("report-inca-list");
  const revocationAlert = document.getElementById("revocation-alert");

  // Métricas de Calibração
  const valAref = document.getElementById("val-aref");
  const infoAref = document.getElementById("info-aref");
  const valOdref = document.getElementById("val-odref");
  const infoOdref = document.getElementById("info-odref");
  const valEref = document.getElementById("val-eref");
  const infoEref = document.getElementById("info-eref");
  const valCellularity = document.getElementById("val-cellularity");
  const cellularityProgressBar = document.getElementById("cellularity-progress-bar");
  const infoCellularity = document.getElementById("info-cellularity");
  const valObscuration = document.getElementById("val-obscuration");
  const infoObscuration = document.getElementById("info-obscuration");
  const valJec = document.getElementById("val-jec");
  const infoJec = document.getElementById("info-jec");

  // Os 6 Blocos Canônicos
  const blockSpecimenType = document.getElementById("block-specimen-type");
  const blockAdequacyText = document.getElementById("block-adequacy-text");
  const blockAdequacySubnotes = document.getElementById("block-adequacy-subnotes");
  const blockGeneralCat = document.getElementById("block-general-cat");
  const blockInterpretationSummary = document.getElementById("block-interpretation-summary");
  const blockLineageDetails = document.getElementById("block-lineage-details");
  const blockAutomatedReview = document.getElementById("block-automated-review");
  const blockQualifiersContent = document.getElementById("block-qualifiers-content");

  // Tabelas de Células e Aglomerados
  const tabCells = document.getElementById("tab-cells");
  const tabClusters = document.getElementById("tab-clusters");
  const countCells = document.getElementById("count-cells");
  const countClusters = document.getElementById("count-clusters");
  const tableCellsWrapper = document.getElementById("table-cells-wrapper");
  const tableClustersWrapper = document.getElementById("table-clusters-wrapper");
  const cellsTableBody = document.getElementById("cells-table-body");
  const clustersTableBody = document.getElementById("clusters-table-body");

  // Timeline de Auditoria XAI
  const rulesCountBadge = document.getElementById("rules-count-badge");
  const auditTimeline = document.getElementById("audit-timeline");

  // Ações de Exportação
  const btnDownloadJson = document.getElementById("btn-download-json");
  const btnCopySummary = document.getElementById("btn-copy-summary");
  const btnPrint = document.getElementById("btn-print");

  // ============================================================================
  // INICIALIZAÇÃO E CARREGAMENTO DE PRESETS
  // ============================================================================
  async function loadPresets() {
    try {
      serverStatusText.textContent = "Carregando presets...";
      const res = await fetch("/api/presets");
      if (res.ok) {
        presetsCache = await res.json();
        serverStatusText.textContent = "Motor Conectado e Operacional";
        // Carrega o primeiro preset por padrão no editor
        if (presetsCache["mock_complete"]) {
          setEditorValue(presetsCache["mock_complete"]);
        }
      } else {
        serverStatusText.textContent = "Servidor Offline (Presets locais indisponíveis)";
      }
    } catch (err) {
      console.warn("Erro ao buscar presets da API:", err);
      serverStatusText.textContent = "Modo Local / Servidor Desconectado";
    }
  }

  // ============================================================================
  // DRAG & DROP E UPLOAD DE ARQUIVO
  // ============================================================================
  ["dragenter", "dragover", "dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, preventDefaults, false);
    document.body.addEventListener(eventName, preventDefaults, false);
  });

  function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
  }

  ["dragenter", "dragover"].forEach((eventName) => {
    dropzone.addEventListener(eventName, () => dropzone.classList.add("dragover"), false);
  });

  ["dragleave", "drop"].forEach((eventName) => {
    dropzone.addEventListener(eventName, () => dropzone.classList.remove("dragover"), false);
  });

  dropzone.addEventListener("drop", (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files && files.length > 0) {
      handleFile(files[0]);
    }
  });

  dropzone.addEventListener("click", () => {
    fileInput.click();
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFile(e.target.files[0]);
    }
  });

  function handleFile(file) {
    if (!file.name.endsWith(".json") && file.type !== "application/json") {
      alert("Por favor, selecione um arquivo no formato JSON (.json).");
      return;
    }

    const reader = new FileReader();
    reader.onload = (event) => {
      try {
        const text = event.target.result;
        const parsed = JSON.parse(text);
        setEditorValue(parsed);
        // Avalia automaticamente ao soltar o arquivo para agilidade do patologista
        evaluateCurrentPayload();
      } catch (err) {
        alert("Erro ao ler o arquivo JSON: Sintaxe inválida.\n" + err.message);
      }
    };
    reader.readAsText(file);
  }

  // ============================================================================
  // EDITOR JSON E VALIDAÇÃO EM TEMPO REAL
  // ============================================================================
  function setEditorValue(obj) {
    jsonEditor.value = JSON.stringify(obj, null, 2);
    validateAndCountJson();
  }

  function validateAndCountJson() {
    const text = jsonEditor.value.trim();
    jsonStats.textContent = `${text.length.toLocaleString()} caracteres | ${text ? text.split("\n").length : 0} linhas`;

    if (!text) {
      jsonValidationStatus.textContent = "Editor Vazio";
      jsonValidationStatus.className = "json-valid";
      return null;
    }

    try {
      const parsed = JSON.parse(text);
      let summary = "JSON Válido";
      if (parsed.cells && Array.isArray(parsed.cells)) {
        summary += ` (${parsed.cells.length} células`;
        if (parsed.clusters && Array.isArray(parsed.clusters)) {
          summary += `, ${parsed.clusters.length} aglomerados`;
        }
        summary += ")";
      }
      jsonValidationStatus.textContent = summary;
      jsonValidationStatus.className = "json-valid";
      return parsed;
    } catch (err) {
      jsonValidationStatus.textContent = "JSON Inválido (Erro de Sintaxe)";
      jsonValidationStatus.className = "json-invalid";
      return null;
    }
  }

  jsonEditor.addEventListener("input", validateAndCountJson);

  btnFormatJson.addEventListener("click", () => {
    const text = jsonEditor.value.trim();
    if (!text) return;
    try {
      const parsed = JSON.parse(text);
      jsonEditor.value = JSON.stringify(parsed, null, 2);
      validateAndCountJson();
    } catch (err) {
      alert("Não foi possível formatar: O JSON contém erros de sintaxe.\n" + err.message);
    }
  });

  btnClearJson.addEventListener("click", () => {
    if (confirm("Deseja realmente limpar o editor de morfometria?")) {
      jsonEditor.value = "";
      validateAndCountJson();
    }
  });

  // Atalhos de teclado (Ctrl + Enter ou Cmd + Enter para avaliar)
  window.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      evaluateCurrentPayload();
    }
  });

  // Botões de execução
  btnSubmit.addEventListener("click", evaluateCurrentPayload);
  btnQuickEvaluate.addEventListener("click", evaluateCurrentPayload);

  // Chips de Presets
  presetsContainer.addEventListener("click", (e) => {
    const btn = e.target.closest(".chip-preset");
    if (!btn) return;
    const presetKey = btn.getAttribute("data-preset");
    if (presetsCache[presetKey]) {
      setEditorValue(presetsCache[presetKey]);
      evaluateCurrentPayload();
    } else {
      alert(`Preset '${presetKey}' não encontrado ou servidor offline.`);
    }
  });

  // Alternância de Abas da Tabela (Células vs Aglomerados)
  tabCells.addEventListener("click", () => {
    tabCells.classList.add("active");
    tabClusters.classList.remove("active");
    tableCellsWrapper.style.display = "block";
    tableClustersWrapper.style.display = "none";
  });

  tabClusters.addEventListener("click", () => {
    tabClusters.classList.add("active");
    tabCells.classList.remove("active");
    tableCellsWrapper.style.display = "none";
    tableClustersWrapper.style.display = "block";
  });

  // ============================================================================
  // FLUXO DE AVALIAÇÃO DETERMINÍSTICA (CHAMADA À API)
  // ============================================================================
  async function evaluateCurrentPayload() {
    const parsedData = validateAndCountJson();
    if (!parsedData) {
      alert("Por favor, insira um JSON válido de morfometria celular antes de avaliar.");
      return;
    }

    currentInputData = parsedData;

    // Alterna visual para estado de carregamento
    outputEmptyState.style.display = "none";
    outputLoadingState.style.display = "flex";
    outputContent.style.display = "none";
    btnSubmit.disabled = true;
    btnQuickEvaluate.disabled = true;

    try {
      const response = await fetch("/api/evaluate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(parsedData)
      });

      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.message || `Erro no servidor (Status HTTP: ${response.status})`);
      }

      const report = await response.json();
      currentReport = report;

      // Renderiza os componentes na interface
      renderDiagnosticReport(report, parsedData);

      // Exibe container de resultado
      outputLoadingState.style.display = "none";
      outputContent.style.display = "block";
    } catch (err) {
      outputLoadingState.style.display = "none";
      outputEmptyState.style.display = "flex";
      alert("Erro ao executar avaliação do motor de regras determinístico:\n\n" + err.message);
    } finally {
      btnSubmit.disabled = false;
      btnQuickEvaluate.disabled = false;
    }
  }

  // ============================================================================
  // RENDERIZAÇÃO DO LAUDO E COMPONENTES VISUAIS
  // ============================================================================
  function renderDiagnosticReport(report, inputData) {
    // Versão dinâmica do motor
    if (engineVersionBadge && report.audit_log?.engine_version) {
      engineVersionBadge.textContent = `v${report.audit_log.engine_version}`;
    }

    // 1. Banner Principal
    reportSlideId.textContent = report.slide_id || "WSI_SEM_ID";

    const isSatisfactory = report.adequacy.status.toUpperCase().includes("SATISFATÓRIA") && 
                           !report.adequacy.status.toUpperCase().includes("INSATISFATÓRIA");

    reportAdequacyBadge.textContent = report.adequacy.status;
    reportAdequacyBadge.className = `badge badge-lg ${isSatisfactory ? "badge-satisfactory" : "badge-unsatisfactory"}`;

    // Badges Bethesda
    reportBethesdaCategories.innerHTML = "";
    const bethesdaCategories = report.interpretation.bethesda_categories || [];
    if (bethesdaCategories.length === 0) {
      if (!isSatisfactory) {
        reportBethesdaCategories.innerHTML = `<span class="badge badge-unsatisfactory">Interpretação Não Aplicável / Bloqueada</span>`;
      } else {
        reportBethesdaCategories.innerHTML = `<span class="badge badge-nilm">NILM (Sem Atipias Epiteliais)</span>`;
      }
    } else {
      bethesdaCategories.forEach((cat) => {
        const badge = document.createElement("span");
        badge.className = `badge ${getBadgeClassForBethesda(cat)}`;
        badge.textContent = cat;
        reportBethesdaCategories.appendChild(badge);
      });
    }

    // Lista INCA
    reportIncaList.innerHTML = "";
    const incaItems = report.interpretation.inca_classification || [];
    if (incaItems.length === 0) {
      reportIncaList.innerHTML = "<li>Sem achados atípicos no enquadramento INCA.</li>";
    } else {
      incaItems.forEach((incaDesc) => {
        const li = document.createElement("li");
        li.textContent = incaDesc;
        reportIncaList.appendChild(li);
      });
    }

    // Alerta de Revogação de Insatisfatoriedade (Precedência Crítica)
    if (report.adequacy.revocation_applied) {
      revocationAlert.style.display = "flex";
    } else {
      revocationAlert.style.display = "none";
    }

    // 2. Dashboard de Calibração e Qualidade da Amostra
    const hasCalibration = Boolean(report.audit_log?.calibration);
    const calib = report.audit_log?.calibration || {};
    const calibUnit = calib.calibration_unit === "px2" ? "px²" : "µm²";
    if (hasCalibration) {
      valAref.innerHTML = `${Number(calib.median_nuclear_area_um2 ?? 35.0).toFixed(1)} <span class="metric-unit">${escapeHtml(calibUnit)}</span>`;
      infoAref.textContent = calib.is_fallback_used
        ? `Calibração teórica (Fallback ${calibUnit})`
        : `${calib.reference_cells_count ?? 0} células referência`;
      valOdref.innerHTML = `${Number(calib.median_optical_density ?? 1.0).toFixed(2)} <span class="metric-unit">OD</span>`;
      valEref.innerHTML = `${Number(calib.median_chromatin_entropy ?? 2.45).toFixed(2)} <span class="metric-unit">GLCM</span>`;
    } else {
      valAref.innerHTML = `— <span class="metric-unit">${escapeHtml(calibUnit)}</span>`;
      infoAref.textContent = "Calibração não executada (amostra rejeitada)";
      valOdref.innerHTML = `— <span class="metric-unit">OD</span>`;
      valEref.innerHTML = `— <span class="metric-unit">GLCM</span>`;
    }

    // Celularidade (8.000 para Convencional / CPS; 5.000 para Meio Líquido / fallback)
    const specimenTypeStr = String(report.specimen_type || "");
    const minCellularity = specimenTypeStr.toLowerCase().includes("convencional") ? 8000 : 5000;
    const minCellularityLabel = minCellularity.toLocaleString("pt-BR");
    const cellularity = Number(inputData.squamous_cellularity_count ?? 0);
    valCellularity.textContent = cellularity.toLocaleString("pt-BR");
    const cellPercent = Math.min(100, Math.round((cellularity / minCellularity) * 100));
    cellularityProgressBar.style.width = `${cellPercent}%`;
    cellularityProgressBar.className = `progress-bar ${cellularity >= minCellularity ? "progress-green" : "progress-amber"}`;
    infoCellularity.textContent = cellularity >= minCellularity
      ? `Adequada (≥ ${minCellularityLabel} células)`
      : `Abaixo do limiar normativo (< ${minCellularityLabel})`;

    // Obscurecimento
    const obscuration = inputData.obscuration_percentage || 0;
    valObscuration.innerHTML = `${obscuration.toFixed(1)} <span class="metric-unit">%</span>`;
    if (obscuration > 75.0) {
      infoObscuration.textContent = "Obscurecimento Crítico (> 75%)";
      infoObscuration.style.color = "var(--color-rose)";
    } else if (obscuration >= 50.0) {
      infoObscuration.textContent = "Obscurecimento Parcial (50% a 75%)";
      infoObscuration.style.color = "var(--color-amber)";
    } else {
      infoObscuration.textContent = "Normal / Ótimo (< 50%)";
      infoObscuration.style.color = "var(--color-emerald)";
    }

    // Zona de Transformação (JEC)
    const jecCount = inputData.transformation_zone_cells_count || 0;
    valJec.innerHTML = `${jecCount} <span class="metric-unit">células</span>`;
    infoJec.textContent = jecCount >= 10 ? "Presente (≥ 10 células)" : "Ausente / Não identificada (< 10)";
    infoJec.style.color = jecCount >= 10 ? "var(--color-emerald)" : "var(--color-muted)";

    // 3. Os 6 Blocos Canônicos do Bethesda
    blockSpecimenType.textContent = report.specimen_type || "Citopatologia Cervical";
    blockAdequacyText.textContent = report.adequacy.status;
    
    // Sub-notas de Adequabilidade
    blockAdequacySubnotes.innerHTML = "";
    if (report.adequacy.transformation_zone_note) {
      const p = document.createElement("p");
      p.className = "subnote";
      p.textContent = "• " + report.adequacy.transformation_zone_note;
      blockAdequacySubnotes.appendChild(p);
    }
    if (report.adequacy.partial_obscuration_note) {
      const p = document.createElement("p");
      p.className = "subnote text-amber";
      p.textContent = "• " + report.adequacy.partial_obscuration_note;
      blockAdequacySubnotes.appendChild(p);
    }
    if (report.adequacy.reasons && report.adequacy.reasons.length > 0) {
      report.adequacy.reasons.forEach((r) => {
        const p = document.createElement("p");
        p.className = "subnote text-rose";
        p.textContent = "• Motivo insatisfatório: " + r;
        blockAdequacySubnotes.appendChild(p);
      });
    }

    blockGeneralCat.textContent = report.general_categorization || "Não aplicável / Não categorizada (amostra insatisfatória ou rejeitada)";
    blockInterpretationSummary.textContent = report.interpretation.summary_narrative || "NILM";

    // Detalhes de Linhagem
    blockLineageDetails.innerHTML = "";
    if (report.interpretation.squamous_findings?.length > 0) {
      const div = document.createElement("div");
      div.className = "lineage-group";
      div.innerHTML = `<strong>Linhagem Escamosa:</strong> ${escapeHtml(report.interpretation.squamous_findings.join(", "))}`;
      blockLineageDetails.appendChild(div);
    }
    if (report.interpretation.glandular_findings?.length > 0) {
      const div = document.createElement("div");
      div.className = "lineage-group";
      div.innerHTML = `<strong>Linhagem Glandular:</strong> ${escapeHtml(report.interpretation.glandular_findings.join(", "))}`;
      blockLineageDetails.appendChild(div);
    }
    if (report.interpretation.other_malignant_findings?.length > 0) {
      const div = document.createElement("div");
      div.className = "lineage-group text-rose";
      div.innerHTML = `<strong>Outras Neoplasias Malignas:</strong> ${escapeHtml(report.interpretation.other_malignant_findings.join(", "))}`;
      blockLineageDetails.appendChild(div);
    }
    if (report.interpretation.endometrial_cells_finding) {
      const div = document.createElement("div");
      div.className = "lineage-group text-amber";
      div.innerHTML = `<strong>Achado Endometrial (≥ 45 anos):</strong> ${escapeHtml(report.interpretation.endometrial_cells_finding)}`;
      blockLineageDetails.appendChild(div);
    }
    if (report.interpretation.post_hysterectomy_glandular_finding) {
      const div = document.createElement("div");
      div.className = "lineage-group";
      div.innerHTML = `<strong>Células Glandulares Pós-Histerectomia:</strong> ${escapeHtml(report.interpretation.post_hysterectomy_glandular_finding)}`;
      blockLineageDetails.appendChild(div);
    }

    blockAutomatedReview.textContent = report.ancillary_testing_and_automated_review?.automated_review || 
      "Exame triado por Sistema de IA Híbrido Confiável (XAI).";

    // Notas Educacionais e Qualificadores (Bloco 6)
    blockQualifiersContent.innerHTML = "";
    const organisms = report.educational_notes?.organisms_detected || [];
    const reactives = report.educational_notes?.reactive_changes || [];
    const warnings = report.educational_notes?.differential_diagnosis_warnings || [];

    if (organisms.length === 0 && reactives.length === 0 && warnings.length === 0) {
      blockQualifiersContent.innerHTML = "<p>Nenhum microrganismo ou alteração reativa detectada.</p>";
    } else {
      if (organisms.length > 0) {
        const p = document.createElement("p");
        p.innerHTML = `<strong>Microrganismos Identificados:</strong> ${escapeHtml(organisms.join(", "))}`;
        blockQualifiersContent.appendChild(p);
      }
      if (reactives.length > 0) {
        const p = document.createElement("p");
        p.innerHTML = `<strong>Alterações Reativas / Reparativas:</strong> ${escapeHtml(reactives.join(", "))}`;
        blockQualifiersContent.appendChild(p);
      }
      if (warnings.length > 0) {
        const p = document.createElement("p");
        p.className = "text-rose";
        p.innerHTML = `<strong>Alertas de Diagnóstico Diferencial:</strong> ${escapeHtml(warnings.join("; "))}`;
        blockQualifiersContent.appendChild(p);
      }
    }

    // 4. Tabelas de Instâncias Celulares e Aglomerados
    renderInstancesTables(inputData, calib);

    // 5. Rastro de Auditoria XAI (Timeline)
    renderAuditTimeline(report.audit_log?.rules_fired || []);
  }

  // ============================================================================
  // TABELA DE INSTÂNCIAS (M1-M8 e P1-P10)
  // ============================================================================
  function renderInstancesTables(inputData, calib) {
    const cells = inputData.cells || [];
    const clusters = inputData.clusters || [];

    countCells.textContent = cells.length;
    countClusters.textContent = clusters.length;

    const A_ref = calib.median_nuclear_area_um2 || 35.0;
    const OD_ref = calib.median_optical_density || 1.0;
    const E_ref = calib.median_chromatin_entropy || 2.45;

    // Popula Células
    cellsTableBody.innerHTML = "";
    if (cells.length === 0) {
      cellsTableBody.innerHTML = `<tr><td colspan="11" class="text-center">Nenhuma célula segmentada no payload.</td></tr>`;
    } else {
      cells.forEach((cell) => {
        const tr = document.createElement("tr");

        const m1 = Number(cell.area_nuclear ?? 0);
        const d1 = Number(cell.ratio_area_normalized ?? (A_ref > 0 ? m1 / A_ref : 0));
        const m2 = Number(cell.solidity ?? 0.95);
        const m6 = Number(cell.num_nuclei ?? 1);

        // Núcleos órfãos (nc_ratio === null && !cell.area_cell) não possuem citoplasma
        let d2 = null;
        if (cell.nc_ratio !== null && cell.nc_ratio !== undefined) {
          d2 = Number(cell.nc_ratio);
        } else if (cell.area_cell) {
          const ac = Number(cell.area_cell);
          const rawNc = (m1 * m6) / ac;
          d2 = rawNc <= 1.0 ? rawNc : (m1 / ac);
        } else if (cell.area_cytoplasmic !== null && cell.area_cytoplasmic !== undefined) {
          const ac = m1 + Number(cell.area_cytoplasmic);
          if (ac > 0) {
            const rawNc = (m1 * m6) / ac;
            d2 = rawNc <= 1.0 ? rawNc : (m1 / ac);
          }
        }

        const d4 = Number(cell.irregularity_contour ?? Math.max(0, 1 - m2));
        const d3 = Number(cell.ratio_od_normalized ?? ((cell.optical_density_mean ?? 1.0) / OD_ref));
        const d5 = Number(cell.ratio_entropy_normalized ?? ((cell.chromatin_entropy ?? 2.45) / E_ref));
        const d7 = Boolean(cell.has_perinuclear_halo);

        // Destaque visual caso apresente critérios de alto grau ou atipia
        const isAtypical = d1 >= 2.5 || (d2 !== null && d2 >= 0.5) || d4 >= 0.12;
        const ncText = d2 === null ? "—" : `${(d2 * 100).toFixed(1)}%`;
        const ncClass = d2 !== null && d2 >= 0.5 ? "text-rose bold-text" : (d2 === null ? "text-muted" : "");

        tr.innerHTML = `
          <td class="font-mono ${isAtypical ? 'highlight-cell' : ''}">${escapeHtml(cell.instance_id || "cell")}</td>
          <td class="font-mono text-muted">${escapeHtml(cell.patch_id || "-")}</td>
          <td>${m1.toFixed(1)}</td>
          <td class="${d1 >= 2.5 ? 'text-amber bold-text' : ''}">${d1.toFixed(2)}x</td>
          <td class="${ncClass}">${ncText}</td>
          <td>${m2.toFixed(3)}</td>
          <td class="${d4 >= 0.12 ? 'text-amber bold-text' : ''}">${d4.toFixed(3)}</td>
          <td>${d3.toFixed(2)}x</td>
          <td>${d5.toFixed(2)}x</td>
          <td>${m6 > 1 ? `<span class="badge badge-sm badge-amber">${m6}</span>` : m6}</td>
          <td>${d7 ? `<span class="badge badge-sm badge-lsil">Sim</span>` : `<span class="text-muted">Não</span>`}</td>
        `;
        cellsTableBody.appendChild(tr);
      });
    }

    // Popula Aglomerados
    clustersTableBody.innerHTML = "";
    if (clusters.length === 0) {
      clustersTableBody.innerHTML = `<tr><td colspan="9" class="text-center">Nenhum aglomerado celular no payload.</td></tr>`;
    } else {
      clusters.forEach((cl) => {
        const tr = document.createElement("tr");
        const numCells = Number(cl.num_cells ?? 0);
        const overlapRatio = Number(cl.nuclear_overlapping_ratio ?? 0);
        tr.innerHTML = `
          <td class="font-mono">${escapeHtml(cl.cluster_id || "cl")}</td>
          <td class="font-mono text-muted">${escapeHtml(cl.patch_id || "-")}</td>
          <td>${numCells}</td>
          <td>${overlapRatio.toFixed(2)}</td>
          <td>${cl.is_hyperchromatic_crowded_group ? `<span class="badge badge-sm badge-asch">Sim (HCG)</span>` : `<span class="text-muted">Não</span>`}</td>
          <td>${cl.loss_of_honeycomb ? `<span class="badge badge-sm badge-glandular">Perda Favo</span>` : `<span class="text-muted">Normal</span>`}</td>
          <td>${cl.has_rosettes ? `<span class="badge badge-sm badge-glandular">Sim</span>` : `<span class="text-muted">Não</span>`}</td>
          <td>${cl.has_feathering ? `<span class="badge badge-sm badge-glandular">Sim</span>` : `<span class="text-muted">Não</span>`}</td>
          <td>${cl.has_palisading ? `<span class="badge badge-sm badge-glandular">Sim</span>` : `<span class="text-muted">Não</span>`}</td>
        `;
        clustersTableBody.appendChild(tr);
      });
    }
  }

  // ============================================================================
  // RASTRO DE AUDITORIA XAI (TIMELINE DE REGRAS ATIVADAS)
  // ============================================================================
  function renderAuditTimeline(rulesFired) {
    rulesCountBadge.textContent = `${rulesFired.length} regras ativadas`;
    auditTimeline.innerHTML = "";

    if (rulesFired.length === 0) {
      auditTimeline.innerHTML = `<div class="timeline-item"><p class="text-muted">Nenhuma regra ativada no ciclo.</p></div>`;
      return;
    }

    rulesFired.forEach((rule) => {
      const item = document.createElement("div");
      item.className = "timeline-item";

      const stageLabels = {
        0: "Estágio 0: Gate Pré-Analítico",
        1: "Estágio 1: Calibração Interna",
        2: "Estágio 2: Morfometria (2A/2B)",
        3: "Estágio 3: Incerteza (R5) & Diferencial",
        4: "Estágio 4: Agregação (R1–R4)",
        5: "Estágio 5: Adequabilidade & Qualificadores",
        6: "Estágio 6: Laudo Canônico & INCA"
      };

      const stageName = stageLabels[rule.stage] || `Estágio ${rule.stage}`;
      const targetText = rule.target_level ? `${rule.target_level}: ${rule.target_id || ''}` : '';

      item.innerHTML = `
        <div class="timeline-header">
          <span class="timeline-rule-id">${escapeHtml(rule.rule_id)}</span>
          <span class="timeline-stage-tag">${escapeHtml(stageName)}</span>
          ${targetText ? `<span class="timeline-target">${escapeHtml(targetText)}</span>` : ''}
        </div>
        <div class="timeline-desc">
          <strong>${escapeHtml(rule.rule_name)}:</strong> ${escapeHtml(rule.description)}
        </div>
      `;
      auditTimeline.appendChild(item);
    });
  }

  // ============================================================================
  // EXPORTAÇÃO E UTILITÁRIOS
  // ============================================================================
  btnDownloadJson.addEventListener("click", () => {
    if (!currentReport) return;
    const jsonStr = JSON.stringify(currentReport, null, 2);
    const blob = new Blob([jsonStr], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `laudo_bethesda_${currentReport.slide_id || 'slide'}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });

  btnCopySummary.addEventListener("click", () => {
    if (!currentReport) return;
    const summary = `LAUDO CITOPATOLÓGICO CERVICAL (SISTEMA BETHESDA / INCA)
Lâmina: ${currentReport.slide_id}
Adequabilidade: ${currentReport.adequacy.status}
Categorização Geral: ${currentReport.general_categorization || "Não aplicável / Não categorizada"}
Interpretação: ${currentReport.interpretation.summary_narrative}
Revisão IA: ${currentReport.ancillary_testing_and_automated_review?.automated_review || "Motor Determinístico Bethesda v2.2.0"}
Regras XAI Disparadas: ${currentReport.audit_log?.rules_fired_count || 0}`;

    navigator.clipboard.writeText(summary).then(() => {
      const originalText = btnCopySummary.innerHTML;
      btnCopySummary.innerHTML = `✓ Copiado para a Área de Transferência!`;
      setTimeout(() => {
        btnCopySummary.innerHTML = originalText;
      }, 2500);
    }).catch(err => {
      alert("Erro ao copiar resumo: " + err);
    });
  });

  btnPrint.addEventListener("click", () => {
    window.print();
  });

  function getBadgeClassForBethesda(category) {
    const c = category.toUpperCase();
    if (c.includes("LSIL")) return "badge-lsil";
    if (c.includes("ASC-H")) return "badge-asch";
    if (c.includes("HSIL")) return "badge-hsil";
    if (c.includes("ASC-US")) return "badge-ascus";
    if (c.includes("AGC") || c.includes("ADENOCARCINOMA") || c === "AIS" || c.includes("(AIS)")) return "badge-glandular";
    if (c.includes("CARCINOMA") || c.includes("CEC") || c.includes("OUTRAS NEOPLASIAS MALIGNAS")) return "badge-cec";
    if (c.includes("NILM") || c.includes("NEGATIVO")) return "badge-nilm";
    return "badge-bethesda";
  }

  function escapeHtml(str) {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  // Inicializa carregando os presets
  loadPresets();
});
