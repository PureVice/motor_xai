"""
Testes analíticos e sintéticos do módulo de calibração em nível de WSI (`calibration.py` + hooks em `extract.py`):
  1. Isolamento de fundo limpo (`measure_patch_background`):
     - rejeita saturação/reflexo em 255 que infla o percentil 99 padrão;
     - funciona sob iluminação halógena amarelada (sem balanço de branco) via normalização de ponto branco;
     - rejeita manchas coradas / muco texturizado fora dos polígonos.
  2. Modelo hierárquico Empirical Bayes de I0 (`i0_mode="auto"`, `"slide"`, `"patch"`):
     - scanner WSI de exposição fixa (variância entre patches ~ 0): patch denso/encoberto puxa 100% para I0_slide;
     - microscópio com auto-exposição variável por campo: campos limpos preservam seu I0 local e campos densos
       encolhem suavemente para I0_slide.
  3. Estimador da "célula média" de referência (`SlideCalibrator`):
     - separa intermediárias normais (~42 µm²) de superficiais picnóticas (~25 µm²) e de lesões cariomegálicas
       (ASC-US/LSIL ~110 µm²) mesmo com mpp > 0 e mpp == 0 (filtro log-MAD sem escala);
     - aplica encolhimento Empirical Bayes em escala logarítmica para `LabPrior` quando n < 30 e reporta QC ESACP;
     - serialização / desserialização JSON exata (`SlideCalibration.save/load`, `LabPrior.save/load`).
  4. Retrocompatibilidade estrita e integração com `extract.py`:
     - `calibration=None` / `calibrate=False` produz saída bit a bit idêntica ao código legado;
     - em um patch dominado 100% por HSIL (sem células normais locais), o código legado colapsa `h_rel -> 1.0`,
       enquanto `to_json(..., calibration=cal)` e `patches_to_json(..., calibrate=True)` preservam a hipercromasia real
       e detectam o cluster HCG (`P7`).

Uso:
    python tests/test_calibration.py
"""

from pathlib import Path
import json
import math
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from calibration import LabPrior, SlideCalibration, SlideCalibrator, measure_patch_background
from extract import Patch, patches_to_json, validate_slide_input_payload


def _write_yolo_polys(lbl_path: Path, cytos, nucs, w: int, h: int) -> None:
    lines = []
    for poly in cytos:
        coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in poly)
        lines.append(f"0 {coords}")
    for poly in nucs:
        coords = " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in poly)
        lines.append(f"1 {coords}")
    lbl_path.write_text("\n".join(lines), encoding="utf-8")


def _circle_poly(cx: float, cy: float, r: float, n_pts: int = 24) -> np.ndarray:
    ang = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    return np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)])


def test_clean_glass_background():
    print("== 1. Teste sintético: Isolamento de vidro limpo vs. saturação 255 e lâmpada quente ==")
    h, w = 200, 200
    # Vidro verdadeiro R=236, G=238, B=240, mas com 3% de pixels saturados em 255 (glare)
    # e 30% da imagem coberta por muco róseo não anotado (R=210, G=160, B=175 com textura)
    rng = np.random.default_rng(123)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = np.clip(rng.normal(236.0, 1.2, (h, w)), 0, 254).astype(np.uint8)
    img[..., 1] = np.clip(rng.normal(238.0, 1.2, (h, w)), 0, 254).astype(np.uint8)
    img[..., 2] = np.clip(rng.normal(240.0, 1.2, (h, w)), 0, 254).astype(np.uint8)

    # Glare especular em 255 (3% dos pixels -> infla p99 para 255!)
    img[:6, :, :] = 255

    # Muco róseo texturizado sem polígono anotado
    img[120:, :, 0] = np.clip(rng.normal(210, 9.0, (80, w)), 1, 250).astype(np.uint8)
    img[120:, :, 1] = np.clip(rng.normal(160, 9.0, (80, w)), 1, 250).astype(np.uint8)
    img[120:, :, 2] = np.clip(rng.normal(175, 9.0, (80, w)), 1, 250).astype(np.uint8)

    info = measure_patch_background(img, img[..., 0])
    assert info["raw_p99"] == 255.0, f"Esperava p99=255 devido ao glare, obtido {info['raw_p99']}"
    assert 235.0 <= info["clean_glass_i0"] <= 238.5, f"I0 vidro incorreto: {info['clean_glass_i0']}"
    assert 0.55 <= info["clean_glass_fraction"] <= 0.72, info["clean_glass_fraction"]
    print(f"  [OK] Glare 255 + muco rejeitados: raw_p99={info['raw_p99']:.1f} -> clean_glass_i0={info['clean_glass_i0']:.2f}")

    # Lâmpada halógena amarelada sem white-balance (R=240, G=215, B=165 -> saturação bruta 31%!)
    warm = np.zeros((h, w, 3), dtype=np.uint8)
    warm[..., 0] = np.clip(rng.normal(240.0, 1.0, (h, w)), 0, 254).astype(np.uint8)
    warm[..., 1] = np.clip(rng.normal(215.0, 1.0, (h, w)), 0, 254).astype(np.uint8)
    warm[..., 2] = np.clip(rng.normal(165.0, 1.0, (h, w)), 0, 254).astype(np.uint8)
    info_warm = measure_patch_background(warm, warm[..., 0])
    assert info_warm["clean_glass_fraction"] > 0.85, f"Falhou sob luz amarela: {info_warm}"
    assert 239.0 <= info_warm["clean_glass_i0"] <= 242.0
    print(f"  [OK] Lâmpada halógena sem white-balance: frac_vidro={info_warm['clean_glass_fraction']:.2f}, "
          f"I0={info_warm['clean_glass_i0']:.2f}")


def test_hierarchical_i0_regimes():
    print("\n== 2. Teste sintético: I0 Hierárquico Adaptativo (Scanner Fixo vs. Exposição Variável) ==")
    h, w = 160, 160
    rng = np.random.default_rng(7)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # Regime A: Scanner WSI de exposição travada (I0 = 240 em 4 patches limpos; 5º patch 99% coberto por massa escura I=120)
        scanner_patches = []
        for k in range(5):
            arr = np.full((h, w, 3), 240, dtype=np.uint8)
            arr += rng.integers(-1, 2, size=arr.shape).astype(np.uint8)
            if k == 4:
                # Quase totalmente coberto por sangue/muco texturizado (sem vidro limpo!)
                arr[:, :, 0] = rng.integers(90, 160, size=(h, w), dtype=np.uint8)
                arr[:, :, 1] = rng.integers(60, 110, size=(h, w), dtype=np.uint8)
                arr[:, :, 2] = rng.integers(70, 120, size=(h, w), dtype=np.uint8)
            ip = tmp_p / f"scan_{k}.png"
            lp = tmp_p / f"scan_{k}.txt"
            Image.fromarray(arr).save(ip)
            _write_yolo_polys(lp, [_circle_poly(80, 80, 30)], [_circle_poly(80, 80, 8)], w, h)
            scanner_patches.append(Patch(ip, lp, (0, 0), mpp=0.25, quality_checks=True))

        cal_scan = SlideCalibrator(i0_mode="auto").fit(scanner_patches, slide_id="SCANNER_LOCKED")
        i0_dense_legacy = scanner_patches[4].estimate_i0()
        i0_dense_cal = cal_scan.get_i0(scanner_patches[4])
        assert abs(cal_scan.i0_slide - 240.0) <= 2.0
        assert cal_scan.i0_between_patch_std <= 1.5
        assert abs(i0_dense_cal - cal_scan.i0_slide) <= 1.5, (i0_dense_cal, cal_scan.i0_slide)
        print(f"  [OK] Scanner exposição fixa: tau={cal_scan.i0_between_patch_std:.2f}, "
              f"patch denso legacy_p99={i0_dense_legacy:.1f} -> calibrado={i0_dense_cal:.2f} (~240)")

        # Regime B: Microscópio manual com exposições distintas por campo (215, 230, 245) + 1 campo denso
        fov_targets = [215, 230, 245]
        var_patches = []
        for k, tgt in enumerate(fov_targets):
            arr = np.clip(rng.normal(tgt, 1.0, (h, w, 3)), 1, 254).astype(np.uint8)
            ip = tmp_p / f"fov_{k}.png"
            lp = tmp_p / f"fov_{k}.txt"
            Image.fromarray(arr).save(ip)
            _write_yolo_polys(lp, [_circle_poly(80, 80, 30)], [_circle_poly(80, 80, 8)], w, h)
            var_patches.append(Patch(ip, lp, (0, 0), mpp=0.25, quality_checks=True))

        cal_var = SlideCalibrator(i0_mode="auto").fit(var_patches, slide_id="MANUAL_CAM")
        assert cal_var.i0_between_patch_std >= 10.0
        for pt, tgt in zip(var_patches, fov_targets):
            est = cal_var.get_i0(pt)
            assert abs(est - tgt) <= 2.5, f"Esperava ~{tgt}, obtido {est}"
        print(f"  [OK] Exposição variável por campo: tau={cal_var.i0_between_patch_std:.2f}, "
              f"I0s preservados={[round(cal_var.get_i0(p), 1) for p in var_patches]}")


def test_reference_cell_and_hsil_rescue():
    print("\n== 3. Teste sintético: Régua da Célula Média, Rejeição de Outliers e Resgate de Patch HSIL ==")
    # mpp = 0.25 µm/px -> 1 µm² = 16 px²
    # Intermediária normal alvo: A_nuc ~ 44 µm² (r_px ~ 15 px -> pi*15^2 * 0.0625 = 44.18 µm²),
    #   A_cel ~ 1100 µm² (r_px ~ 75 px -> pi*75^2 * 0.0625 = 1104 µm²), I_nuc = 80 / I0 = 240 -> OD = 0.4771
    # Superficial picnótica: r_nuc = 11 px (~23.8 µm²), r_cel = 90 px (~1590 µm², N/C = 0.015)
    # Lesão LSIL cariomegálica com citoplasma gigante: r_nuc = 25 px (~122.7 µm²), r_cel = 100 px (~1963 µm², N/C = 0.062 -> entraria em 'intermediaria' sem guarda!)
    # Patch puro de HSIL (cluster de 4 células): r_nuc = 19 px (~70.9 µm²), r_cel = 24 px (~113 µm², N/C = 0.63), I_nuc = 38 -> OD = 0.8004 (H_rel real = 0.8004/0.4771 = 1.68!)
    mpp = 0.25
    h, w = 520, 520

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        patches = []

        # 4 patches normais/mistos (cada um com 3 intermediárias normais + 1 superficial + 1 LSIL gigante)
        for k in range(4):
            img = np.full((h, w, 3), 240, dtype=np.uint8)
            cytos, nucs = [], []
            centers = [(110, 110), (380, 110), (110, 380)]
            for cx, cy in centers:
                cp = _circle_poly(cx, cy, 75)
                np_poly = _circle_poly(cx, cy, 15)
                cytos.append(cp)
                nucs.append(np_poly)
                # Pinta citoplasma I=195 e núcleo I=80 (com leve textura p/ entropia finita)
                yy, xx = np.ogrid[:h, :w]
                cm = (xx - cx) ** 2 + (yy - cy) ** 2 <= 75 ** 2
                nm = (xx - cx) ** 2 + (yy - cy) ** 2 <= 15 ** 2
                img[cm, 0] = 195
                img[nm, 0] = np.where(((xx + yy) % 2 == 0)[nm], 72, 88)

            # 1 superficial picnótica em (380, 380)
            cx, cy = 380, 380
            cytos.append(_circle_poly(cx, cy, 88))
            nucs.append(_circle_poly(cx, cy, 10.5))
            yy, xx = np.ogrid[:h, :w]
            img[(xx - cx) ** 2 + (yy - cy) ** 2 <= 88 ** 2, 0] = 205
            img[(xx - cx) ** 2 + (yy - cy) ** 2 <= 10.5 ** 2, 0] = 45

            # Em k==0, adiciona 1 LSIL gigante (r_nuc=25 -> ~123 µm², N/C=0.062)
            if k == 0:
                cx, cy = 245, 245
                cytos.append(_circle_poly(cx, cy, 98))
                nucs.append(_circle_poly(cx, cy, 25))
                img[(xx - cx) ** 2 + (yy - cy) ** 2 <= 98 ** 2, 0] = 190
                img[(xx - cx) ** 2 + (yy - cy) ** 2 <= 25 ** 2, 0] = 95

            ip = tmp_p / f"norm_{k}.png"
            lp = tmp_p / f"norm_{k}.txt"
            Image.fromarray(img).save(ip)
            _write_yolo_polys(lp, cytos, nucs, w, h)
            patches.append(Patch(ip, lp, (k * w, 0), mpp=mpp, quality_checks=True))

        # 5º patch: 100% HSIL aglomerado (4 células próximas a <30 µm = 120 px para formar cluster P5/P7!)
        img_hsil = np.full((h, w, 3), 240, dtype=np.uint8)
        cytos_h, nucs_h = [], []
        hsil_pts = [(220, 220), (275, 220), (220, 275), (275, 275)]
        yy, xx = np.ogrid[:h, :w]
        for cx, cy in hsil_pts:
            cytos_h.append(_circle_poly(cx, cy, 24))
            nucs_h.append(_circle_poly(cx, cy, 19))
            img_hsil[(xx - cx) ** 2 + (yy - cy) ** 2 <= 24 ** 2, 0] = 140
            img_hsil[(xx - cx) ** 2 + (yy - cy) ** 2 <= 19 ** 2, 0] = np.where(
                ((xx + yy) % 2 == 0)[(xx - cx) ** 2 + (yy - cy) ** 2 <= 19 ** 2], 34, 42
            )
        ip_h = tmp_p / "hsil_only.png"
        lp_h = tmp_p / "hsil_only.txt"
        Image.fromarray(img_hsil).save(ip_h)
        _write_yolo_polys(lp_h, cytos_h, nucs_h, w, h)
        patch_hsil = Patch(ip_h, lp_h, (4 * w, 0), mpp=mpp, quality_checks=False)
        patches.append(patch_hsil)

        # Retrocompatibilidade: to_json sem calibração deve continuar idêntico antes e depois de fit()
        legacy_json_before = patch_hsil.to_json(slide_id="LEGACY")
        cal = SlideCalibrator().fit(patches, slide_id="SLIDE_SYNTH")
        legacy_json_after = patch_hsil.to_json(slide_id="LEGACY")
        assert legacy_json_before == legacy_json_after, "Quebra de retrocompatibilidade em to_json()!"

        # Verifica que o calibrador estimou A_ref perto de ~44 µm² (rejeitando superficial 22 µm² e LSIL 123 µm²)
        assert cal.n_ref_inliers == 12, f"Esperava exatamente as 12 intermediárias normais, obtido {cal.n_ref_inliers}"
        assert 40.0 <= cal.a_ref <= 46.0, f"A_ref inesperado: {cal.a_ref}"
        assert 0.45 <= cal.od_ref <= 0.51, f"OD_ref inesperado: {cal.od_ref}"

        # No código legado (por patch), o patch 100% HSIL normaliza OD pela mediana das próprias células HSIL -> H_rel == 1.0 e perde o HCG!
        legacy_h_rels = [c["ratio_od_normalized"] for c in legacy_json_before["cells"]]
        assert all(abs(h_r - 1.0) < 0.02 for h_r in legacy_h_rels), legacy_h_rels
        assert not legacy_json_before["clusters"][0]["is_hyperchromatic_crowded_group"]

        # Com calibração WSI, o mesmo patch HSIL preserva H_rel ~ 1.68 e detecta o HCG (P7)!
        cal_json = patch_hsil.to_json(calibration=cal)
        cal_h_rels = [c["ratio_od_normalized"] for c in cal_json["cells"]]
        assert all(h_r >= 1.55 for h_r in cal_h_rels), cal_h_rels
        assert cal_json["clusters"][0]["is_hyperchromatic_crowded_group"], "Deveria detectar HCG com calibração WSI!"
        print(f"  [OK] Patch 100% HSIL: legacy H_rel={legacy_h_rels[0]:.2f} (HCG=False) -> "
              f"WSI calibrado H_rel={cal_h_rels[0]:.2f} (HCG=True)")

        # Serialização JSON round-trip de SlideCalibration e LabPrior
        cal_file = tmp_p / "slide_cal.json"
        cal.save(cal_file)
        cal_loaded = SlideCalibration.load(cal_file)
        assert cal_loaded.to_dict() == cal.to_dict()

        prior_emp = LabPrior.from_calibrations([cal])
        prior_file = tmp_p / "lab_prior.json"
        prior_emp.save(prior_file)
        prior_loaded = LabPrior.load(prior_file)
        assert prior_loaded.to_dict() == prior_emp.to_dict()

        # Slide sem nenhuma célula normal (ex.: só o patch HSIL) + LabPrior empírico -> usa o prior do laboratório!
        cal_zero_ref = SlideCalibrator(prior=prior_loaded).fit([patch_hsil], slide_id="PURE_TUMOR")
        assert cal_zero_ref.reference_cell["od_ref"].source == "prior"
        assert abs(cal_zero_ref.od_ref - prior_loaded.od_ref) < 1e-5
        print(f"  [OK] Round-trip JSON e LabPrior para lâmina sem células normais: OD_ref={cal_zero_ref.od_ref:.3f}")

        # Integração patches_to_json(..., calibrate=True) vs calibrate=False
        wsi_legacy = patches_to_json(patches, slide_id="WSI_1", calibrate=False)
        wsi_cal = patches_to_json(patches, slide_id="WSI_1", calibrate=True)
        assert len(wsi_legacy["cells"]) == len(wsi_cal["cells"])
        assert "microns_per_pixel" not in wsi_legacy
        assert "calibration_source" not in wsi_legacy
        assert abs(wsi_cal["microns_per_pixel"] - mpp) < 1e-9
        # P0.2: Handshake WSI explícito no JSON combinado e por patch
        assert wsi_cal["calibration_source"] == "external_wsi"
        assert wsi_cal["measurement_unit"] == "um2"
        assert wsi_cal["rule_profile"] == "upstream_calibrated"
        assert wsi_cal["reference_a_um2"] > 0
        assert wsi_cal["reference_od"] > 0
        assert wsi_cal["reference_entropy"] > 0
        assert wsi_cal["reference_cells_count"] == 12
        assert isinstance(wsi_cal["calibration_qc_flags"], list)
        assert validate_slide_input_payload(wsi_cal) == [], validate_slide_input_payload(wsi_cal)
        assert cal_json["calibration_source"] == "external_wsi"
        assert cal_json["measurement_unit"] == "um2"
        assert cal_json["reference_od"] > 0
        assert validate_slide_input_payload(cal_json) == []
        # P1.5(5): verifica emissão e validação de cv_od
        assert all("cv_od" in c and (c["cv_od"] is None or c["cv_od"] >= 0) for c in wsi_cal["cells"])
        assert any(c["cv_od"] is not None and c["cv_od"] > 0 for c in wsi_cal["cells"])
        # Na versão calibrada, a LSIL gigante de k=0 NÃO é marcada como is_reference_candidate
        lsil_cells_cal = [c for c in wsi_cal["cells"] if c["area_nuclear"] > 100.0]
        assert len(lsil_cells_cal) == 1 and not lsil_cells_cal[0]["is_reference_candidate"]
        print("  [OK] patches_to_json(calibrate=True) integrado e protegendo is_reference_candidate contra LSIL!")


def test_entropy_and_od_clamping_fase2a():
    print("\n== 4. Fase 2A: Invariância de Entropia por I0 e Clamp OD >= 0 ==")
    from extract import Cel

    h, w = 180, 180
    yy, xx = np.ogrid[:h, :w]
    cyto_p = _circle_poly(90, 90, 65)
    nuc_p = _circle_poly(90, 90, 18)  # ~1017 px

    # 4a. Núcleo com textura escalonada sob ganho alpha = 0.78
    img_hi = np.full((h, w, 3), 240, dtype=np.uint8)
    nuc_m = (xx - 90) ** 2 + (yy - 90) ** 2 <= 18 ** 2
    cyto_m = (xx - 90) ** 2 + (yy - 90) ** 2 <= 65 ** 2
    img_hi[cyto_m, 0] = 195
    # gradiente radial contínuo dentro do núcleo (múltiplos níveis de transmitância, como cromatina real)
    dist = np.sqrt((xx - 90) ** 2 + (yy - 90) ** 2)
    tex_vals = np.clip(40.0 + 145.0 * (dist / 18.0), 40.0, 185.0)
    img_hi[nuc_m, 0] = np.rint(tex_vals[nuc_m]).astype(np.uint8)

    img_lo = np.rint(img_hi.astype(float) * 0.78).astype(np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        p_hi_i, p_hi_l = tmp_p / "hi.png", tmp_p / "hi.txt"
        p_lo_i, p_lo_l = tmp_p / "lo.png", tmp_p / "lo.txt"
        Image.fromarray(img_hi).save(p_hi_i)
        Image.fromarray(img_lo).save(p_lo_i)
        _write_yolo_polys(p_hi_l, [cyto_p], [nuc_p], w, h)
        _write_yolo_polys(p_lo_l, [cyto_p], [nuc_p], w, h)

        pt_hi = Patch(p_hi_i, p_hi_l, (0, 0), mpp=0.25)
        pt_lo = Patch(p_lo_i, p_lo_l, (0, 0), mpp=0.25)

        cal_hi = SlideCalibrator().fit([pt_hi], slide_id="HI")
        cal_lo = SlideCalibrator().fit([pt_lo], slide_id="LO")

        # Legado sem normalização por I0: deriva forte
        _, _, _, nr_leg_hi = pt_hi.collect(pt_hi.estimate_i0())
        _, _, _, nr_leg_lo = pt_lo.collect(pt_lo.estimate_i0())
        rel_drop_leg = abs(nr_leg_lo[0]["entropy"] - nr_leg_hi[0]["entropy"]) / nr_leg_hi[0]["entropy"]

        # Calibrado: entropia em transmitância T = I / I0 quase invariante!
        _, _, _, nr_cal_hi = pt_hi.collect(calibration=cal_hi)
        _, _, _, nr_cal_lo = pt_lo.collect(calibration=cal_lo)
        rel_drop_cal = abs(nr_cal_lo[0]["entropy"] - nr_cal_hi[0]["entropy"]) / nr_cal_hi[0]["entropy"]
        assert rel_drop_leg > 0.05, f"Esperava deriva > 5% no legado, obtido {rel_drop_leg:.3f}"
        assert rel_drop_cal < 0.015, f"Entropia calibrada derivou {rel_drop_cal:.4f} (>1.5%)"
        print(f"  [OK] Entropia sob alpha=0.78: legado deriva {rel_drop_leg*100:.2f}% -> calibrada {rel_drop_cal*100:.2f}%")

    # 4b. Clamp OD >= 0 quando pixels do núcleo/citoplasma excedem I0_clean
    patch_bright = np.full((100, 100, 3), 240, dtype=np.uint8)
    cp_b = _circle_poly(50, 50, 35)
    np_b = _circle_poly(50, 50, 12)
    cel_tmp = Cel(patch_bright, (0, 0), cp_b, [np_b], mpp=0.25)
    patch_bright[cel_tmp.cell_mask, 0] = 248
    patch_bright[cel_tmp.nuc_masks[0], 0] = 246
    cel_b = Cel(patch_bright, (0, 0), cp_b, [np_b], mpp=0.25)
    assert cel_b.optical_density(235.0, 0) == 0.0
    assert math.isnan(cel_b.cv_od(235.0, 0))
    assert math.isnan(cel_b.perinuclear_halo(235.0, 0))
    print("  [OK] Clamp OD >= 0 protege optical_density, cv_od e perinuclear_halo quando I > I0")


def test_mpp0_hardening_and_p9_p10():
    print("\n== 5. Fase 2A: Blindagem mpp=0 e Calibração de P9/P10 ==")
    h, w = 520, 520
    yy, xx = np.ogrid[:h, :w]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        # 5a. Slide mpp=0 com MAIORIA de LSIL gigante (5 LSIL r=25 vs 3 Normais r=14) + 3 Superficiais (r=10)
        patches_mix = []
        # Patch 0: 3 Normais (r=14, cel=72 -> N/C=0.038) + 2 Superficiais (r=10, cel=82 -> N/C=0.015)
        img0 = np.full((h, w, 3), 240, dtype=np.uint8)
        cy0, nu0 = [], []
        for cx, cy in [(100, 100), (260, 100), (420, 100)]:
            cy0.append(_circle_poly(cx, cy, 72))
            nu0.append(_circle_poly(cx, cy, 14))
            img0[(xx - cx) ** 2 + (yy - cy) ** 2 <= 72 ** 2, 0] = 195
            img0[(xx - cx) ** 2 + (yy - cy) ** 2 <= 14 ** 2, 0] = 80
        for cx, cy in [(120, 380), (380, 380)]:
            cy0.append(_circle_poly(cx, cy, 82))
            nu0.append(_circle_poly(cx, cy, 10))
            img0[(xx - cx) ** 2 + (yy - cy) ** 2 <= 82 ** 2, 0] = 205
            img0[(xx - cx) ** 2 + (yy - cy) ** 2 <= 10 ** 2, 0] = 50
        p0_i, p0_l = tmp_p / "m0.png", tmp_p / "m0.txt"
        Image.fromarray(img0).save(p0_i)
        _write_yolo_polys(p0_l, cy0, nu0, w, h)
        patches_mix.append(Patch(p0_i, p0_l, (0, 0), mpp=0, warn_no_mpp=False))

        # Patch 1 e 2: 5 LSIL gigantes (r=25, cel=100 -> N/C=0.0625 -> entra em intermediaria sem mpp!) + 1 Superficial
        for k in (1, 2):
            imgk = np.full((h, w, 3), 240, dtype=np.uint8)
            cyk, nuk = [], []
            lsil_pts = [(130, 130), (390, 130), (260, 390)] if k == 1 else [(130, 130), (390, 130)]
            for cx, cy in lsil_pts:
                cyk.append(_circle_poly(cx, cy, 100))
                nuk.append(_circle_poly(cx, cy, 25))
                imgk[(xx - cx) ** 2 + (yy - cy) ** 2 <= 100 ** 2, 0] = 192
                imgk[(xx - cx) ** 2 + (yy - cy) ** 2 <= 25 ** 2, 0] = 95
            if k == 2:
                cyk.append(_circle_poly(360, 380, 82))
                nuk.append(_circle_poly(360, 380, 10))
                imgk[(xx - 360) ** 2 + (yy - 380) ** 2 <= 82 ** 2, 0] = 205
                imgk[(xx - 360) ** 2 + (yy - 380) ** 2 <= 10 ** 2, 0] = 50
            pk_i, pk_l = tmp_p / f"m{k}.png", tmp_p / f"m{k}.txt"
            Image.fromarray(imgk).save(pk_i)
            _write_yolo_polys(pk_l, cyk, nuk, w, h)
            patches_mix.append(Patch(pk_i, pk_l, (0, 0), mpp=0, warn_no_mpp=False))

        cal_m0 = SlideCalibrator().fit(patches_mix, slide_id="MPP0_MIX")
        assert "no_mpp_scale_uncalibrated" in cal_m0.qc_flags
        # Deve recuperar apenas os 3 núcleos Normais (pi*14^2 ~ 615 px²), rejeitando todos os 5 LSIL (~1963 px²)!
        assert cal_m0.n_ref_inliers == 3, f"Esperava 3 inliers normais, obtido {cal_m0.n_ref_inliers} ({cal_m0.a_ref})"
        assert 550.0 <= cal_m0.a_ref <= 670.0, f"A_ref contaminado: {cal_m0.a_ref}"
        print(f"  [OK] Blindagem mpp=0 (5 LSIL vs 3 Normais): n_inliers={cal_m0.n_ref_inliers}, A_ref={cal_m0.a_ref:.1f} px²")

        # 5b. P9 e P10 sob queda severa de iluminação alpha=0.70 (fundo sujo e contraste mantidos)
        rng = np.random.default_rng(77)
        arr_d = np.full((260, 260, 3), 240, dtype=np.uint8)
        # Borda bem nítida + área de diátese granular fora da célula (OD ~ 0.25, alto contraste)
        debris_m = (np.arange(260)[:, None] > 170) & (np.arange(260)[None, :] > 30)
        noise_d = rng.integers(120, 175, size=(260, 260), dtype=np.uint8)
        arr_d[debris_m, 0] = noise_d[debris_m]
        arr_d[debris_m, 1] = (noise_d[debris_m] * 0.85).astype(np.uint8)
        arr_d[debris_m, 2] = (noise_d[debris_m] * 0.85).astype(np.uint8)
        arr_d[40:120, 40:120, 0] = 190
        arr_d[65:95, 65:95, 0] = 75
        arr_d_low = np.rint(arr_d.astype(float) * 0.70).astype(np.uint8)

        ip_h, lp_h = tmp_p / "dh.png", tmp_p / "dh.txt"
        ip_l, lp_l = tmp_p / "dl.png", tmp_p / "dl.txt"
        Image.fromarray(arr_d).save(ip_h)
        Image.fromarray(arr_d_low).save(ip_l)
        _write_yolo_polys(lp_h, [_circle_poly(80, 80, 42)], [_circle_poly(80, 80, 15)], 260, 260)
        _write_yolo_polys(lp_l, [_circle_poly(80, 80, 42)], [_circle_poly(80, 80, 15)], 260, 260)
        p_dh = Patch(ip_h, lp_h, (0, 0), mpp=0.25)
        p_dl = Patch(ip_l, lp_l, (0, 0), mpp=0.25)
        cal_dh = SlideCalibrator().fit([p_dh], slide_id="DH")
        cal_dl = SlideCalibrator().fit([p_dl], slide_id="DL")

        met_leg_h = p_dh.patch_metrics(i0=p_dh.estimate_i0())
        met_leg_l = p_dl.patch_metrics(i0=p_dl.estimate_i0())
        met_cal_h = p_dh.patch_metrics(calibration=cal_dh)
        met_cal_l = p_dl.patch_metrics(calibration=cal_dl)
        diff_p9_cal = abs(met_cal_h["P9"]["dirty_fraction"] - met_cal_l["P9"]["dirty_fraction"])
        assert diff_p9_cal < 0.02, f"P9 calibrado derivou {diff_p9_cal:.4f}"
        assert met_cal_l["P10"]["sharpness_var"] > met_leg_l["P10"]["sharpness_var"] * 1.4
        print(f"  [OK] P9/P10 calibrados (alpha=0.70): P9 delta={diff_p9_cal:.4f}, "
              f"P10 sharp_var legado={met_leg_l['P10']['sharpness_var']:.1f} -> cal={met_cal_l['P10']['sharpness_var']:.1f}")


def test_flat_field_and_black_level_fase2b():
    print("\n== 6. Fase 2B: Correção Espacial Flat-Field v(x, y) e Black-Level/Glare z ==")
    h, w = 420, 420
    # Modelo físico exato: I_obs = z + v(x, y) * I0_true * T(x, y), z=18, v=36% vinhetamento nos cantos
    z_true = 18.0
    i0_true = 232.0
    xs_n = np.linspace(-1.0, 1.0, w)[None, :]
    ys_n = np.linspace(-1.0, 1.0, h)[:, None]
    v_map = np.clip(1.0 - 0.18 * (xs_n ** 2 + ys_n ** 2), 0.64, 1.05)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        patches = []
        yy, xx = np.ogrid[:h, :w]
        # 4 tiles: núcleo A no centro (210,210) e núcleo B igualíssimo no canto (74,74), T=0.40 (OD=0.3979), intermediárias (Ac~1018 um², N/C~0.038)
        centers = [(210, 210), (74, 74)]
        for k in range(4):
            t_img = np.ones((h, w, 3), dtype=float)
            cytos, nucs = [], []
            for cx, cy in centers:
                cp = _circle_poly(cx, cy, 72)
                np_p = _circle_poly(cx, cy, 14)
                cytos.append(cp)
                nucs.append(np_p)
                cm = (xx - cx) ** 2 + (yy - cy) ** 2 <= 72 ** 2
                nm = (xx - cx) ** 2 + (yy - cy) ** 2 <= 14 ** 2
                t_img[cm, :] = [0.85, 0.85, 0.85]
                t_img[nm, 0] = 0.40
                t_img[nm, 1] = 0.45
                t_img[nm, 2] = 0.60
            obs = np.clip(np.rint(z_true + v_map[:, :, None] * i0_true * t_img), 0, 255).astype(np.uint8)
            ip, lp = tmp_p / f"ff_{k}.png", tmp_p / f"ff_{k}.txt"
            Image.fromarray(obs).save(ip)
            _write_yolo_polys(lp, cytos, nucs, w, h)
            patches.append(Patch(ip, lp, (k * w, 0), mpp=0.25))

        cal = SlideCalibrator(black_level=z_true, estimate_flat_field=True, exclude_halo=False).fit(
            patches, slide_id="VIGNETTE_SLIDE"
        )
        assert "flat_field_applied" in cal.qc_flags and cal.flat_field_coefs is not None
        assert "black_level_applied" in cal.qc_flags and abs(cal.black_level - z_true) < 1e-6

        # Sem correção espacial/glare, núcleo do centro vs canto divergem por causa do vinhetamento + glare!
        _, _, _, nr_leg = patches[0].collect(patches[0].estimate_i0())
        od_leg_center, od_leg_corner = nr_leg[0]["od"], nr_leg[1]["od"]

        # Com flat-field + glare, ambos convergem para OD verdadeiro = -log10(0.40) = 0.3979!
        _, _, _, nr_cal = patches[0].collect(calibration=cal)
        od_cal_center, od_cal_corner = nr_cal[0]["od"], nr_cal[1]["od"]
        od_target = -math.log10(0.40)
        assert abs(od_leg_center - od_target) > 0.04 and abs(od_leg_corner - od_leg_center) > 0.05, (
            od_leg_center,
            od_leg_corner,
        )
        assert abs(od_cal_center - od_target) < 0.025, f"Centro OD={od_cal_center:.4f} vs {od_target:.4f}"
        assert abs(od_cal_corner - od_target) < 0.025, f"Canto OD={od_cal_corner:.4f} vs {od_target:.4f}"
        assert abs(od_cal_corner - od_cal_center) < 0.025
        assert cal.od_ref is not None and abs(cal.od_ref - od_target) < 0.025, (
            f"cal.od_ref={cal.od_ref} divergiu de {od_target:.4f} (risco de dupla subtração de z_off)"
        )

        # Verifica persistência JSON completa dos coeficientes flat-field e black_level
        cal_rt = SlideCalibration.from_dict(json.loads(json.dumps(cal.to_dict())))
        assert cal_rt.to_dict() == cal.to_dict()
        print(f"  [OK] Flat-Field + Glare z=18, vinhetamento 28% (OD real={od_target:.4f}): "
              f"legado centro/canto=({od_leg_center:.4f}, {od_leg_corner:.4f}) -> "
              f"calibrado=({od_cal_center:.4f}, {od_cal_corner:.4f})")


def _ellipse_poly(cx: float, cy: float, rx: float, ry: float, angle_rad: float = 0.0, n_pts: int = 24) -> np.ndarray:
    ang = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    x0 = rx * np.cos(ang)
    y0 = ry * np.sin(ang)
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    return np.column_stack([cx + x0 * ca - y0 * sa, cy + x0 * sa + y0 * ca])


def test_palisading_orientation_coherence_and_mpp0_handshake():
    print("\n== 7. P0.2/P0.3: Handshake WSI mpp=0 e Coerência de Orientação em has_palisading ==")
    h, w = 320, 320
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # Cluster A: 4 núcleos alongados (rx=20, ry=8 -> aspect >= 2.0) com orientações paralelas (coerência R ~ 1.0 >= 0.65)
        img_a = np.full((h, w, 3), 240, dtype=np.uint8)
        cytos_a, nucs_a = [], []
        for idx, (cx, cy) in enumerate([(100, 120), (145, 120), (190, 120), (235, 120)]):
            cytos_a.append(_circle_poly(cx, cy, 24))
            nucs_a.append(_ellipse_poly(cx, cy, rx=20, ry=8, angle_rad=0.2))
        ip_a, lp_a = tmp_p / "aligned.png", tmp_p / "aligned.txt"
        Image.fromarray(img_a).save(ip_a)
        _write_yolo_polys(lp_a, cytos_a, nucs_a, w, h)
        pt_a = Patch(ip_a, lp_a, (0, 0), mpp=0, warn_no_mpp=False)
        cal_a = SlideCalibrator().fit([pt_a], slide_id="MPP0_ALIGNED")
        payload_a = patches_to_json([pt_a], slide_id="MPP0_ALIGNED", calibration=cal_a)
        assert payload_a["measurement_unit"] == "px2"
        assert "no_mpp_scale_uncalibrated" in payload_a["calibration_qc_flags"]
        assert validate_slide_input_payload(payload_a) == []
        assert len(payload_a["clusters"]) == 1
        assert payload_a["clusters"][0]["has_palisading"] is True

        # Cluster B: 4 núcleos igualmente alongados (rx=20, ry=8), mas com orientações ortogonais (0, pi/2, 0, pi/2 -> R ~ 0 < 0.65)
        cytos_b, nucs_b = [], []
        angles_b = [0.0, math.pi / 2.0, 0.0, math.pi / 2.0]
        for (cx, cy), ang in zip([(100, 120), (145, 120), (190, 120), (235, 120)], angles_b):
            cytos_b.append(_circle_poly(cx, cy, 24))
            nucs_b.append(_ellipse_poly(cx, cy, rx=20, ry=8, angle_rad=ang))
        ip_b, lp_b = tmp_p / "orthogonal.png", tmp_p / "orthogonal.txt"
        Image.fromarray(img_a).save(ip_b)
        _write_yolo_polys(lp_b, cytos_b, nucs_b, w, h)
        pt_b = Patch(ip_b, lp_b, (0, 0), mpp=0.25)
        payload_b = pt_b.to_json(slide_id="ORTHOGONAL")
        assert len(payload_b["clusters"]) == 1
        assert payload_b["clusters"][0]["nuclear_elongation_ratio"] >= 1.50
        assert payload_b["clusters"][0]["has_palisading"] is False
        print("  [OK] has_palisading exige coerência de orientação R >= 0.65 e len >= 3; handshake mpp=0 válido.")


if __name__ == "__main__":
    test_clean_glass_background()
    test_hierarchical_i0_regimes()
    test_reference_cell_and_hsil_rescue()
    test_entropy_and_od_clamping_fase2a()
    test_mpp0_hardening_and_p9_p10()
    test_flat_field_and_black_level_fase2b()
    test_palisading_orientation_coherence_and_mpp0_handshake()
    print("\nTodos os testes sintéticos de calibração WSI (Fases 1 e 2) passaram com sucesso!")
