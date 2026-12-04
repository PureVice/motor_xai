"""
Testes sintéticos de verificação matemática de `extract.py`:
  1. Entropia da cromatina (M4): núcleo uniforme (0 bits), bipartido em blocos vs xadrez
     (1 bit no histograma; GLCM distingue estrutura espacial), distribuição uniforme nos
     32 níveis (~5 bits) e comportamento abaixo de `min_area` (`nan` vs `force=True`).
  2. Densidade óptica (M3), CV_OD e proxy de massa óptica (D8): validação analítica exata
     contra a Lei de Beer-Lambert (-log10(I / I0)).
  3. Halo perinuclear (D7): modelo sintético de coilócito (anel claro -> Hal < 1),
     citoplasma homogêneo (Hal = 1) e anel denso (Hal > 1) + diagnóstico do efeito de
     borda/espalhamento nuclear no CRIC.
  4. Requisitos de projeto (ver docs/arquitetura-e-funcionamento.md): alerta de `mpp=0`,
     seleção de canal (`intensity_channel`: red/green/blue/gray) e `num_nucleos_weighted`
     (M6 ponderado pela confiança).

Uso:
    python tests/test_synthetic_extract.py
"""
from pathlib import Path
import math
import sys
import tempfile
import warnings

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extract import Cel, Patch


def _rect_poly(x0, y0, x1, y1):
    """Polígono retangular em coordenadas (x, y) = (col, row)."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def test_entropy():
    print("== 1. Teste sintético: Entropia da Cromatina (M4) ==")
    h, w = 80, 80
    cyto_poly = _rect_poly(5, 5, 75, 75)
    nuc_poly = _rect_poly(20, 20, 52, 52)  # ~32x32 > 200 px

    # 1a. Núcleo perfeitamente uniforme -> H = 0.0
    patch_uni = np.full((h, w, 3), 120, dtype=np.uint8)
    cel_uni = Cel(patch_uni, (0, 0), cyto_poly, [nuc_poly], mpp=0.25)
    h_hist = cel_uni.chromatin_entropy(0, method="histogram", levels=32)
    h_glcm = cel_uni.chromatin_entropy(0, method="glcm", levels=32)
    assert abs(h_hist - 0.0) < 1e-12, f"Esperado 0.0, obtido {h_hist}"
    assert abs(h_glcm - 0.0) < 1e-12, f"Esperado 0.0, obtido {h_glcm}"
    print(f"  [OK] Núcleo uniforme: histogram={h_hist:.4f} bits, glcm={h_glcm:.4f} bits")

    # 1b. Dois níveis (bin 4 -> I=36, bin 20 -> I=164): blocos vs xadrez
    # Usamos máscara direta em um recorte 32x32 para ter exatamente 50%/50% dos pixels
    patch_blk = np.full((h, w, 3), 200, dtype=np.uint8)
    patch_chk = np.full((h, w, 3), 200, dtype=np.uint8)
    cel_blk = Cel(patch_blk, (0, 0), cyto_poly, [nuc_poly], mpp=0.25)
    cel_chk = Cel(patch_chk, (0, 0), cyto_poly, [nuc_poly], mpp=0.25)

    # Preenche exatamente metade dos pixels da máscara nuclear com 36 e metade com 164
    mask = cel_blk.nuc_masks[0]
    ys, xs = np.where(mask)
    median_x = np.median(xs)
    for y, x in zip(ys, xs):
        patch_blk[y, x, 0] = 36 if x < median_x else 164
        patch_chk[y, x, 0] = 36 if ((x + y) % 2 == 0) else 164

    cel_blk = Cel(patch_blk, (0, 0), cyto_poly, [nuc_poly], mpp=0.25)
    cel_chk = Cel(patch_chk, (0, 0), cyto_poly, [nuc_poly], mpp=0.25)

    hb_hist = cel_blk.chromatin_entropy(0, method="histogram", levels=32)
    hc_hist = cel_chk.chromatin_entropy(0, method="histogram", levels=32)
    hb_glcm = cel_blk.chromatin_entropy(0, method="glcm", levels=32)
    hc_glcm = cel_chk.chromatin_entropy(0, method="glcm", levels=32)
    assert abs(hb_hist - 1.0) < 0.02 and abs(hc_hist - 1.0) < 0.02, (hb_hist, hc_hist)
    assert abs(hb_glcm - hc_glcm) > 0.2, "GLCM deveria distinguir blocos de xadrez"
    print(f"  [OK] 2 níveis (50/50): hist_blocos={hb_hist:.4f}, hist_xadrez={hc_hist:.4f} (~1.0 bit)")
    print(f"  [OK] Sensibilidade espacial GLCM: glcm_blocos={hb_glcm:.4f} vs glcm_xadrez={hc_glcm:.4f}")

    # 1c. 32 níveis equiprováveis -> H_hist = log2(32) = 5.0 bits
    patch_32 = np.full((h, w, 3), 200, dtype=np.uint8)
    for k, (y, x) in enumerate(zip(ys, xs)):
        bin_idx = k % 32
        patch_32[y, x, 0] = int(bin_idx * 8 + 4)
    cel_32 = Cel(patch_32, (0, 0), cyto_poly, [nuc_poly], mpp=0.25)
    h32 = cel_32.chromatin_entropy(0, method="histogram", levels=32)
    assert abs(h32 - 5.0) < 0.01, f"Esperado ~5.0 bits, obtido {h32}"
    print(f"  [OK] 32 níveis uniformes: histogram={h32:.4f} bits (máximo teórico = 5.0000)")

    # 1d. Núcleo pequeno (< 100 px): nan sem force, tupla (entropia, confiança) com force=True
    tiny_nuc = _rect_poly(30, 30, 37, 37)  # ~8x8 = 64 px < 100
    cel_tiny = Cel(patch_32, (0, 0), cyto_poly, [tiny_nuc], mpp=0.25)
    assert math.isnan(cel_tiny.chromatin_entropy(0, method="histogram"))
    ent_val, conf_val = cel_tiny.chromatin_entropy(0, method="histogram", force=True)
    expected_conf = cel_tiny.nuc_props[0].area / 100.0
    assert abs(conf_val - expected_conf) < 1e-9 and 0 < conf_val < 1
    print(f"  [OK] Núcleo pequeno (área={cel_tiny.nuc_props[0].area} px): nan padrão; "
          f"force=True -> (H={ent_val:.3f}, conf={conf_val:.2f})")


def test_optical_density():
    print("\n== 2. Teste sintético: Densidade Óptica (M3), CV_OD e IOD (D8) ==")
    h, w = 80, 80
    i0 = 200.0
    cyto_poly = _rect_poly(5, 5, 75, 75)
    nuc_poly = _rect_poly(20, 20, 50, 50)

    # 2a. I = 20, I0 = 200 -> OD = -log10(20/200) = 1.0, CV_OD = 0.0
    patch = np.full((h, w, 3), 200, dtype=np.uint8)
    cel0 = Cel(patch, (0, 0), cyto_poly, [nuc_poly], mpp=0.5)
    mask = cel0.nuc_masks[0]
    patch[mask, 0] = 20
    cel = Cel(patch, (0, 0), cyto_poly, [nuc_poly], mpp=0.5)

    od = cel.optical_density(i0, 0)
    cv = cel.cv_od(i0, 0)
    iod = cel.optical_mass_proxy(i0, 0)
    area_um2 = cel.nuc_area(0)
    assert abs(od - 1.0) < 1e-12, f"Esperado OD=1.0, obtido {od}"
    assert abs(cv - 0.0) < 1e-12, f"Esperado CV_OD=0.0, obtido {cv}"
    assert abs(iod - area_um2 * 1.0) < 1e-9
    print(f"  [OK] Beer-Lambert exato (I=20, I0=200): OD={od:.4f}, CV_OD={cv:.4f}, IOD={iod:.2f}")

    # 2b. Metade dos pixels com OD=1 (I=20) e metade com OD=2 (I=2) -> CV_OD = (0.5 / 1.5) = 1/3
    ys, xs = np.where(mask)
    for k, (y, x) in enumerate(zip(ys, xs)):
        patch[y, x, 0] = 20 if k < len(ys) // 2 else 2
    cel_bi = Cel(patch, (0, 0), cyto_poly, [nuc_poly], mpp=0.5)
    cv_bi = cel_bi.cv_od(i0, 0)
    assert abs(cv_bi - (1.0 / 3.0)) < 0.005, f"Esperado ~0.3333, obtido {cv_bi}"
    print(f"  [OK] Núcleo bimodal (OD 1.0 e 2.0): CV_OD={cv_bi:.4f} (teórico = 0.3333)")


def test_perinuclear_halo():
    print("\n== 3. Teste sintético: Halo Perinuclear (D7) ==")
    h, w = 100, 100
    i0 = 200.0
    cyto_poly = _rect_poly(10, 10, 90, 90)
    nuc_poly = _rect_poly(40, 40, 60, 60)

    # 3a. Citoplasma uniforme (I=120) -> Hal = 1.0
    patch_uni = np.full((h, w, 3), 200, dtype=np.uint8)
    cel_tmp = Cel(patch_uni, (0, 0), cyto_poly, [nuc_poly], mpp=0)
    patch_uni[cel_tmp.cell_mask, 0] = 120
    patch_uni[cel_tmp.nuc_masks[0], 0] = 30
    cel_u = Cel(patch_uni, (0, 0), cyto_poly, [nuc_poly], mpp=0)
    hal_u = cel_u.perinuclear_halo(i0, 0, radius_px=5)
    assert abs(hal_u - 1.0) < 1e-12, f"Esperado Hal=1.0, obtido {hal_u}"
    print(f"  [OK] Citoplasma homogêneo: halo={hal_u:.4f} (esperado = 1.0000)")

    # 3b. Coilócito sintético: anel claro (I=180) e periferia mais densa (I=100)
    from skimage.morphology import dilation, disk
    dil = dilation(cel_tmp.nuc_masks[0], disk(5))
    ring = (dil & ~cel_tmp.nuc_masks[0]) & cel_tmp.cell_mask
    perif = cel_tmp.cell_mask & ~dil

    patch_koilo = np.full((h, w, 3), 200, dtype=np.uint8)
    patch_koilo[perif, 0] = 100
    patch_koilo[ring, 0] = 180
    patch_koilo[cel_tmp.nuc_masks[0], 0] = 25
    cel_k = Cel(patch_koilo, (0, 0), cyto_poly, [nuc_poly], mpp=0)
    hal_k = cel_k.perinuclear_halo(i0, 0, radius_px=5)
    expected_k = (-math.log10(180.0 / 200.0)) / (-math.log10(100.0 / 200.0))
    assert abs(hal_k - expected_k) < 1e-6 and hal_k < 0.90
    print(f"  [OK] Coilócito sintético (anel claro I=180 vs periferia I=100): "
          f"halo={hal_k:.4f} (teórico={expected_k:.4f} < 0.90)")

    # 3c. Gradiente centrípeto (halo escuro / espalhamento perinuclear: anel I=80, periferia I=150)
    patch_dark = np.full((h, w, 3), 200, dtype=np.uint8)
    patch_dark[perif, 0] = 150
    patch_dark[ring, 0] = 80
    patch_dark[cel_tmp.nuc_masks[0], 0] = 25
    cel_d = Cel(patch_dark, (0, 0), cyto_poly, [nuc_poly], mpp=0)
    hal_d = cel_d.perinuclear_halo(i0, 0, radius_px=5)
    expected_d = (-math.log10(80.0 / 200.0)) / (-math.log10(150.0 / 200.0))
    assert abs(hal_d - expected_d) < 1e-6 and hal_d > 1.0
    print(f"  [OK] Gradiente perinuclear denso (anel I=80 vs periferia I=150): "
          f"halo={hal_d:.4f} (teórico={expected_d:.4f} > 1.0)")


def test_new_features():
    print("\n== 4. Teste de convenções (alerta mpp, canal de OD e M6 ponderado) ==")
    h, w = 60, 60
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = 200  # fundo R=200
    img[:, :, 1] = 150  # fundo G=150
    img[:, :, 2] = 100  # fundo B=100
    img[20:40, 20:40, 0] = 20   # núcleo R=20  -> OD_red = 1.0
    img[20:40, 20:40, 1] = 75   # núcleo G=75  -> OD_green = -log10(75/150) = 0.30103
    img[20:40, 20:40, 2] = 50   # núcleo B=50  -> OD_blue = -log10(50/100) = 0.30103

    with tempfile.TemporaryDirectory() as tmp:
        img_p = Path(tmp) / "synth.png"
        lbl_p = Path(tmp) / "synth.txt"
        Image.fromarray(img).save(img_p)
        lbl_p.write_text(
            "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
            "1 0.35 0.35 0.65 0.35 0.65 0.65 0.35 0.65\n",
            encoding="utf-8",
        )

        # 4a. Alerta de mpp=0
        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always")
            p_warn = Patch(img_p, lbl_p, (0, 0), mpp=0, confidence=0.6)
            assert any("mpp not provided" in str(x.message) for x in w_rec), "Esperava UserWarning"
        with warnings.catch_warnings(record=True) as w_rec2:
            warnings.simplefilter("always")
            Patch(img_p, lbl_p, (0, 0), mpp=0, confidence=0.6, warn_no_mpp=False)
            assert not any("mpp not provided" in str(x.message) for x in w_rec2)
        print("  [OK] UserWarning emitido quando mpp=0 (e suprimível com warn_no_mpp=False)")

        # 4b. M6 ponderado pela confiança
        cells, _, cyto_rows, _ = p_warn.collect(i0=p_warn.estimate_i0())
        assert cyto_rows[0]["n_nuc"] == 1
        assert abs(cyto_rows[0]["n_nuc_w"] - 0.6) < 1e-9
        print(f"  [OK] M6 ponderado: n_nuc={cyto_rows[0]['n_nuc']}, "
              f"confidence=0.6 -> n_nuc_w={cyto_rows[0]['n_nuc_w']:.2f}")

        # 4c. Seleção de canal (red, green, gray)
        p_red = Patch(img_p, lbl_p, (0, 0), mpp=0.25, intensity_channel="red")
        p_grn = Patch(img_p, lbl_p, (0, 0), mpp=0.25, intensity_channel="green")
        p_gry = Patch(img_p, lbl_p, (0, 0), mpp=0.25, intensity_channel="gray")
        _, _, _, nr_red = p_red.collect(i0=p_red.estimate_i0())
        _, _, _, nr_grn = p_grn.collect(i0=p_grn.estimate_i0())
        _, _, _, nr_gry = p_gry.collect(i0=p_gry.estimate_i0())
        assert abs(nr_red[0]["od"] - 1.0) < 1e-6
        assert abs(nr_grn[0]["od"] - math.log10(2.0)) < 1e-6
        assert 0.3 < nr_gry[0]["od"] < 1.0
        print(f"  [OK] Canais de OD: red={nr_red[0]['od']:.4f}, "
              f"green={nr_grn[0]['od']:.4f}, gray={nr_gry[0]['od']:.4f}")


if __name__ == "__main__":
    test_entropy()
    test_optical_density()
    test_perinuclear_halo()
    test_new_features()
    print("\nTodos os testes sintéticos passaram com sucesso!")

