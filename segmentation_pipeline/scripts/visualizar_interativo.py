"""
Visualizador interativo: escolha um dataset, veja as imagens disponíveis e plote a escolhida
com `Patch.plot_interactive` (zoom/pan e métricas ao passar o mouse).

Uso:
    python scripts/visualizar_interativo.py                                  # menu interativo
    python scripts/visualizar_interativo.py --dataset cric --image 008df697  # direto (prefixo do nome)
    python scripts/visualizar_interativo.py --dataset cric --image 008df697 --no-show --save saida.html
"""
from pathlib import Path
import argparse
import sys
import tempfile

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extract import Patch
from scripts.cric_io import CRIC_DIR, CRIC_MPP, load_cric_polygons, write_yolo_label_file

SAMPLE_DIR = ROOT / "data" / "segmentation-sample"
HTML_DIR = ROOT / "data" / "visualizacoes"
PAGE = 20


# ---------------------------------------------------------------- datasets
def list_cric():
    """Retorna lista de dicts {name, path, info} das imagens do CRIC com segmentação."""
    cyto = pd.read_csv(
        CRIC_DIR / "cytoplasm-segmentations.csv",
        usecols=["image_filename", "cell_id", "bethesda_system"],
    ).drop_duplicates(["image_filename", "cell_id"])
    items = []
    for fname, g in cyto.groupby("image_filename"):
        path = CRIC_DIR / fname
        if not path.exists():
            continue
        classes = ", ".join(f"{k}:{v}" for k, v in g["bethesda_system"].value_counts().items())
        items.append({"name": fname, "path": path, "info": f"{len(g)} células ({classes})"})
    return items


def list_sample():
    items = []
    for p in sorted((SAMPLE_DIR / "images").glob("*.jpg")):
        lbl = SAMPLE_DIR / "labels" / f"{p.stem}.txt"
        if lbl.exists():
            n = sum(1 for _ in lbl.read_text().splitlines() if _.strip())
            items.append({"name": p.name, "path": p, "label": lbl, "info": f"{n} polígonos"})
    return items


DATASETS = {
    "cric": ("CRIC Cervix (cric-export/)", list_cric),
    "sample": ("Sample YOLO (data/segmentation-sample/)", list_sample),
}


def build_cric_label(item, tmpdir):
    """Gera o label YOLO temporário a partir dos CSVs do CRIC."""
    if not hasattr(build_cric_label, "dfs"):
        build_cric_label.dfs = load_cric_polygons()
    cyto, nuc = build_cric_label.dfs
    with Image.open(item["path"]) as im:
        w, h = im.size
    lbl = Path(tmpdir) / f"{item['path'].stem}.txt"
    write_yolo_label_file(
        lbl,
        cyto[cyto["image_filename"] == item["name"]],
        nuc[nuc["image_filename"] == item["name"]],
        w,
        h,
    )
    return lbl


def plot(dataset, item, show=True, save=None, mpp=CRIC_MPP):
    with tempfile.TemporaryDirectory() as tmp:
        label = item.get("label") or build_cric_label(item, tmp)
        patch = Patch(
            image_path=item["path"],
            label_path=label,
            coords=(0, 0),
            mpp=mpp,
            confidence=1.0,
            quality_checks=True,
            warn_no_mpp=(mpp == 0),
        )
        save = save or HTML_DIR / f"{item['path'].stem}_interactive.html"
        print(f"-> Gerando gráfico interativo de {item['name']} ...")
        patch.plot_interactive(save_path=save, i0=patch.estimate_i0(), show=show)
        print(f"HTML salvo em: {Path(save).resolve()}")


# ---------------------------------------------------------------- menu
def choose_dataset():
    keys = list(DATASETS)
    print("\nDatasets disponíveis:")
    for i, k in enumerate(keys, 1):
        print(f"  {i}) {DATASETS[k][0]}")
    while True:
        s = input("Escolha o dataset (número, ou 'q' para sair): ").strip().lower()
        if s == "q":
            return None
        if s.isdigit() and 1 <= int(s) <= len(keys):
            return keys[int(s) - 1]


def choose_image(items):
    flt, page = "", 0
    while True:
        shown = [
            (i, it)
            for i, it in enumerate(items, 1)
            if flt in it["name"].lower() or flt in it["info"].lower()
        ]
        pages = max(1, -(-len(shown) // PAGE))
        page = min(page, pages - 1)
        print(
            f"\nImagens ({len(shown)} de {len(items)}) — página {page + 1}/{pages}"
            + (f" — filtro: '{flt}'" if flt else "")
        )
        for i, it in shown[page * PAGE : (page + 1) * PAGE]:
            print(f"  {i:>4}) {it['name']}  [{it['info']}]")
        s = (
            input(
                "Número da imagem | n=próxima | p=anterior | /texto=filtrar (ex: /hsil) "
                "| /=limpar | b=voltar: "
            )
            .strip()
            .lower()
        )
        if s == "b":
            return None
        if s == "n":
            page = (page + 1) % pages
        elif s == "p":
            page = (page - 1) % pages
        elif s.startswith("/"):
            flt, page = s[1:].strip(), 0
        elif s.isdigit() and 1 <= int(s) <= len(items):
            return items[int(s) - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", choices=list(DATASETS))
    ap.add_argument("--image", help="nome (ou prefixo) da imagem")
    ap.add_argument("--save", help="caminho do HTML de saída")
    ap.add_argument("--no-show", action="store_true", help="só salva o HTML, não abre o navegador")
    ap.add_argument(
        "--mpp", type=float, default=CRIC_MPP, help="µm/pixel (padrão CRIC UFOP: 0.228; 0 = pixels)"
    )
    a = ap.parse_args()

    if a.dataset and a.image:
        items = DATASETS[a.dataset][1]()
        match = [it for it in items if it["name"].startswith(a.image)]
        if not match:
            raise SystemExit(f"Imagem '{a.image}' não encontrada em {a.dataset}.")
        plot(a.dataset, match[0], show=not a.no_show, save=a.save, mpp=a.mpp)
        return

    while True:
        ds = a.dataset or choose_dataset()
        if ds is None:
            break
        items = DATASETS[ds][1]()
        if not items:
            print("Nenhuma imagem encontrada nesse dataset.")
            continue
        while True:
            item = choose_image(items)
            if item is None:
                break
            plot(ds, item, show=not a.no_show, save=a.save, mpp=a.mpp)
            if input("Plotar outra imagem deste dataset? [S/n]: ").strip().lower() == "n":
                break
        if a.dataset:
            break


if __name__ == "__main__":
    main()
