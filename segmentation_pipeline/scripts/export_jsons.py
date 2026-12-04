"""
Exporta os JSONs (SlideInputData) gerados por `Patch.to_json()` para uma pasta, um arquivo por
imagem do CRIC Cervix, prontos para serem enviados ao motor_xai / outro ambiente.

Uso:
    python scripts/export_jsons.py                         # todas as 400 imagens -> jsons_exportados/
    python scripts/export_jsons.py --out pasta             # pasta de saída customizada
    python scripts/export_jsons.py --images a.png b.png    # apenas algumas imagens
    python scripts/export_jsons.py --n-images 40           # amostra estratificada (a do teste de sanidade)
    python scripts/export_jsons.py --mpp 0.228             # calibração oficial UFOP/CRIC (0.228 µm/px)
    python scripts/export_jsons.py --mpp 0                 # sem calibração (medidas em pixels)
"""
from pathlib import Path
import argparse
import json
import sys
import tempfile

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extract import Patch
from scripts.cric_io import (
    CRIC_DIR,
    CRIC_MPP,
    load_cric_polygons,
    select_stratified_images,
    to_builtin,
    write_yolo_label_file,
)


def export_jsons(images=None, n_images=None, out_dir="jsons_exportados", mpp=CRIC_MPP):
    cyto_df, nuc_df = load_cric_polygons()
    if images:
        selected = [i if i.endswith(".png") else f"{i}.png" for i in images]
    else:
        selected = select_stratified_images(cyto_df, n_images)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for k, fname in enumerate(selected, 1):
            stem = Path(fname).stem
            img_path = CRIC_DIR / fname
            with Image.open(img_path) as im:
                width, height = im.size
            lbl = Path(tmp) / f"{stem}.txt"
            write_yolo_label_file(
                lbl,
                cyto_df[cyto_df["image_filename"] == fname],
                nuc_df[nuc_df["image_filename"] == fname],
                width,
                height,
            )
            patch = Patch(
                image_path=img_path,
                label_path=lbl,
                coords=(0, 0),
                mpp=mpp,
                confidence=1.0,
                quality_checks=True,
                warn_no_mpp=(mpp == 0),
            )
            payload = patch.to_json(slide_id=stem, i0=patch.estimate_i0())
            (out_dir / f"{stem}.json").write_text(
                json.dumps(to_builtin(payload), indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"[{k}/{len(selected)}] {stem}.json")
    print(f"\nJSONs salvos em: {out_dir.resolve()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="jsons_exportados")
    ap.add_argument("--images", nargs="*")
    ap.add_argument("--n-images", type=int, default=None)
    ap.add_argument(
        "--mpp", type=float, default=CRIC_MPP, help="µm/pixel (padrão CRIC UFOP: 0.228; 0 = pixels)"
    )
    a = ap.parse_args()
    export_jsons(a.images, a.n_images, a.out, a.mpp)
