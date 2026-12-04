import extract as ex
import os
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt


DATA_DIR = Path(__file__).parent / "data" / "segmentation-sample"
OUTPUT_DIR = Path(__file__).parent / "data" / "segmentations"
CAPTION_DIR = Path(__file__).parent / "data" / "segmentations-w-caption"
CLASSES = (DATA_DIR / "classes.txt").read_text().split()  # ['cytoplasm', 'nuclei']
COLORS = {0: "lime", 1: "magenta"}




if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for image_path in sorted((DATA_DIR / "images").glob("*.jpg")):
        label_path = DATA_DIR / "labels" / f"{image_path.stem}.txt"
        if not label_path.exists():
            print(f"Sem label para {image_path.name}")
            continue
        patch = ex.Patch(image_path, label_path, (0,0))
        out_path = CAPTION_DIR / f"{image_path.stem}_caption.png"
        patch.plot_segmentation(save_path=out_path)
        print(f"Salvo em {out_path}")
        plt.close("all")
        html_path = CAPTION_DIR / f"{image_path.stem}_interactive.html"
        patch.plot_interactive(save_path=html_path)  # show=True abre no navegador
        print(f"Salvo em {html_path}")

        # Exporta o JSON de morfometria no formato do motor_xai e executa o motor de regras
        json_in_path = CAPTION_DIR / f"{image_path.stem}_morfometria.json"
        laudo_out_path = CAPTION_DIR / f"{image_path.stem}_laudo_bethesda.json"
        report = patch.evaluate_bethesda(
            save_input_json=json_in_path,
            save_report_json=laudo_out_path,
        )
        print(f"JSON de morfometria salvo em {json_in_path}")
        print(f"Laudo Bethesda salvo em {laudo_out_path} -> {report.interpretation.bethesda_categories}")
