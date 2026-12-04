"""
Plota segmentações no formato YOLO-seg (exportado do Label Studio).

Cada linha do .txt: `classe x1 y1 x2 y2 ... xn yn`, com coordenadas
normalizadas em [0, 1] relativas à largura/altura da imagem.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

DATA_DIR = Path(__file__).parent / "data" / "segmentation-sample"
OUTPUT_DIR = Path(__file__).parent / "data" / "segmentations"
CLASSES = (DATA_DIR / "classes.txt").read_text().split()  # ['cytoplasm', 'nuclei']
COLORS = {0: "lime", 1: "magenta"}


def load_polygons(label_path, width, height):
    """Lê o .txt e retorna lista de (classe, array Nx2 em pixels)."""
    polygons = []
    for line in Path(label_path).read_text().splitlines():
        values = line.split()
        if len(values) < 7:  # classe + pelo menos 3 pontos
            continue
        cls = int(values[0])
        pts = np.array(values[1:], dtype=float).reshape(-1, 2)
        pts[:, 0] *= width
        pts[:, 1] *= height
        polygons.append((cls, pts))
    return polygons


def plot_segmentation(image_path, label_path, ax=None, fill_alpha=0.25):
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    polygons = load_polygons(label_path, width, height)

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(image)

    for cls, pts in polygons:
        color = COLORS.get(cls, "yellow")
        ax.add_patch(Polygon(pts, closed=True, fill=True, facecolor=color,
                             alpha=fill_alpha, edgecolor="none"))
        ax.add_patch(Polygon(pts, closed=True, fill=False,
                             edgecolor=color, linewidth=1.2))

    # Legenda com contagem por classe
    for cls_id, name in enumerate(CLASSES):
        n = sum(1 for c, _ in polygons if c == cls_id)
        ax.plot([], [], color=COLORS.get(cls_id, "yellow"), lw=3, label=f"{name} ({n})")
    ax.legend(loc="upper right")
    ax.set_title(Path(image_path).name)
    ax.axis("off")
    return ax


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for image_path in sorted((DATA_DIR / "images").glob("*.jpg")):
        label_path = DATA_DIR / "labels" / f"{image_path.stem}.txt"
        if not label_path.exists():
            print(f"Sem label para {image_path.name}")
            continue
        plot_segmentation(image_path, label_path)
        plt.tight_layout()
        out_path = OUTPUT_DIR / f"{image_path.stem}_overlay.png"
        plt.savefig(out_path, dpi=150)
        print(f"Salvo em {out_path}")
        plt.show()
        plt.close()
