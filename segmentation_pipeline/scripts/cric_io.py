"""Utilitários compartilhados de leitura e conversão do dataset CRIC Cervix.

Centraliza o carregamento dos CSVs de segmentação do CRIC, a seleção estratificada
determinística, a conversão de polígonos para o formato YOLO-seg e a serialização
de tipos NumPy — sem acoplar os scripts utilitários aos testes nem ao `motor_xai`.
"""

from pathlib import Path
import math
import os

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CRIC_DIR = Path(os.environ.get("CRIC_DIR", str(ROOT / "cric-export"))).expanduser()
CRIC_MPP = 0.228  # resolução declarada pelos autores da UFOP para as 400 imagens (1376x1020 px)
CLASS_ORDER = ["Normal", "ASC-US", "LSIL", "ASC-H", "HSIL", "Invasive Carcinoma"]
SEVERITY = {c: i for i, c in enumerate(CLASS_ORDER)}  # escala ordinal de gravidade
HIGH_GRADE = {"ASC-H", "HSIL", "Invasive Carcinoma"}


def load_cric_polygons(cric_dir: Path = CRIC_DIR):
    """Carrega os polígonos de citoplasma e núcleo do CRIC.

    Lê `cytoplasm-segmentations.csv` e `nucleus-segmentations.csv`, mantendo `cell_id`
    e a classe `bethesda_system` oficial.

    Observação: `nucleus-segmentations.csv` tem uma coluna vazia extra entre `cell_id`
    e `bethesda_system` nas linhas de dados (o cabeçalho tem 7 colunas e os dados 8).
    """
    cric_dir = Path(cric_dir)
    cyto_csv = cric_dir / "cytoplasm-segmentations.csv"
    nuc_csv = cric_dir / "nucleus-segmentations.csv"
    if not cyto_csv.is_file() or not nuc_csv.is_file():
        raise FileNotFoundError(
            f"Dataset CRIC não encontrado em '{cric_dir}'. "
            "Coloque os arquivos em 'segmentation_pipeline/cric-export/' ou defina a variável "
            "de ambiente CRIC_DIR apontando para a pasta do dataset."
        )
    print("-> Carregando polígonos de cytoplasm-segmentations.csv e nucleus-segmentations.csv...")
    cyto_df = pd.read_csv(
        cyto_csv,
        usecols=["image_filename", "cell_id", "bethesda_system", "x", "y"],
    )
    nuc_df = pd.read_csv(
        nuc_csv,
        names=[
            "image_id",
            "image_filename",
            "image_doi",
            "cell_id",
            "_empty",
            "bethesda_system",
            "x",
            "y",
        ],
        skiprows=1,
        usecols=["image_filename", "cell_id", "bethesda_system", "x", "y"],
    )
    return cyto_df, nuc_df


def select_stratified_images(
    cyto_df: pd.DataFrame, target_total=40, cric_dir: Path = CRIC_DIR
) -> list:
    """Seleção estratificada determinística (sem aleatoriedade => reprodutível).

    Para cada classe Bethesda as imagens são ordenadas pela quantidade de células daquela
    classe (decrescente; desempate pelo nome do arquivo). As classes são percorridas em
    rodízio, da mais rara para a mais comum, e a cada volta a próxima imagem ainda não
    escolhida de cada classe é adicionada, até atingir `target_total`. `target_total=None`
    devolve todas as imagens.
    """
    existing_pngs = {p.name for p in Path(cric_dir).glob("*.png")}
    meta = cyto_df[cyto_df["image_filename"].isin(existing_pngs)].drop_duplicates(
        subset=["image_filename", "cell_id"]
    )
    if target_total is None:
        return sorted(meta["image_filename"].unique())

    rare_first = meta["bethesda_system"].value_counts().sort_values().index.tolist()
    queues = {}
    for cls_name in rare_first:
        counts = (
            meta[meta["bethesda_system"] == cls_name]
            .groupby("image_filename")["cell_id"]
            .count()
            .reset_index()
        )
        counts = counts.sort_values(["cell_id", "image_filename"], ascending=[False, True])
        queues[cls_name] = counts["image_filename"].tolist()

    selected = []
    while len(selected) < target_total and any(queues.values()):
        for cls_name in rare_first:
            q = queues[cls_name]
            while q and q[0] in selected:
                q.pop(0)
            if q and len(selected) < target_total:
                selected.append(q.pop(0))
    return selected


def write_yolo_label_file(label_path: Path, img_cyto, img_nuc, width, height):
    """Converte os polígonos do CRIC para o formato de label lido por `Patch.load_polygons`.

    Uma linha por polígono, coordenadas normalizadas em [0, 1]:
        0 x1/W y1/H x2/W y2/H ...   (citoplasma)
        1 x1/W y1/H x2/W y2/H ...   (núcleo)

    Retorna `(gt_nuclei, gt_cytos)` com `cell_id`, classe e centroide (em pixels).
    """
    lines, gt_nuclei, gt_cytos = [], [], []

    for cell_id, grp in img_cyto.groupby("cell_id", sort=False):
        raw_x = grp["x"].to_numpy(dtype=float)
        raw_y = grp["y"].to_numpy(dtype=float)
        if len(raw_x) < 3:
            continue
        lines.append(
            "0 " + " ".join(f"{x / width:.6f} {y / height:.6f}" for x, y in zip(raw_x, raw_y))
        )
        gt_cytos.append(
            {
                "cell_id": int(cell_id),
                "bethesda_system": str(grp["bethesda_system"].iloc[0]),
                "gt_cx": float(raw_x.mean()),
                "gt_cy": float(raw_y.mean()),
            }
        )

    for cell_id, grp in img_nuc.groupby("cell_id", sort=False):
        raw_x = grp["x"].to_numpy(dtype=float)
        raw_y = grp["y"].to_numpy(dtype=float)
        if len(raw_x) < 3:
            continue
        lines.append(
            "1 " + " ".join(f"{x / width:.6f} {y / height:.6f}" for x, y in zip(raw_x, raw_y))
        )
        gt_nuclei.append(
            {
                "cell_id": int(cell_id),
                "bethesda_system": str(grp["bethesda_system"].iloc[0]),
                "gt_nx": float(raw_x.mean()),
                "gt_ny": float(raw_y.mean()),
            }
        )

    Path(label_path).write_text("\n".join(lines), encoding="utf-8")
    return pd.DataFrame(gt_nuclei), pd.DataFrame(gt_cytos)


def to_builtin(obj):
    """Converte tipos NumPy para tipos nativos Python (serialização JSON)."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj
