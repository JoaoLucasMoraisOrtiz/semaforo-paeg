"""Salva recortes dos erros do detector para olhar à mão: falsos positivos e semáforos perdidos.

Responde perguntas que a métrica sozinha não responde, por exemplo: os "falsos positivos" do dia
são erros do modelo ou semáforos reais que o gabarito do LISA não anotou?

Cada recorte mostra a região em volta da caixa (contexto), com a caixa desenhada:
  vermelho = falso positivo (detecção sem par no gabarito)
  azul     = semáforo do gabarito que ninguém encontrou (falso negativo)
Os recortes são montados em pranchas (grades) em resultados/erros_<nome>_<divisão>/.

Exemplo:
  python inspecionar_erros.py --model runs/detect/train/weights/best.pt --split test_day --name lisa
"""
import argparse
import os
import random

import cv2
import numpy as np

from eval_metrics import match
from evaluate import read_labels, image_list

TILE = 200


def crop_with_context(img, box, color, label):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    side = max(x2 - x1, y2 - y1) * 3 + 40           # janela com o triplo do tamanho da caixa
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    X1, Y1 = max(0, cx - side // 2), max(0, cy - side // 2)
    X2, Y2 = min(w, X1 + side), min(h, Y1 + side)
    view = img[Y1:Y2, X1:X2].copy()
    cv2.rectangle(view, (x1 - X1, y1 - Y1), (x2 - X1, y2 - Y1), color, 2)
    tile = cv2.resize(view, (TILE, TILE))
    cv2.putText(tile, label, (4, TILE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    cv2.putText(tile, label, (4, TILE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return tile


def save_sheets(tiles, out_dir, prefix, cols=8, rows=5):
    per = cols * rows
    for s in range(0, len(tiles), per):
        chunk = tiles[s:s + per]
        chunk += [np.zeros((TILE, TILE, 3), np.uint8)] * (per - len(chunk))
        grid = np.vstack([np.hstack(chunk[r * cols:(r + 1) * cols]) for r in range(rows)])
        cv2.imwrite(os.path.join(out_dir, f"{prefix}_{s // per + 1:02d}.jpg"), grid)


def main():
    p = argparse.ArgumentParser(description="Recortes dos erros do detector no teste do LISA")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="data/detection_dataset")
    p.add_argument("--split", default="test_day")
    p.add_argument("--conf", type=float, default=0.3, help="Mesma confiança do ponto de operação")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-images", type=int, default=400, help="Imagens sorteadas da divisão")
    p.add_argument("--per-type", type=int, default=80, help="Máximo de recortes de cada tipo")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from ultralytics import RTDETR
    model = RTDETR(args.model)
    names = model.names
    light_ids = [c for c, n in names.items() if n in {"Green", "Red", "Yellow", "traffic light"}]

    paths = image_list(args.data, args.split, 0, 1)
    random.Random(args.seed).shuffle(paths)
    paths = paths[:args.max_images]

    fp_tiles, fn_tiles = [], []
    for path in paths:
        img = cv2.imread(path)
        h, w = img.shape[:2]
        label = os.path.join(args.data, args.split, "labels", os.path.splitext(os.path.basename(path))[0] + ".txt")
        gt_boxes, gt_colors = read_labels(label, w, h)
        res = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=args.device,
                            classes=light_ids, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy().tolist() if res.boxes is not None else []
        scores = res.boxes.conf.cpu().numpy().tolist() if res.boxes is not None else []
        classes = res.boxes.cls.int().cpu().tolist() if res.boxes is not None else []
        assigned = match(boxes, scores, gt_boxes, args.iou)
        found = set(int(g) for g in assigned if g >= 0)
        for b, s, c, g in zip(boxes, scores, classes, assigned):
            if g < 0 and len(fp_tiles) < args.per_type:
                fp_tiles.append(crop_with_context(img, b, (0, 0, 255), f"FP {names[c]} {s:.2f}"))
        for i, (b, col) in enumerate(zip(gt_boxes, gt_colors)):
            if i not in found and len(fn_tiles) < args.per_type:
                fn_tiles.append(crop_with_context(img, b, (255, 0, 0), f"FN {col} h={int(b[3] - b[1])}px"))
        if len(fp_tiles) >= args.per_type and len(fn_tiles) >= args.per_type:
            break

    out_dir = os.path.join("resultados", f"erros_{args.name}_{args.split}")
    os.makedirs(out_dir, exist_ok=True)
    save_sheets(fp_tiles, out_dir, "falsos_positivos")
    save_sheets(fn_tiles, out_dir, "perdidos")
    print(f"{len(fp_tiles)} falsos positivos e {len(fn_tiles)} perdidos salvos em {out_dir}/")


if __name__ == "__main__":
    main()
