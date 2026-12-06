"""Avalia um modelo nas imagens de teste do LISA (com gabarito), separando dia e noite.

Serve para comparar, nas MESMAS imagens e com a MESMA régua:
  - o RT-DETR pré-treinado no COCO (só sabe "traffic light") + cor por HSV;
  - o RT-DETR ajustado no LISA (classes Green/Red/Yellow);
  - versões exportadas (OpenVINO FP32/INT8), para medir quanto a otimização custa em acerto.

Métricas (ver eval_metrics.py e docs/avaliacao.md):
  - AP50 de detecção sem olhar a cor: o semáforo foi encontrado?
  - mAP50 por cor: encontrado E com a cor certa;
  - no ponto de operação do vídeo (confiança 0,3): precisão, recall, acerto de cor, recall por tamanho;
  - tempo por imagem (média, p50, p95);
  - IC 95% de cada métrica por bootstrap em blocos (ver bootstrap.py).

Além do relatório, salva resultados/registros_<nome>.json.gz: o resultado de cada imagem já
casado com o gabarito. Com ele, bootstrap.py recalcula ICs e compara dois modelos sem rodar
o modelo de novo.

Exemplos:
  python evaluate.py --model rtdetr-l.pt --name coco_hsv
  python evaluate.py --model runs/detect/train/weights/best.pt --name lisa
  python evaluate.py --model runs/detect/train/weights/best.pt --color hsv --name lisa_caixa_hsv_cor
  python evaluate.py --model runs/detect/lisa_960/weights/last.pt --imgsz 960 --splits val --name val_960
"""
import argparse
import datetime
import glob
import gzip
import json
import math
import os
import sys
import time

import cv2
import numpy as np

from color_hsv import get_traffic_light_color
from bootstrap import intervalos
from eval_metrics import COLORS, Accumulator
from tiling import predict_tiled

CLASS_NAMES = {0: "Green", 1: "Red", 2: "Yellow"}   # mesmas classes do conversor
LIGHT_NAMES = set(COLORS) | {"traffic light"}


def read_labels(label_path, w, h):
    boxes, colors = [], []
    if os.path.exists(label_path):
        with open(label_path) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) != 5:
                    continue
                cls, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
                boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
                colors.append(CLASS_NAMES[cls])
    return boxes, colors


def image_list(data_dir, split, max_images, every):
    paths = sorted(glob.glob(os.path.join(data_dir, split, "images", "*.jpg")) +
                   glob.glob(os.path.join(data_dir, split, "images", "*.png")))
    paths = paths[::every]
    return paths[:max_images] if max_images else paths


def fmt(x):
    return "  -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def main():
    p = argparse.ArgumentParser(description="Avaliação no teste do LISA (dia e noite separados)")
    p.add_argument("--model", required=True, help="Pesos .pt ou pasta/arquivo exportado (OpenVINO/ONNX)")
    p.add_argument("--name", required=True, help="Nome curto do experimento (vai no nome do arquivo de saída)")
    p.add_argument("--data", default="data/detection_dataset", help="Pasta gerada pelo convert_lisa_to_detection.py")
    p.add_argument("--splits", default="test_day,test_night")
    p.add_argument("--color", choices=["auto", "hsv"], default="auto",
                   help="auto: cor da classe do modelo quando existir, senão HSV; hsv: sempre HSV")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="cpu")
    p.add_argument("--conf-op", type=float, default=0.3, help="Confiança do ponto de operação (a mesma do vídeo)")
    p.add_argument("--iou", type=float, default=0.5, help="IoU mínimo para contar como acerto")
    p.add_argument("--max-images", type=int, default=0, help="Limita a quantidade de imagens por divisão (0 = todas)")
    p.add_argument("--every", type=int, default=1, help="Usa 1 a cada N imagens (avaliação mais rápida)")
    p.add_argument("--tiles", type=int, default=1,
                   help="Grade n x n de recortes ampliados, além da imagem inteira (1 = desligado; 2 = 4 recortes)")
    p.add_argument("--tile-overlap", type=float, default=0.2, help="Sobreposição entre recortes vizinhos")
    p.add_argument("--bootstrap", type=int, default=1000, help="Amostras bootstrap para o IC 95%% (0 = sem IC)")
    p.add_argument("--bloco", type=int, default=50, help="Imagens consecutivas por bloco no bootstrap")
    p.add_argument("--out", default="resultados")
    args = p.parse_args()

    from ultralytics import RTDETR  # import tardio: o resto do módulo roda sem Ultralytics
    model = RTDETR(args.model)
    names = model.names
    light_ids = [cid for cid, n in names.items() if n in LIGHT_NAMES]
    if not light_ids:
        sys.exit(f"O modelo não tem classe de semáforo: {names}")
    has_color_classes = any(names[c] in COLORS for c in light_ids)
    color_source = "modelo" if (has_color_classes and args.color == "auto") else "hsv"
    print(f"Modelo: {args.model} | classes de semáforo: {[names[c] for c in light_ids]} | cor: {color_source}")

    def predict_fn(image):
        res = model.predict(image, conf=0.01, imgsz=args.imgsz, device=args.device,
                            classes=light_ids, verbose=False)[0]
        if res.boxes is None or not len(res.boxes):
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
        return (res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                np.array(res.boxes.cls.int().cpu().tolist(), dtype=int))

    report = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(["python"] + sys.argv),
        "args": vars(args),
        "model_classes": {int(k): v for k, v in names.items()},
        "color_source": color_source,
        "splits": {},
    }
    registros = {}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        paths = image_list(args.data, split, args.max_images, args.every)
        if not paths:
            print(f"Aviso: nenhuma imagem em {args.data}/{split}/images")
            continue
        acc = Accumulator(iou_thr=args.iou, conf_op=args.conf_op)
        times = []
        for i, path in enumerate(paths):
            img = cv2.imread(path)
            h, w = img.shape[:2]
            label = os.path.join(args.data, split, "labels", os.path.splitext(os.path.basename(path))[0] + ".txt")
            gt_boxes, gt_colors = read_labels(label, w, h)
            t0 = time.perf_counter()
            # Confiança baixa para traçar a curva precisão x recall inteira; o ponto de
            # operação (conf_op) é aplicado depois, dentro do Accumulator.
            if args.tiles > 1:
                boxes, scores, classes = predict_tiled(predict_fn, img, n=args.tiles, overlap=args.tile_overlap)
            else:
                boxes, scores, classes = predict_fn(img)
            times.append(time.perf_counter() - t0)
            det_boxes, det_scores, det_colors = [], [], []
            for box, score, cls in zip(boxes, scores, classes):
                cls = int(cls)
                color = names[cls] if color_source == "modelo" else get_traffic_light_color(img, box)
                det_boxes.append([float(v) for v in box])
                det_scores.append(float(score))
                det_colors.append(color)
            acc.add(gt_boxes, gt_colors, det_boxes, det_scores, det_colors, image=os.path.basename(path))
            if (i + 1) % 200 == 0:
                print(f"  {split}: {i + 1}/{len(paths)} imagens")
        summary = acc.summary()
        ms = np.array(times[1:] or times) * 1000   # descarta a 1ª (aquecimento)
        summary["latency_ms"] = {"mean": round(float(ms.mean()), 1), "p50": round(float(np.percentile(ms, 50)), 1),
                                 "p95": round(float(np.percentile(ms, 95)), 1)}
        if args.bootstrap:
            summary["ic95"] = intervalos(acc.records, args.bloco, args.bootstrap)
        report["splits"][split] = summary
        registros[split] = acc.records

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"avaliacao_{args.name}.json")
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    reg_path = os.path.join(args.out, f"registros_{args.name}.json.gz")
    with gzip.open(reg_path, "wt", encoding="utf-8") as fh:
        json.dump({"name": args.name, "args": vars(args), "splits": registros}, fh, ensure_ascii=False)

    print(f"\n{'divisão':<11} {'imgs':>5} {'AP50 det':>9} {'mAP50 cor':>10} {'prec@op':>8} "
          f"{'rec@op':>7} {'cor ok':>7} {'ms p50':>7}")
    for split, s in report["splits"].items():
        op = s["operating_point"]
        print(f"{split:<11} {s['images']:>5} {fmt(s['ap50_detection_any_color']):>9} {fmt(s['map50_color']):>10} "
              f"{fmt(op['precision']):>8} {fmt(op['recall']):>7} {fmt(op['color_accuracy_on_matched']):>7} "
              f"{s['latency_ms']['p50']:>7}")
    for split, s in report["splits"].items():
        if "ic95" in s:
            m = s["ic95"]["metricas"]["e2e"]
            print(f"{split}: encontrado + cor certa = {m['valor']:.3f}, IC 95% [{m['ic95'][0]:.3f}, {m['ic95'][1]:.3f}]")
    print(f"\nRelatório completo: {out_path}\nRegistros por imagem: {reg_path}")


if __name__ == "__main__":
    main()
