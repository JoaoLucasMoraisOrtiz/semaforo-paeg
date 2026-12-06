"""Métricas de detecção sem dependência do Ultralytics (testáveis isoladamente).

Convenções:
- caixas em pixels (x1, y1, x2, y2);
- uma detecção é acerto (TP) se tiver IoU >= limiar com uma caixa do gabarito ainda não
  usada; cada caixa do gabarito só pode ser casada uma vez (as outras viram falso positivo);
- AP com interpolação em todos os pontos (área sob a curva precisão x recall, com a
  precisão tornada monotônica), como no PASCAL VOC 2010+ e no COCO a um único IoU.
"""
from collections import Counter

import numpy as np

COLORS = ("Green", "Red", "Yellow")
SIZE_BINS = ((0, 20, "pequeno (<20 px)"), (20, 40, "medio (20-40 px)"), (40, 1e9, "grande (>=40 px)"))


def iou_matrix(a, b):
    """IoU entre todas as caixas de a (N x 4) e b (M x 4)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match(det_boxes, det_scores, gt_boxes, iou_thr=0.5):
    """Casamento guloso por confiança. Devolve, para cada detecção (na ordem original),
    o índice da caixa do gabarito casada ou -1."""
    det_boxes = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
    assigned = np.full(len(det_boxes), -1)
    if len(det_boxes) == 0 or len(gt_boxes) == 0:
        return assigned
    ious = iou_matrix(det_boxes, gt_boxes)
    used = np.zeros(ious.shape[1], dtype=bool)
    for d in np.argsort(-np.asarray(det_scores, dtype=float), kind="stable"):
        candidates = np.where(~used & (ious[d] >= iou_thr))[0]
        if len(candidates):
            g = candidates[np.argmax(ious[d, candidates])]
            used[g] = True
            assigned[d] = g
    return assigned


def average_precision(scores, is_tp, n_gt):
    """AP a partir de todas as detecções (de todas as imagens) de uma classe."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    tp = np.asarray(is_tp, dtype=float)[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(1 - tp)
    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)
    mrec = np.concatenate(([0.0], recall, [recall[-1]]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    steps = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[steps + 1] - mrec[steps]) * mpre[steps + 1]))


def size_index(gt_box):
    """Índice da faixa de tamanho (0 pequeno, 1 médio, 2 grande) pela altura da caixa."""
    h = gt_box[3] - gt_box[1]
    for i, (lo, hi, _) in enumerate(SIZE_BINS):
        if lo <= h < hi:
            return i
    return len(SIZE_BINS) - 1


def size_bin(gt_box):
    return SIZE_BINS[size_index(gt_box)][2]


def image_record(gt_boxes, gt_colors, det_boxes, det_scores, det_colors, iou_thr=0.5, conf_op=0.3, image=None):
    """Resultado de UMA imagem, já casado com o gabarito.

    O casamento detecção x gabarito só depende da própria imagem. Por isso dá para casar
    uma vez, guardar este registro e depois recalcular as métricas para qualquer conjunto
    de imagens (é o que o bootstrap faz, sorteando imagens milhares de vezes).
    """
    det_boxes = [list(map(float, b)) for b in det_boxes]
    det_scores = [float(s) for s in det_scores]
    # 1) Detecção sem olhar a cor
    tp_any = match(det_boxes, det_scores, gt_boxes, iou_thr) >= 0
    # 2) Detecção + cor: cada cor casada só com o gabarito da mesma cor
    tp_color = np.zeros(len(det_boxes), dtype=bool)
    for c in COLORS:
        d_idx = [i for i, col in enumerate(det_colors) if col == c]
        g_idx = [i for i, col in enumerate(gt_colors) if col == c]
        sub = match([det_boxes[i] for i in d_idx], [det_scores[i] for i in d_idx],
                    [gt_boxes[i] for i in g_idx], iou_thr)
        for k, i in enumerate(d_idx):
            tp_color[i] = sub[k] >= 0
    # 3) Ponto de operação (confiança >= conf_op), como o pipeline de vídeo usa
    keep = [i for i, s in enumerate(det_scores) if s >= conf_op]
    op_assigned = match([det_boxes[i] for i in keep], [det_scores[i] for i in keep], gt_boxes, iou_thr)
    op_pairs, op_fp = [], 0
    for k, g in zip(keep, op_assigned):
        if g >= 0:
            op_pairs.append([gt_colors[g], det_colors[k], size_index(gt_boxes[g])])
        else:
            op_fp += 1
    return {
        "image": image,
        "gt_colors": list(gt_colors),
        "gt_sizes": [size_index(g) for g in gt_boxes],
        "scores": [round(s, 6) for s in det_scores],
        "tp_any": tp_any.astype(int).tolist(),
        "colors": list(det_colors),
        "tp_color": tp_color.astype(int).tolist(),
        "op_fp": op_fp,
        "op_pairs": op_pairs,          # [cor real, cor prevista, faixa de tamanho] de cada acerto
    }


def summarize(records, conf_op=0.3):
    """Métricas de um conjunto de imagens a partir dos registros de image_record."""
    scores, tp_any, colors, tp_color = [], [], [], []
    n_gt_color, gt_by_size = Counter(), Counter()
    confusion, found_by_size = Counter(), Counter()
    op_fp = 0
    for r in records:
        scores += r["scores"]
        tp_any += r["tp_any"]
        colors += r["colors"]
        tp_color += r["tp_color"]
        n_gt_color.update(r["gt_colors"])
        gt_by_size.update(SIZE_BINS[s][2] for s in r["gt_sizes"])
        op_fp += r["op_fp"]
        for g, p, s in r["op_pairs"]:
            confusion[(g, p)] += 1
            found_by_size[SIZE_BINS[s][2]] += 1
    n_gt = sum(n_gt_color.values())
    scores, tp_any, tp_color = np.array(scores, dtype=float), np.array(tp_any), np.array(tp_color)
    colors = np.array(colors, dtype=object)
    ap_color = {}
    for c in COLORS:
        m = colors == c
        ap_color[c] = average_precision(scores[m], tp_color[m], n_gt_color[c])
    valid = [v for v in ap_color.values() if not np.isnan(v)]
    op_tp = sum(confusion.values())
    correct = sum(n for (g, p), n in confusion.items() if g == p)
    return {
        "images": len(records),
        "gt_boxes": n_gt,
        "gt_by_color": dict(n_gt_color),
        "ap50_detection_any_color": average_precision(scores, tp_any, n_gt),
        "ap50_by_color": ap_color,
        "map50_color": float(np.mean(valid)) if valid else float("nan"),
        "operating_point": {
            "conf": conf_op,
            "precision": op_tp / (op_tp + op_fp) if op_tp + op_fp else float("nan"),
            "recall": op_tp / n_gt if n_gt else float("nan"),
            "color_accuracy_on_matched": correct / op_tp if op_tp else float("nan"),
            "end_to_end_recall": correct / n_gt if n_gt else float("nan"),
            "recall_by_size": {name: (found_by_size[name] / gt_by_size[name] if gt_by_size[name] else float("nan"))
                               for _, _, name in SIZE_BINS},
            "gt_by_size": {name: gt_by_size[name] for _, _, name in SIZE_BINS},
            "confusion_real_x_pred": {f"{g}->{p}": n for (g, p), n in sorted(confusion.items())},
        },
    }


class Accumulator:
    """Junta as imagens uma a uma e calcula as métricas no fim.

    Cada imagem entra com o gabarito (caixas + cor) e as detecções (caixas, confiança,
    cor prevista). A cor prevista vem do modelo (se ele tiver classes de cor) ou do HSV.
    Os registros por imagem ficam em self.records (usados pelo bootstrap).
    """

    def __init__(self, iou_thr=0.5, conf_op=0.3):
        self.iou_thr = iou_thr
        self.conf_op = conf_op
        self.records = []

    @property
    def n_images(self):
        return len(self.records)

    def add(self, gt_boxes, gt_colors, det_boxes, det_scores, det_colors, image=None):
        self.records.append(image_record(gt_boxes, gt_colors, det_boxes, det_scores, det_colors,
                                         self.iou_thr, self.conf_op, image))

    def summary(self):
        return summarize(self.records, self.conf_op)
