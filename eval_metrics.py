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


def size_bin(gt_box):
    h = gt_box[3] - gt_box[1]
    for lo, hi, name in SIZE_BINS:
        if lo <= h < hi:
            return name
    return SIZE_BINS[-1][2]


class Accumulator:
    """Junta as detecções de várias imagens e calcula as métricas no fim.

    Cada imagem entra com o gabarito (caixas + cor) e as detecções (caixas, confiança,
    cor prevista). A cor prevista vem do modelo (se ele tiver classes de cor) ou do HSV.
    """

    def __init__(self, iou_thr=0.5, conf_op=0.3):
        self.iou_thr = iou_thr
        self.conf_op = conf_op
        self.agn_scores, self.agn_tp = [], []
        self.col_scores = {c: [] for c in COLORS}
        self.col_tp = {c: [] for c in COLORS}
        self.n_gt = 0
        self.n_gt_color = Counter()
        self.n_images = 0
        # ponto de operação (confiança >= conf_op), como o pipeline de vídeo usa
        self.op_tp = self.op_fp = 0
        self.op_confusion = Counter()       # (cor real, cor prevista) nos acertos
        self.op_found_by_size = Counter()
        self.gt_by_size = Counter()

    def add(self, gt_boxes, gt_colors, det_boxes, det_scores, det_colors):
        self.n_images += 1
        self.n_gt += len(gt_boxes)
        self.n_gt_color.update(gt_colors)
        for g in gt_boxes:
            self.gt_by_size[size_bin(g)] += 1

        # 1) Detecção sem olhar a cor (comparável entre COCO e LISA)
        assigned = match(det_boxes, det_scores, gt_boxes, self.iou_thr)
        self.agn_scores.extend(det_scores)
        self.agn_tp.extend((assigned >= 0).tolist())

        # 2) Detecção + cor: AP por cor, cada cor casada só com o gabarito da mesma cor
        for c in COLORS:
            d_idx = [i for i, col in enumerate(det_colors) if col == c]
            g_idx = [i for i, col in enumerate(gt_colors) if col == c]
            sub = match([det_boxes[i] for i in d_idx], [det_scores[i] for i in d_idx],
                        [gt_boxes[i] for i in g_idx], self.iou_thr)
            self.col_scores[c].extend(det_scores[i] for i in d_idx)
            self.col_tp[c].extend((sub >= 0).tolist())

        # 3) Ponto de operação
        keep = [i for i, s in enumerate(det_scores) if s >= self.conf_op]
        op_assigned = match([det_boxes[i] for i in keep], [det_scores[i] for i in keep], gt_boxes, self.iou_thr)
        for k, g in zip(keep, op_assigned):
            if g >= 0:
                self.op_tp += 1
                self.op_confusion[(gt_colors[g], det_colors[k])] += 1
                self.op_found_by_size[size_bin(gt_boxes[g])] += 1
            else:
                self.op_fp += 1

    def summary(self):
        ap_color = {c: average_precision(self.col_scores[c], self.col_tp[c], self.n_gt_color[c]) for c in COLORS}
        valid = [v for v in ap_color.values() if not np.isnan(v)]
        correct = sum(n for (g, p), n in self.op_confusion.items() if g == p)
        matched = sum(self.op_confusion.values())
        return {
            "images": self.n_images,
            "gt_boxes": self.n_gt,
            "gt_by_color": dict(self.n_gt_color),
            "ap50_detection_any_color": average_precision(self.agn_scores, self.agn_tp, self.n_gt),
            "ap50_by_color": ap_color,
            "map50_color": float(np.mean(valid)) if valid else float("nan"),
            "operating_point": {
                "conf": self.conf_op,
                "precision": self.op_tp / (self.op_tp + self.op_fp) if self.op_tp + self.op_fp else float("nan"),
                "recall": self.op_tp / self.n_gt if self.n_gt else float("nan"),
                "color_accuracy_on_matched": correct / matched if matched else float("nan"),
                "end_to_end_recall": correct / self.n_gt if self.n_gt else float("nan"),
                "recall_by_size": {name: (self.op_found_by_size[name] / self.gt_by_size[name]
                                          if self.gt_by_size[name] else float("nan"))
                                   for _, _, name in SIZE_BINS},
                "gt_by_size": {name: self.gt_by_size[name] for _, _, name in SIZE_BINS},
                "confusion_real_x_pred": {f"{g}->{p}": n for (g, p), n in sorted(self.op_confusion.items())},
            },
        }
