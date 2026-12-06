"""Inferência em recortes ampliados (tiling), para semáforos pequenos.

O detector reduz a imagem inteira ao tamanho de entrada (por exemplo, 1280 -> 960 px), e um semáforo de 10 px
chega a ele com ~7 px. Aqui a imagem é dividida numa grade n x n de recortes sobrepostos; cada recorte é
redimensionado ao mesmo tamanho de entrada, então o que é pequeno chega ampliado. As detecções de todos os
recortes (e, opcionalmente, da imagem inteira, que pega os semáforos grandes cortados entre recortes) voltam às
coordenadas da imagem e as duplicadas são removidas.

Nada aqui depende do Ultralytics: `predict_fn(imagem) -> (caixas Nx4 em pixels, confianças N, classes N)`.
"""
import numpy as np


def tile_windows(width, height, n, overlap=0.2):
    """Janelas (x0, y0, x1, y1) de uma grade n x n que cobre a imagem, com `overlap` de sobreposição."""
    if n <= 1:
        return [(0, 0, width, height)]
    tw = int(np.ceil(width / (n - (n - 1) * overlap)))
    th = int(np.ceil(height / (n - (n - 1) * overlap)))
    xs = np.linspace(0, width - tw, n).round().astype(int)
    ys = np.linspace(0, height - th, n).round().astype(int)
    return [(int(x), int(y), int(x) + tw, int(y) + th) for y in ys for x in xs]


def _overlaps(box, others):
    """IoU e IoS (interseção sobre a menor área) entre uma caixa e várias."""
    x1 = np.maximum(box[0], others[:, 0])
    y1 = np.maximum(box[1], others[:, 1])
    x2 = np.minimum(box[2], others[:, 2])
    y2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    iou = inter / (a + b - inter + 1e-9)
    ios = inter / (np.minimum(a, b) + 1e-9)
    return iou, ios


def merge_detections(boxes, scores, classes, iou_thr=0.5, ios_thr=0.8):
    """Remove duplicadas sem olhar a classe: fica a de maior confiança. IoS pega a caixa de um semáforo
    cortado na borda de um recorte, que fica dentro da caixa inteira vinda de outro recorte."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float)
    classes = np.asarray(classes)
    order = np.argsort(-scores, kind="stable")
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        iou, ios = _overlaps(boxes[i], boxes[order[1:]])
        order = order[1:][(iou <= iou_thr) & (ios <= ios_thr)]
    keep = np.array(keep, dtype=int)
    return boxes[keep], scores[keep], classes[keep]


def predict_tiled(predict_fn, img, n=2, overlap=0.2, include_full=True):
    """Detecções da imagem inteira (se include_full) + de cada recorte da grade n x n, já unidas."""
    h, w = img.shape[:2]
    all_b, all_s, all_c = [], [], []
    windows = ([(0, 0, w, h)] if include_full else []) + tile_windows(w, h, n, overlap)
    for x0, y0, x1, y1 in windows:
        b, s, c = predict_fn(img[y0:y1, x0:x1])
        b = np.asarray(b, dtype=float).reshape(-1, 4)
        if len(b):
            all_b.append(b + [x0, y0, x0, y0])
            all_s.append(np.asarray(s, dtype=float))
            all_c.append(np.asarray(c))
    if not all_b:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)
    return merge_detections(np.vstack(all_b), np.concatenate(all_s), np.concatenate(all_c))
