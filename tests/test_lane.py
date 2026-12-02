import cv2
import numpy as np
from lane_detection import LaneTracker, detect_ego_lane

W, H = 720, 1280


def frame(left=True, right=True):
    img = np.zeros((H, W, 3), np.uint8)
    # bordas da faixa convergindo para o horizonte (inclinações fortes, uma em cada metade)
    if left:
        cv2.line(img, (60, H - 1), (300, H // 2), (255, 255, 255), 8)
    if right:
        cv2.line(img, (660, H - 1), (420, H // 2), (255, 255, 255), 8)
    return img


def test_quadro_unico_igual_ao_original():
    c, _, s = detect_ego_lane(frame())
    assert s == 'ok' and abs(c - W / 2) < 20
    assert detect_ego_lane(frame(right=False))[2] == 'partial'
    assert detect_ego_lane(frame(False, False))[2] == 'none'


def test_memoria_uma_borda_e_retencao():
    t = LaneTracker(max_age=2)
    c0, _, s = t.update(frame())
    assert s == 'ok'
    c1, _, s = t.update(frame(right=False))
    assert s == 'one_border' and abs(c1 - c0) < 5      # largura lembrada reconstrói o centro
    assert t.update(frame(False, False))[2] == 'held'
    assert t.update(frame(False, False))[2] == 'held'
    c, _, s = t.update(frame(False, False))
    assert c is None and s == 'none'                    # passou de max_age


def test_sem_largura_conhecida_uma_borda_continua_parcial():
    t = LaneTracker(max_age=15)
    c, _, s = t.update(frame(right=False))
    assert c is None and s == 'partial'


def test_memoria_zero_nao_inventa():
    t = LaneTracker(max_age=0)
    assert t.update(frame())[2] == 'ok'
    # a largura foi medida há 1 inferência, mais que max_age=0: não estima o centro
    assert t.update(frame(right=False))[:3:2] == (None, 'partial')
