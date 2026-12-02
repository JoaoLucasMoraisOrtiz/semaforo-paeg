import cv2
import numpy as np
from color_hsv import get_traffic_light_color


def _light(bgr):
    img = np.zeros((100, 100, 3), np.uint8)
    cv2.circle(img, (50, 50), 10, bgr, -1)
    return img


def test_cores_basicas():
    box = (30, 30, 70, 70)
    assert get_traffic_light_color(_light((0, 0, 255)), box) == "Red"
    assert get_traffic_light_color(_light((0, 255, 0)), box) == "Green"
    assert get_traffic_light_color(_light((0, 255, 255)), box) == "Yellow"
    assert get_traffic_light_color(np.zeros((100, 100, 3), np.uint8), box) == "Unknown"


def test_caixa_fora_da_imagem():
    assert get_traffic_light_color(_light((0, 0, 255)), (200, 200, 300, 300)) == "Unknown"
