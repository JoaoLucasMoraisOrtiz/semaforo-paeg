"""Cor do semáforo por visão computacional clássica (HSV), sem rede neural.

Usada quando o detector só sabe dizer "traffic light" (modelo COCO). Recorta a caixa,
converte para HSV e conta os pixels saturados e claros em cada faixa de cor.
"""
import cv2
import numpy as np

HSV_RANGES = {
    "Red": [((0, 70, 50), (10, 255, 255)), ((160, 70, 50), (180, 255, 255))],
    "Yellow": [((15, 70, 50), (35, 255, 255))],
    "Green": [((40, 70, 50), (90, 255, 255))],
}
MIN_PIXELS = 5


def get_traffic_light_color(frame, box):
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return "Unknown"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    counts = {}
    for color, ranges in HSV_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lower, upper in ranges:
            mask = cv2.bitwise_or(mask, cv2.inRange(hsv, np.array(lower), np.array(upper)))
        counts[color] = cv2.countNonZero(mask)
    best = max(counts, key=counts.get)
    return best if counts[best] > MIN_PIXELS else "Unknown"
