import math
import numpy as np
from eval_metrics import iou_matrix, match, average_precision, Accumulator


def test_iou_basico():
    m = iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(m, [[1.0, 50 / 150, 0.0]])


def test_match_cada_gabarito_uma_vez():
    gt = [[0, 0, 10, 10]]
    # duas detecções na mesma caixa: só a de maior confiança acerta
    a = match([[0, 0, 10, 10], [1, 1, 10, 10]], [0.4, 0.9], gt)
    assert a.tolist() == [-1, 0]


def test_ap_perfeito_e_vazio():
    assert average_precision([0.9, 0.8], [1, 1], 2) == 1.0
    assert average_precision([], [], 3) == 0.0
    assert math.isnan(average_precision([0.5], [0], 0))


def test_ap_conhecido():
    # ordem: TP, FP, TP com 2 caixas -> recall 0.5 (p=1), 1.0 (p=2/3) -> AP = 0.5*1 + 0.5*2/3
    assert abs(average_precision([0.9, 0.8, 0.7], [1, 0, 1], 2) - (0.5 + 0.5 * 2 / 3)) < 1e-9


def test_ap_metade_nao_encontrada():
    assert abs(average_precision([0.9], [1], 2) - 0.5) < 1e-9


def test_accumulator_cor_errada_conta_na_deteccao_mas_nao_na_cor():
    acc = Accumulator(conf_op=0.3)
    gt = [[0, 0, 10, 30]]
    acc.add(gt, ["Red"], [[0, 0, 10, 30]], [0.9], ["Green"])
    s = acc.summary()
    assert s["ap50_detection_any_color"] == 1.0
    assert s["ap50_by_color"]["Red"] == 0.0
    assert math.isnan(s["ap50_by_color"]["Yellow"])
    op = s["operating_point"]
    assert op["recall"] == 1.0 and op["color_accuracy_on_matched"] == 0.0 and op["end_to_end_recall"] == 0.0
    assert op["confusion_real_x_pred"] == {"Red->Green": 1}


def test_accumulator_ponto_de_operacao_ignora_baixa_confianca():
    acc = Accumulator(conf_op=0.3)
    acc.add([[0, 0, 10, 30]], ["Red"], [[0, 0, 10, 30], [50, 50, 60, 80]], [0.1, 0.5], ["Red", "Red"])
    op = acc.summary()["operating_point"]
    assert op["precision"] == 0.0 and op["recall"] == 0.0
    assert acc.summary()["ap50_detection_any_color"] < 1.0
