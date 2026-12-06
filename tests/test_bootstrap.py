import math

import numpy as np

from bootstrap import Registros, amostras, blocos, intervalos
from eval_metrics import Accumulator, COLORS


def _acumulador_aleatorio(n_imgs=120, seed=1):
    rng = np.random.default_rng(seed)
    acc = Accumulator(conf_op=0.3)
    for i in range(n_imgs):
        gts, cols = [], []
        for _ in range(rng.integers(0, 4)):
            x, y, h = rng.uniform(0, 1000), rng.uniform(0, 500), rng.choice([10, 30, 60])
            gts.append([x, y, x + h / 2, y + h])
            cols.append(str(rng.choice(COLORS)))
        dets, scores, dcols = [], [], []
        for g, c in zip(gts, cols):          # acerta parte do gabarito, às vezes com cor errada
            if rng.random() < 0.7:
                dets.append([v + rng.normal(0, 1) for v in g])
                scores.append(float(rng.uniform(0.05, 1)))
                dcols.append(c if rng.random() < 0.9 else str(rng.choice(COLORS)))
        for _ in range(rng.integers(0, 3)):  # falsos positivos
            x, y = rng.uniform(0, 1000), rng.uniform(0, 500)
            dets.append([x, y, x + 10, y + 20])
            scores.append(float(rng.uniform(0.01, 0.8)))
            dcols.append(str(rng.choice(COLORS + ("unknown",))))
        acc.add(gts, cols, dets, scores, dcols, image=f"daySequence1--{i * 3:05d}.jpg")
    return acc


def test_registros_reproduzem_summary():
    acc = _acumulador_aleatorio()
    s = acc.summary()
    m = Registros(acc.records).metrics(np.arange(len(acc.records)))
    op = s["operating_point"]
    pares = [("ap50_det", s["ap50_detection_any_color"]), ("map50_cor", s["map50_color"]),
             ("precisao", op["precision"]), ("recall", op["recall"]), ("e2e", op["end_to_end_recall"]),
             ("rec_peq", op["recall_by_size"]["pequeno (<20 px)"])]
    for chave, esperado in pares:
        assert math.isclose(m[chave], esperado, rel_tol=1e-9, abs_tol=1e-12), chave


def test_blocos_seguem_a_ordem_dos_quadros():
    nomes = ["b--00002.jpg", "a--00010.jpg", "a--00001.jpg", "b--00001.jpg", "a--00005.jpg"]
    bl = blocos(nomes, tamanho=2)
    assert [list(x) for x in bl["a"]] == [[2, 4], [1]]
    assert [list(x) for x in bl["b"]] == [[3, 0]]


def test_pareado_mesmo_modelo_da_diferenca_zero():
    acc = _acumulador_aleatorio()
    reg = Registros(acc.records)
    a, b = amostras([reg, reg], blocos(reg.names, 10), n=50, seed=3)
    assert np.allclose(a["e2e"], b["e2e"])


def test_ic_contem_o_valor_e_tem_largura():
    acc = _acumulador_aleatorio(n_imgs=300)
    r = intervalos(acc.records, tamanho=10, n=300)["metricas"]["e2e"]
    assert r["ic95"][0] <= r["valor"] <= r["ic95"][1]
    assert r["ic95"][1] - r["ic95"][0] > 0
