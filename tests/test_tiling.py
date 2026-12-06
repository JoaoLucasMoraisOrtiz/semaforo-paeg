import numpy as np
from tiling import tile_windows, merge_detections, predict_tiled


def test_janelas_cobrem_a_imagem_com_sobreposicao():
    win = tile_windows(1280, 960, 2, overlap=0.2)
    assert len(win) == 4
    assert min(w[0] for w in win) == 0 and max(w[2] for w in win) == 1280
    assert min(w[1] for w in win) == 0 and max(w[3] for w in win) == 960
    a, b = win[0], win[1]
    assert a[2] > b[0]            # recortes vizinhos se sobrepõem
    assert tile_windows(1280, 960, 1) == [(0, 0, 1280, 960)]


def test_merge_remove_duplicada_e_caixa_cortada():
    boxes = [[100, 100, 120, 150], [101, 101, 121, 151], [100, 100, 120, 125], [500, 500, 520, 550]]
    b, s, c = merge_detections(boxes, [0.9, 0.8, 0.7, 0.6], [1, 1, 0, 2])
    assert len(b) == 2                           # duplicada (IoU) e metade cortada (IoS) saem
    assert s.tolist() == [0.9, 0.6]


def test_predict_tiled_volta_para_coordenadas_da_imagem():
    img = np.zeros((960, 1280, 3), np.uint8)
    alvo = np.array([1000, 700, 1012, 720])      # um "semáforo" no canto inferior direito

    def fake_predict(crop_img, _origem=[]):
        # detecta o alvo se ele estiver inteiro dentro do recorte; precisa saber a origem do recorte,
        # então usa o próprio conteúdo: marca o alvo na imagem com um valor único
        ys, xs = np.where(crop_img[:, :, 0] == 255)
        if len(xs) == 0:
            return np.zeros((0, 4)), [], []
        return np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]]), [0.9], [1]

    img[alvo[1]:alvo[3], alvo[0]:alvo[2], 0] = 255
    b, s, c = predict_tiled(fake_predict, img, n=2, overlap=0.2, include_full=True)
    assert len(b) == 1                           # visto na imagem inteira e no recorte: uma caixa só
    assert np.allclose(b[0], alvo)


def test_sem_deteccoes():
    img = np.zeros((960, 1280, 3), np.uint8)
    b, s, c = predict_tiled(lambda x: (np.zeros((0, 4)), [], []), img)
    assert len(b) == 0
