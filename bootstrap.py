"""Intervalo de confiança (IC) das métricas por bootstrap em blocos, e comparação pareada.

A pergunta que este script responde: "se eu tivesse gravado OUTRAS ruas parecidas, quanto
este número poderia mudar?". Não dá para gravar de novo, então simulamos: sorteamos, com
reposição, pedaços do próprio conjunto de teste (ou validação), recalculamos a métrica e
repetimos ~1000 vezes. A faixa onde caem 95% dos resultados é o IC 95%.

Por que BLOCOS e não imagens soltas: quadros vizinhos de um vídeo são quase a mesma foto.
Sortear imagens soltas fingiria que temos milhares de exemplos independentes e daria um IC
estreito demais. Sorteamos blocos de quadros consecutivos (padrão: 50 imagens do conjunto)
dentro de cada sequência, mantendo a proporção entre as sequências.

O que o IC NÃO cobre: a variação de treino (treinar o mesmo modelo de novo dá outro
resultado). Para isso só treinando com outras sementes.

Uso:
  # IC de um modelo
  python bootstrap.py resultados/registros_lisa_960.json.gz
  # comparação pareada: as mesmas amostras sorteadas para os dois modelos
  python bootstrap.py resultados/registros_lisa_960.json.gz resultados/registros_lisa_960_tiles2.json.gz
"""
import argparse
import gzip
import json
import os
import re
from collections import defaultdict

import numpy as np

from eval_metrics import COLORS, SIZE_BINS, average_precision

FRAME_RE = re.compile(r'^(?P<clip>.+?)--(?P<frame>\d+)\.')
COLOR_IDX = {c: i for i, c in enumerate(COLORS)}
METRICS = [
    ("e2e", "encontrado + cor certa"),
    ("recall", "recall @0,3"),
    ("precisao", "precisão @0,3"),
    ("ap50_det", "AP50 detecção"),
    ("map50_cor", "mAP50 por cor"),
    ("rec_peq", "recall pequenos (<20 px)"),
    ("rec_med", "recall médios (20-40 px)"),
    ("rec_gra", "recall grandes (>=40 px)"),
]


class Registros:
    """Registros por imagem (de eval_metrics.image_record) em vetores, para recalcular as
    métricas de qualquer amostra de imagens em milissegundos."""

    def __init__(self, records):
        n = len(records)
        self.names = [r["image"] for r in records]
        self.lens = np.array([len(r["scores"]) for r in records], dtype=int)
        self.start = np.concatenate(([0], np.cumsum(self.lens)[:-1])).astype(int)
        self.scores = np.array([s for r in records for s in r["scores"]], dtype=float)
        self.tp_any = np.array([t for r in records for t in r["tp_any"]], dtype=bool)
        self.color = np.array([COLOR_IDX.get(c, -1) for r in records for c in r["colors"]], dtype=int)
        self.tp_color = np.array([t for r in records for t in r["tp_color"]], dtype=bool)
        k = len(SIZE_BINS)
        self.gt_color = np.zeros((n, len(COLORS)))
        self.gt_size = np.zeros((n, k))
        self.found_size = np.zeros((n, k))
        self.op_tp = np.zeros(n)
        self.op_fp = np.array([r["op_fp"] for r in records], dtype=float)
        self.op_correct = np.zeros(n)
        for i, r in enumerate(records):
            for c in r["gt_colors"]:
                self.gt_color[i, COLOR_IDX[c]] += 1
            for s in r["gt_sizes"]:
                self.gt_size[i, s] += 1
            for g, p, s in r["op_pairs"]:
                self.op_tp[i] += 1
                self.op_correct[i] += g == p
                self.found_size[i, s] += 1

    def metrics(self, idx):
        """Métricas do conjunto formado pelas imagens idx (pode ter repetição)."""
        lens = self.lens[idx]
        total = int(lens.sum())
        d = (np.repeat(self.start[idx], lens) + np.arange(total)
             - np.repeat(np.cumsum(lens) - lens, lens)) if total else np.zeros(0, dtype=int)
        sc, col, tpc = self.scores[d], self.color[d], self.tp_color[d]
        n_gt_c = self.gt_color[idx].sum(0)
        n_gt = n_gt_c.sum()
        ap_c = [average_precision(sc[col == k], tpc[col == k], n_gt_c[k]) for k in range(len(COLORS))]
        ap_c = [a for a in ap_c if not np.isnan(a)]
        tp, fp, ok = self.op_tp[idx].sum(), self.op_fp[idx].sum(), self.op_correct[idx].sum()
        found, gts = self.found_size[idx].sum(0), self.gt_size[idx].sum(0)
        div = lambda a, b: a / b if b else float("nan")
        return {
            "e2e": div(ok, n_gt), "recall": div(tp, n_gt), "precisao": div(tp, tp + fp),
            "ap50_det": average_precision(sc, self.tp_any[d], n_gt),
            "map50_cor": float(np.mean(ap_c)) if ap_c else float("nan"),
            "rec_peq": div(found[0], gts[0]), "rec_med": div(found[1], gts[1]), "rec_gra": div(found[2], gts[2]),
        }


def blocos(names, tamanho=50):
    """{sequência: [vetores de índices]}: quadros consecutivos de cada sequência em blocos."""
    by_clip = defaultdict(list)
    for i, name in enumerate(names):
        m = FRAME_RE.match(os.path.basename(name or ""))
        clip, frame = (m.group("clip"), int(m.group("frame"))) if m else ("?", i)
        by_clip[clip].append((frame, i))
    out = {}
    for clip, items in by_clip.items():
        idx = [i for _, i in sorted(items)]
        out[clip] = [np.array(idx[k:k + tamanho]) for k in range(0, len(idx), tamanho)]
    return out


def sortear(blocos_por_seq, rng):
    """Uma amostra bootstrap: em cada sequência, sorteia com reposição o mesmo número de blocos."""
    parts = []
    for bl in blocos_por_seq.values():
        parts += [bl[j] for j in rng.integers(0, len(bl), len(bl))]
    return np.concatenate(parts)


def amostras(regs, blocos_por_seq, n=1000, seed=0):
    """Para cada Registros em regs, n vetores de métricas, todos com AS MESMAS amostras sorteadas."""
    rng = np.random.default_rng(seed)
    out = [{m: np.empty(n) for m, _ in METRICS} for _ in regs]
    for b in range(n):
        idx = sortear(blocos_por_seq, rng)
        for o, r in zip(out, regs):
            for m, v in r.metrics(idx).items():
                o[m][b] = v
    return out


def ic95(x):
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def intervalos(records, tamanho=50, n=1000, seed=0):
    """IC 95% de cada métrica para uma divisão (usado pelo evaluate.py)."""
    reg = Registros(records)
    bl = blocos(reg.names, tamanho)
    pontual = reg.metrics(np.arange(len(records)))
    s = amostras([reg], bl, n, seed)[0]
    return {"bloco": tamanho, "n_blocos": sum(len(v) for v in bl.values()), "n_amostras": n,
            "metricas": {m: {"valor": round(float(pontual[m]), 4), "ic95": ic95(s[m])} for m, _ in METRICS}}


def carregar(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def alinhar(rec_a, rec_b):
    """Mantém só as imagens presentes nos dois arquivos, na mesma ordem."""
    pos_b = {r["image"]: r for r in rec_b}
    comuns = [r for r in rec_a if r["image"] in pos_b]
    return comuns, [pos_b[r["image"]] for r in comuns]


def main():
    p = argparse.ArgumentParser(description="IC por bootstrap em blocos; com dois arquivos, comparação pareada")
    p.add_argument("registros", nargs="+", help="1 ou 2 arquivos registros_<nome>.json.gz do evaluate.py")
    p.add_argument("--splits", default="", help="Divisões (padrão: todas do arquivo)")
    p.add_argument("--bloco", type=int, default=50, help="Imagens consecutivas por bloco")
    p.add_argument("--n", type=int, default=1000, help="Número de amostras bootstrap")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if len(args.registros) > 2:
        p.error("passe 1 ou 2 arquivos")
    dados = [carregar(f) for f in args.registros]
    splits = [s for s in args.splits.split(",") if s] or list(dados[0]["splits"])

    for split in splits:
        recs = [d["splits"].get(split) for d in dados]
        if any(r is None for r in recs):
            print(f"\n[{split}] ausente em algum arquivo; pulando")
            continue
        if len(recs) == 2:
            a, b = alinhar(*recs)
            if len(a) < max(map(len, recs)):
                print(f"Aviso: só {len(a)} imagens em comum (de {len(recs[0])} e {len(recs[1])})")
            recs = [a, b]
        regs = [Registros(r) for r in recs]
        bl = blocos(regs[0].names, args.bloco)
        todos = np.arange(len(regs[0].names))
        pont = [r.metrics(todos) for r in regs]
        sam = amostras(regs, bl, args.n, args.seed)
        print(f"\n[{split}] {len(todos)} imagens, {sum(len(v) for v in bl.values())} blocos de até "
              f"{args.bloco}, {len(bl)} sequências, {args.n} amostras")
        if len(regs) == 1:
            print(f"{'métrica':<26} {'valor':>6}   {'IC 95%':<15} {'±':>5}")
            for m, nome in METRICS:
                lo, hi = ic95(sam[0][m])
                print(f"{nome:<26} {pont[0][m]:>6.3f}   [{lo:.3f}, {hi:.3f}]  {(hi - lo) / 2:>5.3f}")
        else:
            na, nb = (d.get("name", f) for d, f in zip(dados, args.registros))
            print(f"A = {na} | B = {nb}")
            print(f"{'métrica':<26} {'A':>6} {'B':>6} {'B-A':>7}   {'IC 95% de B-A':<17} {'P(B>A)':>6}  veredito")
            for m, nome in METRICS:
                diff = sam[1][m] - sam[0][m]
                lo, hi = ic95(diff)
                pb = float(np.nanmean(diff > 0))
                ver = "B melhor" if lo > 0 else "A melhor" if hi < 0 else "não dá para separar"
                print(f"{nome:<26} {pont[0][m]:>6.3f} {pont[1][m]:>6.3f} {pont[1][m] - pont[0][m]:>+7.3f}   "
                      f"[{lo:+.3f}, {hi:+.3f}]  {pb:>6.2f}  {ver}")


if __name__ == "__main__":
    main()
