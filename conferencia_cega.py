"""Conferência às cegas do TARGET, para quem gerou os vídeos também poder conferir.

1) preparar: junta as pastas de auditoria (uma por modo de --target-ref) numa só, com as imagens
   embaralhadas e renomeadas (c0001.jpg, ...). A correspondência fica em chave.csv, que não deve ser
   aberto antes de terminar.
2) Preencher a coluna 'conferencia' de conferencia.csv olhando cada imagem (códigos em docs/avaliacao.md):
     s = alvo certo e cor certa      c = alvo certo, cor errada      n = alvo errado
     f = havia alvo e ficou indeterminado                            v = indeterminado e não havia alvo
3) resumir: junta com a chave e calcula as métricas por modo (mesmas de resumir_conferencia.py).

Uso:
  python conferencia_cega.py preparar resultados/auditoria_A resultados/auditoria_B resultados/auditoria_C \\
      --out resultados/conferencia_cega
  python conferencia_cega.py resumir resultados/conferencia_cega
"""
import argparse
import csv
import os
import random
import shutil
from collections import defaultdict

from resumir_conferencia import CODES, pct


def preparar(dirs, out, seed):
    items = []
    for d in dirs:
        with open(os.path.join(d, "conferencia.csv"), newline="") as fh:
            for row in csv.DictReader(fh):
                items.append((os.path.basename(os.path.normpath(d)), d, row))
    random.Random(seed).shuffle(items)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "conferencia.csv"), "w", newline="") as f_conf, \
            open(os.path.join(out, "chave.csv"), "w", newline="") as f_key:
        conf = csv.writer(f_conf)
        conf.writerow(["imagem", "conferencia"])
        key = None
        for i, (name, d, row) in enumerate(items, 1):
            new_name = f"c{i:04d}.jpg"
            shutil.copy(os.path.join(d, row["imagem"]), os.path.join(out, new_name))
            conf.writerow([new_name, ""])
            full = {"imagem": new_name, "modo": name, **{f"orig_{k}": v for k, v in row.items()}}
            if key is None:
                key = csv.DictWriter(f_key, fieldnames=list(full))
                key.writeheader()
            key.writerow(full)
    print(f"{len(items)} imagens embaralhadas em {out}/. Preencha {out}/conferencia.csv; não abra chave.csv antes.")


def resumir(folder):
    with open(os.path.join(folder, "chave.csv"), newline="") as fh:
        mode_of = {r["imagem"]: r["modo"] for r in csv.DictReader(fh)}
    counts, blank = defaultdict(lambda: defaultdict(int)), defaultdict(int)
    with open(os.path.join(folder, "conferencia.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            code = row["conferencia"].strip().lower()
            mode = mode_of[row["imagem"]]
            if code in CODES:
                counts[mode][code] += 1
            else:
                blank[mode] += 1
    print(f"\n{'modo':<28} {'conf.':>5} {'precisão alvo':>14} {'cobertura':>10} {'alvo+cor':>9}")
    for mode in sorted(set(mode_of.values())):
        c = counts[mode]
        decided = c["s"] + c["c"] + c["n"]
        should = decided + c["f"]
        prec = (c["s"] + c["c"]) / decided if decided else None
        cov = (c["s"] + c["c"]) / should if should else None
        e2e = c["s"] / should if should else None
        print(f"{mode:<28} {sum(c.values()):>5} {pct(prec):>14} {pct(cov):>10} {pct(e2e):>9}"
              + (f"   ({blank[mode]} sem código)" if blank[mode] else ""))
        print(f"{'':<28} {dict((k, v) for k, v in c.items() if v)}")


def main():
    p = argparse.ArgumentParser(description="Conferência às cegas do TARGET")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("preparar")
    a.add_argument("dirs", nargs="+", help="Pastas resultados/auditoria_*")
    a.add_argument("--out", default="resultados/conferencia_cega")
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("resumir")
    b.add_argument("folder")
    args = p.parse_args()
    if args.cmd == "preparar":
        preparar(args.dirs, args.out, args.seed)
    else:
        resumir(args.folder)


if __name__ == "__main__":
    main()
