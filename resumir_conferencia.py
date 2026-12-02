"""Resume a conferência manual do TARGET (coluna 'conferencia' do CSV gerado com --audit-every).

Códigos da coluna 'conferencia':
  s = alvo certo e cor certa      c = alvo certo, cor errada      n = alvo errado
  f = havia alvo e o sistema ficou indeterminado                  v = indeterminado e não havia alvo (certo)

Uso:
  python resumir_conferencia.py resultados/auditoria_<execucao>/conferencia.csv [outro.csv ...]
"""
import csv
import sys
from collections import Counter

CODES = {"s", "c", "n", "f", "v"}


def summarize(path):
    counts, blank, invalid = Counter(), 0, Counter()
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            code = row["conferencia"].strip().lower()
            if not code:
                blank += 1
            elif code in CODES:
                counts[code] += 1
            else:
                invalid[code] += 1
    decided = counts["s"] + counts["c"] + counts["n"]       # o sistema apontou um alvo
    should = decided + counts["f"]                           # quadros em que havia um alvo
    return {
        "conferidos": sum(counts.values()), "em_branco": blank, "codigos_invalidos": dict(invalid),
        "contagem": dict(counts),
        # dos alvos apontados, quantos eram o semáforo certo
        "precisao_do_alvo": (counts["s"] + counts["c"]) / decided if decided else None,
        # dos quadros que tinham alvo, em quantos o sistema apontou o certo
        "cobertura_do_alvo": (counts["s"] + counts["c"]) / should if should else None,
        # alvo certo E cor certa, sobre os quadros que tinham alvo
        "acerto_ponta_a_ponta": counts["s"] / should if should else None,
    }


def pct(x):
    return "-" if x is None else f"{x:.0%}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        r = summarize(path)
        print(f"\n{path}")
        print(f"  conferidos: {r['conferidos']} (em branco: {r['em_branco']}) | {r['contagem']}")
        if r["codigos_invalidos"]:
            print(f"  códigos inválidos: {r['codigos_invalidos']}")
        print(f"  precisão do alvo: {pct(r['precisao_do_alvo'])} | cobertura do alvo: {pct(r['cobertura_do_alvo'])} "
              f"| alvo e cor certos: {pct(r['acerto_ponta_a_ponta'])}")
