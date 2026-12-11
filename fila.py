"""Fila de experimentos: treina, avalia nas validações e compara com a referência, sozinha.

Para cada experimento da fila (um arquivo JSON, ver fila_exemplo.json):
  1. espera a GPU ficar livre (o servidor é compartilhado);
  2. treina com a receita fixa (ou retoma, se o treino foi interrompido);
  3. avalia o last.pt na VALIDAÇÃO de cada dataset (LISA, Bosch, DTLD...), com IC 95%;
  4. compara, de forma pareada, com o experimento de referência (bootstrap.py);
  5. escreve resultados/resumo_<nome>.md com tudo isso.
O que já foi feito é pulado: dá para interromper e rodar de novo, ou acrescentar
experimentos no JSON e rodar outra vez. O TESTE nunca é usado aqui: ele só se abre no fim,
uma vez, para o vencedor.

Uso (dentro de um screen):
  python fila.py fila.json
  python fila.py fila.json --simular      # só mostra o que faria
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def rodar(cmd, simular, log=None):
    print("$ " + " ".join(cmd), flush=True)
    if simular:
        return ""
    r = subprocess.run(cmd, cwd=AQUI, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    sys.stdout.write(r.stdout[-4000:])
    if log:
        with open(log, "a") as fh:
            fh.write(r.stdout)
    if r.returncode:
        raise RuntimeError(f"falhou ({r.returncode}): {' '.join(cmd)}")
    return r.stdout


def gpu_livre(device, limite_mb=1000):
    """True se nenhum processo de OUTRO usuário ocupa mais que limite_mb na GPU."""
    try:
        r = subprocess.run(["nvidia-smi", "-i", str(device), "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
    except FileNotFoundError:
        return True
    if r.returncode != 0:
        # o driver não responde (GPU travada ou fora do ar): esperar não resolve, precisa do administrador
        raise SystemExit("A GPU não responde ao nvidia-smi:\n" + r.stdout.strip() +
                         "\nPeça a quem administra o servidor para reiniciar o driver ou a máquina.")
    for linha in r.stdout.strip().splitlines():
        partes = [x.strip() for x in linha.split(",")]
        if len(partes) != 2:
            continue
        pid, mem = partes
        try:
            dono = subprocess.run(["ps", "-o", "user=", "-p", pid], stdout=subprocess.PIPE, text=True).stdout.strip()
        except Exception:
            dono = "?"
        if dono != os.environ.get("USER") and float(mem) > limite_mb:
            print(f"GPU ocupada: processo {pid} de {dono} usando {mem} MB", flush=True)
            return False
    return True


def lista_com_passo(pasta_imgs, passo, destino):
    """Arquivo .txt com 1 a cada `passo` imagens de cada sequência ("<seq>--<quadro>.jpg").
    Mantém todas as sequências (a variedade) e corta quadros vizinhos (quase repetidos)."""
    from collections import defaultdict
    por_seq = defaultdict(list)
    for f in os.listdir(pasta_imgs):
        seq, _, quadro = f.rpartition("--")
        num = "".join(ch for ch in quadro if ch.isdigit())
        por_seq[seq or f].append((int(num) if num else 0, f))
    escolhidas = [os.path.join(pasta_imgs, f) for itens in por_seq.values() for _, f in sorted(itens)[::passo]]
    with open(destino, "w") as fh:
        fh.write("\n".join(sorted(escolhidas)) + "\n")
    print(f"{pasta_imgs}: {len(escolhidas)} imagens (1 a cada {passo}) de {len(por_seq)} sequências", flush=True)
    return destino


def montar_yaml(nomes, datasets, destino, passos=None):
    """data.yaml que junta o treino e a validação de vários datasets. Com passos[dataset] > 1,
    o treino daquele dataset vira uma lista com 1 a cada N quadros por sequência."""
    passos = passos or {}
    os.makedirs(os.path.dirname(destino), exist_ok=True)   # antes da lista do passo, que vai na mesma pasta
    treino = []
    for n in nomes:
        pasta = f"{datasets[n]}/train/images"
        if passos.get(n, 1) > 1 and os.path.isdir(pasta):
            pasta = lista_com_passo(pasta, passos[n], destino.replace(".yaml", f"_{n}_passo{passos[n]}.txt"))
        treino.append(pasta)
    linhas = ["train:"] + [f"  - {p}" for p in treino]
    linhas += ["val:"] + [f"  - {datasets[n]}/val/images" for n in nomes]
    linhas += ["", "names:", "  0: Green", "  1: Red", "  2: Yellow", ""]
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    with open(destino, "w") as fh:
        fh.write("\n".join(linhas))
    return destino


def epocas_feitas(run_dir):
    p = os.path.join(run_dir, "results.csv")
    if not os.path.exists(p):
        return 0, None
    with open(p) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return 0, None
    last = {k.strip(): v for k, v in rows[-1].items()}
    return len(rows), last


def linha_metricas(aval_json, split="val"):
    with open(aval_json) as fh:
        s = json.load(fh)["splits"][split]
    ic = s.get("ic95", {}).get("metricas", {})
    def m(k):
        if k not in ic:
            return "-"
        v = ic[k]
        return f"{v['valor']:.3f} [{v['ic95'][0]:.3f}; {v['ic95'][1]:.3f}]"
    return (f"| {s['images']} | {m('e2e')} | {m('recall')} | {m('precisao')} | {m('ap50_det')} | "
            f"{m('rec_peq')} | {s['latency_ms']['p50']} |")


def main():
    ap = argparse.ArgumentParser(description="Fila de experimentos (treino + validação + comparação)")
    ap.add_argument("config")
    ap.add_argument("--simular", action="store_true")
    args = ap.parse_args()
    with open(args.config) as fh:
        cfg = json.load(fh)
    datasets = {k: os.path.expanduser(v) for k, v in cfg["datasets"].items()}
    faltando = [k for k, v in datasets.items() if not os.path.isdir(os.path.join(v, "val", "images"))]
    if faltando:
        print(f"Aviso: sem val/images em {faltando}; esses datasets ficam fora", flush=True)
        datasets = {k: v for k, v in datasets.items() if k not in faltando}
    blocos, padrao, ref = cfg.get("blocos", {}), cfg.get("padrao", {}), cfg.get("referencia")
    res = os.path.join(AQUI, "resultados")
    os.makedirs(res, exist_ok=True)
    exps = sorted(cfg["experimentos"], key=lambda e: e["nome"] != ref)   # referência primeiro

    for exp in exps:
        e = {**padrao, **exp}
        nome = e["nome"]
        resumo = os.path.join(res, f"resumo_{nome}.md")
        if os.path.exists(resumo):
            print(f"\n=== {nome}: já tem resumo, pulando", flush=True)
            continue
        print(f"\n=== {nome} ({time.strftime('%d/%m %H:%M')})", flush=True)
        treino = [n for n in e.get("treino", list(datasets)) if n in datasets]
        data_yaml = montar_yaml(treino, datasets, os.path.join(res, "fila", f"data_{'_'.join(treino)}.yaml"),
                                e.get("passo_treino", {}))
        run_dir = os.path.join(AQUI, "runs", "detect", nome)
        last = os.path.join(run_dir, "weights", "last.pt")
        log = os.path.join(res, "fila", f"log_{nome}.txt")

        # 1-2) treino (ou retomada)
        feitas, _ = epocas_feitas(run_dir)
        if feitas < e["epochs"]:
            while not args.simular and not gpu_livre(e.get("device", "0")):
                print("Esperando a GPU ficar livre (nova checagem em 5 min)...", flush=True)
                time.sleep(300)
            if feitas and os.path.exists(last):
                print(f"Retomando {nome} da época {feitas}", flush=True)
                rodar([PY, "-c", f"from modelos import carregar; carregar({last!r}).train(resume=True)"],
                      args.simular, log)
            else:
                rodar([PY, "train_detection.py", "--data", data_yaml, "--weights", e["weights"],
                       "--epochs", str(e["epochs"]), "--patience", "0", "--imgsz", str(e["imgsz"]),
                       "--batch", str(e["batch"]), "--device", str(e.get("device", "0")),
                       "--cache", e.get("cache", "nao"), "--workers", str(e.get("workers", 8)),
                       "--seed", str(e.get("seed", 0)), "--name", nome], args.simular, log)

        # 3) validação de cada dataset
        comparacoes = []
        for ds, pasta in datasets.items():
            nome_aval = f"val_{ds}_{nome}"
            if not os.path.exists(os.path.join(res, f"registros_{nome_aval}.json.gz")):
                rodar([PY, "evaluate.py", "--model", last, "--imgsz", str(e["imgsz"]), "--data", pasta,
                       "--splits", "val", "--device", str(e.get("device", "0")),
                       "--bloco", str(blocos.get(ds, 50)), "--name", nome_aval], args.simular, log)
            # 4) comparação pareada com a referência
            reg_ref = os.path.join(res, f"registros_val_{ds}_{ref}.json.gz")
            if ref and nome != ref and (os.path.exists(reg_ref) or args.simular):
                out = rodar([PY, "bootstrap.py", reg_ref, os.path.join(res, f"registros_{nome_aval}.json.gz"),
                             "--bloco", str(blocos.get(ds, 50))], args.simular)
                comparacoes.append((ds, out))
        if args.simular:
            continue

        # 5) resumo
        feitas, ultima = epocas_feitas(run_dir)
        horas = float(ultima.get("time", 0)) / 3600 if ultima else 0
        partes = [f"# {nome}", "",
                  f"- pesos iniciais: `{e['weights']}`; treino com: {', '.join(treino)}; "
                  f"passo no treino: {e.get('passo_treino', {}) or 'todos os quadros'}",
                  f"- imgsz {e['imgsz']}, batch {e['batch']}, {feitas} épocas, cache {e.get('cache', 'nao')}; "
                  f"tempo de treino {horas:.1f} h",
                  f"- referência: `{ref}`", "",
                  "## Validação (valor e IC 95%)", "",
                  "| dataset | imagens | encontrado + cor certa | recall @op | precisão @op | AP50 det | "
                  "recall pequenos | ms p50 |", "|---|---|---|---|---|---|---|---|"]
        for ds in datasets:
            aval = os.path.join(res, f"avaliacao_val_{ds}_{nome}.json")
            partes.append(f"| {ds} " + linha_metricas(aval))
        for ds, out in comparacoes:
            partes += ["", f"## Comparação com `{ref}` em {ds} (A = referência, B = {nome})", "", "```",
                       out.strip(), "```"]
        with open(resumo, "w") as fh:
            fh.write("\n".join(partes) + "\n")
        print(f"Resumo: {resumo}", flush=True)
    print("\nFila concluída.", flush=True)


if __name__ == "__main__":
    main()
