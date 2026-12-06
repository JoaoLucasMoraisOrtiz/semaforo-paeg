"""Converte o Bosch Small Traffic Lights Dataset (BSTLD) para o mesmo formato YOLO do LISA.

Por que este dataset: o LISA tem só 18 clipes de treino, então qualquer validação tirada dele
tem poucos trechos independentes. O Bosch (Califórnia, 1280x720) traz:
  - treino: 5093 imagens anotadas a cada ~2 s, em várias gravações (quase independentes);
  - teste: 8334 quadros consecutivos a ~15 fps;
  - semáforos muito pequenos (largura mediana ~8,6 px), justamente o nosso gargalo.

Decisões:
  - classes mapeadas pelo prefixo: Green* -> Green, Red* -> Red, Yellow* -> Yellow;
    'off' e desconhecidas são descartadas (o LISA também não tem "apagado");
  - validação por TRECHOS: o treino do Bosch tem só ~7 gravações, então separar gravações
    inteiras daria uma validação de 1 gravação. Mas as imagens são anotadas a cada ~2 s, e
    trechos distantes de uma mesma gravação são ruas diferentes. Cada gravação é cortada em
    trechos de --bloco imagens seguidas (padrão 25, ~50 s de direção); 1 a cada --val-every
    trechos vai para a validação. As --margem imagens de cada lado de um trecho de validação
    são descartadas do treino, para não haver quadro quase igual dos dois lados;
  - o teste oficial vira test_bosch (avaliado à parte, nunca usado para decidir);
  - nomes de saída no padrão do LISA ("<sequência>--<quadro>.png"), para o bootstrap por
    blocos reconhecer a sequência e a ordem dos quadros.

Uso (pasta com dataset_train_rgb e dataset_test_rgb extraídos):
    python convert_bosch_to_detection.py --root data/bosch --out data/bosch_dataset --symlink

Treino conjunto LISA + Bosch: ver data_lisa_bosch.yaml gerado na pasta de saída.
"""
import argparse
import glob
import json
import os
import re
import shutil
from collections import Counter, defaultdict

import yaml

CLASS_NAMES = {0: 'Green', 1: 'Red', 2: 'Yellow'}
PREFIX = (('Green', 0), ('Red', 1), ('Yellow', 2))
W_IMG, H_IMG = 1280, 720


def class_of(label):
    for prefix, cls in PREFIX:
        if label.startswith(prefix):
            return cls
    return None


def to_yolo(b):
    x1, x2 = sorted((max(0.0, min(float(b['x_min']), W_IMG)), max(0.0, min(float(b['x_max']), W_IMG))))
    y1, y2 = sorted((max(0.0, min(float(b['y_min']), H_IMG)), max(0.0, min(float(b['y_max']), H_IMG))))
    w, h = x2 - x1, y2 - y1
    if w < 1 or h < 1:
        return None
    return ((x1 + w / 2) / W_IMG, (y1 + h / 2) / H_IMG, w / W_IMG, h / H_IMG)


def find_yaml(root, name):
    hits = glob.glob(os.path.join(root, '**', name), recursive=True)
    return hits[0] if hits else None


def index_images(root):
    """{(pasta-mãe, arquivo): caminho} e {arquivo: [caminhos]} de todos os .png."""
    by_name = defaultdict(list)
    for p in glob.glob(os.path.join(root, '**', '*.png'), recursive=True):
        by_name[os.path.basename(p)].append(p)
    return by_name


def resolve(entry_path, yaml_dir, by_name, kind):
    """O yaml de treino usa caminhos relativos; o de teste traz caminhos absolutos da máquina
    da Bosch. Tenta o relativo e, se não existir, procura pelo nome do arquivo, só entre as
    imagens da mesma divisão (treino e teste repetem números de arquivo)."""
    cand = os.path.normpath(os.path.join(yaml_dir, entry_path))
    if os.path.exists(cand):
        return cand
    hits = [h for h in by_name.get(os.path.basename(entry_path), [])
            if f"{os.sep}{kind}{os.sep}" in os.path.abspath(h)]
    parent = os.path.basename(os.path.dirname(entry_path))
    same_parent = [h for h in hits if os.path.basename(os.path.dirname(h)) == parent]
    if len(same_parent) == 1:
        return same_parent[0]
    return hits[0] if len(hits) == 1 else None


def sequence_of(path, kind):
    if kind == 'test':
        return 'boschTest'
    parent = os.path.basename(os.path.dirname(path))
    return 'bosch_' + re.sub(r'[^0-9A-Za-z]+', '', parent.replace('_bag', ''))


def main():
    ap = argparse.ArgumentParser(description='Bosch Small Traffic Lights -> YOLO, separado por gravação')
    ap.add_argument('--root', default='data/bosch', help='Pasta com o BSTLD extraído (train.yaml, test.yaml, rgb/)')
    ap.add_argument('--out', default='data/bosch_dataset')
    ap.add_argument('--val-every', type=int, default=5, help='1 a cada N trechos de treino vai para a validação')
    ap.add_argument('--bloco', type=int, default=25, help='Imagens seguidas por trecho (~2 s entre imagens)')
    ap.add_argument('--margem', type=int, default=2,
                    help='Imagens descartadas do treino de cada lado de um trecho de validação')
    ap.add_argument('--test-stride', type=int, default=1, help='1 a cada N quadros do teste')
    ap.add_argument('--lisa', default='data/detection_dataset', help='Pasta do LISA convertido (para o yaml conjunto)')
    ap.add_argument('--symlink', action='store_true')
    args = ap.parse_args()

    by_name = index_images(args.root)
    print(f"{sum(map(len, by_name.values()))} imagens .png encontradas em {args.root}")

    entries = []   # (kind, caminho resolvido, boxes)
    for kind, yname in (('train', 'train.yaml'), ('test', 'test.yaml')):
        ypath = find_yaml(args.root, yname)
        if not ypath:
            print(f"Aviso: {yname} não encontrado")
            continue
        with open(ypath) as fh:
            data = yaml.safe_load(fh)
        missing = 0
        for e in data:
            p = resolve(e['path'], os.path.dirname(ypath), by_name, kind)
            if p is None:
                missing += 1
                continue
            entries.append((kind, p, e.get('boxes', [])))
        print(f"{yname}: {len(data)} entradas, {missing} sem imagem no disco")

    def frame_num(path):
        digits = re.sub(r'\D', '', os.path.splitext(os.path.basename(path))[0])
        return int(digits) if digits else 0

    # Trechos de validação: dentro de cada gravação, em ordem de quadro
    split_of_path, by_seq = {}, defaultdict(list)
    for kind, p, _ in entries:
        if kind == 'train':
            by_seq[sequence_of(p, 'train')].append(p)
    n_val_blocks = n_dropped = 0
    for seq, paths in by_seq.items():
        paths.sort(key=frame_num)
        n = len(paths)
        is_val = [((i // args.bloco) % args.val_every) == args.val_every // 2 for i in range(n)]
        for i, p in enumerate(paths):
            if is_val[i]:
                split_of_path[p] = 'val'
            elif any(is_val[j] for j in range(max(0, i - args.margem), min(n, i + args.margem + 1))):
                split_of_path[p] = None          # vizinho de um trecho de validação: fora
                n_dropped += 1
            else:
                split_of_path[p] = 'train'
        n_val_blocks += len({i // args.bloco for i in range(n) if is_val[i]})

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    splits = ('train', 'val', 'test_bosch')
    for s in splits:
        os.makedirs(os.path.join(args.out, s, 'images'), exist_ok=True)
        os.makedirs(os.path.join(args.out, s, 'labels'), exist_ok=True)

    stats = {s: {'images': 0, 'boxes': Counter(), 'sequences': set()} for s in splits}
    ignored = Counter()
    test_seen = 0
    for kind, path, boxes in sorted(entries, key=lambda t: (t[0], sequence_of(t[1], t[0]), frame_num(t[1]))):
        seq = sequence_of(path, kind)
        if kind == 'test':
            test_seen += 1
            if (test_seen - 1) % args.test_stride:
                continue
            split = 'test_bosch'
        else:
            split = split_of_path[path]
            if split is None:
                continue
        lines = []
        for b in boxes:
            cls = class_of(b['label'])
            bb = to_yolo(b) if cls is not None else None
            if bb is None:
                ignored[b['label']] += 1
                continue
            lines.append(f"{cls} {bb[0]:.6f} {bb[1]:.6f} {bb[2]:.6f} {bb[3]:.6f}")
            stats[split]['boxes'][CLASS_NAMES[cls]] += 1
        frame = re.sub(r'\D', '', os.path.splitext(os.path.basename(path))[0]) or '0'
        base = f"{seq}--{int(frame):06d}"
        dst = os.path.join(args.out, split, 'images', base + '.png')
        if args.symlink:
            os.symlink(os.path.abspath(path), dst)
        else:
            shutil.copy(path, dst)
        with open(os.path.join(args.out, split, 'labels', base + '.txt'), 'w') as fh:
            fh.write('\n'.join(lines) + ('\n' if lines else ''))
        stats[split]['images'] += 1
        stats[split]['sequences'].add(seq)

    out_abs = os.path.abspath(args.out)
    lisa_abs = os.path.abspath(args.lisa)
    names = ''.join(f"  {i}: {n}\n" for i, n in CLASS_NAMES.items())
    with open(os.path.join(args.out, 'data.yaml'), 'w') as fh:
        fh.write(f"path: {out_abs}\ntrain: train/images\nval: val/images\ntest: test_bosch/images\n\nnames:\n{names}")
    # Treino conjunto: caminhos absolutos para as duas pastas
    with open(os.path.join(args.out, 'data_lisa_bosch.yaml'), 'w') as fh:
        fh.write(f"train:\n  - {lisa_abs}/train/images\n  - {out_abs}/train/images\n"
                 f"val:\n  - {lisa_abs}/val/images\n  - {out_abs}/val/images\n\nnames:\n{names}")

    manifest = {'val_every': args.val_every, 'bloco': args.bloco, 'margem': args.margem,
                'test_stride': args.test_stride, 'train_recordings': len(by_seq),
                'val_blocks': n_val_blocks, 'dropped_margin_images': n_dropped, 'ignored_labels': dict(ignored),
                'splits': {s: {'images': v['images'], 'boxes': dict(v['boxes']), 'sequences': len(v['sequences'])}
                           for s, v in stats.items()}}
    with open(os.path.join(args.out, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print("\nResumo (imagens | caixas por cor | gravações):")
    for s in splits:
        v = stats[s]
        print(f"  {s:<11} {v['images']:>6} | {dict(v['boxes'])} | {len(v['sequences'])}")
    print(f"Rótulos descartados: {dict(ignored)}")
    print(f"Validação: {n_val_blocks} trechos de até {args.bloco} imagens, tirados de {len(by_seq)} gravações; "
          f"{n_dropped} imagens de margem fora do treino")
    if not os.path.isdir(os.path.join(args.lisa, 'train', 'images')):
        print(f"ATENÇÃO: {args.lisa}/train/images não existe; o data_lisa_bosch.yaml não vai funcionar. "
              f"Rode de novo com --lisa apontando para o LISA convertido.")
    print(f"\nConcluído: {args.out}/data.yaml (só Bosch) e {args.out}/data_lisa_bosch.yaml (LISA + Bosch)")


if __name__ == '__main__':
    main()
