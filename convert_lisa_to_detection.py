"""Converte o LISA Traffic Light Dataset para o formato de detecção do Ultralytics (YOLO).

Decisões (ver docs/avaliacao.md):
- Lê só um tipo de anotação por vez (padrão: frameAnnotationsBOX.csv, o semáforo inteiro).
  O LISA traz também frameAnnotationsBULB.csv (só a lâmpada acesa); misturar os dois
  colocaria duas caixas de tamanhos diferentes no mesmo semáforo.
- Separa por CLIPE, não por quadro. Quadros vizinhos de um vídeo são quase idênticos:
  com separação aleatória por quadro, a validação vê cópias do treino e a métrica sai
  otimista (vazamento).
- As sequências contínuas que o LISA reserva para teste (daySequence1/2, nightSequence1/2)
  ficam só no teste, separadas em dia e noite.
- --stride mantém 1 a cada N quadros de cada clipe: quadros vizinhos repetem informação e
  o treino fica muito mais curto.

Uso:
    python convert_lisa_to_detection.py                      # padrão
    python convert_lisa_to_detection.py --stride 5 --test-stride 3 --symlink
"""
import argparse
import glob
import json
import os
import re
import shutil
from collections import Counter, defaultdict

import cv2
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # tqdm é só a barra de progresso
    def tqdm(iterable, **_):
        return iterable

# go* = verde, stop* = vermelho, warning* = amarelo (setas viram a mesma cor)
CLASS_MAP = {
    'go': 0, 'goLeft': 0, 'goForward': 0,
    'stop': 1, 'stopLeft': 1,
    'warning': 2, 'warningLeft': 2,
}
CLASS_NAMES = {0: 'Green', 1: 'Red', 2: 'Yellow'}

TEST_CLIPS = {'daySequence1', 'daySequence2', 'nightSequence1', 'nightSequence2'}
# Clipes de treino separados para validação (o "simulado": é nela que se decide resolução,
# recortes, limiar etc.). Clipes inteiros, de dia e de noite, para não vazar quadros do
# treino. São os 5 clipes usados nos modelos 640/960 atuais.
DEFAULT_VAL_CLIPS = ['dayClip3', 'dayClip5', 'dayClip11', 'nightClip3', 'nightClip5']

CSV_NAMES = {'box': 'frameAnnotationsBOX.csv', 'bulb': 'frameAnnotationsBULB.csv'}
FRAME_RE = re.compile(r'^(?P<clip>.+?)--(?P<frame>\d+)\.(jpg|png)$')


def parse_frame_name(basename):
    """'dayClip1--00042.jpg' -> ('dayClip1', 42). Nomes fora do padrão -> (None, None)."""
    m = FRAME_RE.match(basename)
    if not m:
        return None, None
    return m.group('clip'), int(m.group('frame'))


def is_night(clip):
    return clip.lower().startswith('night')


def split_of(clip, val_clips):
    if clip in TEST_CLIPS:
        return 'test_night' if is_night(clip) else 'test_day'
    if clip in val_clips:
        return 'val'
    return 'train'


def to_yolo(x1, y1, x2, y2, w_img, h_img):
    """Caixa em pixels -> (x_centro, y_centro, largura, altura) normalizados, recortada à imagem.
    Devolve None para caixas degeneradas."""
    x1, x2 = sorted((max(0.0, min(float(x1), w_img)), max(0.0, min(float(x2), w_img))))
    y1, y2 = sorted((max(0.0, min(float(y1), h_img)), max(0.0, min(float(y2), h_img))))
    w, h = x2 - x1, y2 - y1
    if w < 1 or h < 1:
        return None
    return ((x1 + w / 2) / w_img, (y1 + h / 2) / h_img, w / w_img, h / h_img)


def load_annotations(root, kind):
    """Lê todos os CSVs do tipo escolhido, ignorando as pastas sample-* (cópias de clipes
    de treino). Remove linhas repetidas."""
    pattern = os.path.join(root, '**', CSV_NAMES[kind])
    csv_files = [f for f in glob.glob(pattern, recursive=True)
                 if not any(part.startswith('sample-') for part in f.split(os.sep))]
    frames = []
    for f in sorted(csv_files):
        frames.append(pd.read_csv(f, sep=None, engine='python'))
    if not frames:
        return None, csv_files
    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    return df, csv_files


def map_images(root):
    """{nome do arquivo: caminho}, ignorando sample-* (mesmos nomes dos clipes de treino)."""
    image_map = {}
    for ext in ('jpg', 'png'):
        for path in glob.glob(os.path.join(root, '**', f'*.{ext}'), recursive=True):
            if any(part.startswith('sample-') for part in path.split(os.sep)):
                continue
            image_map[os.path.basename(path)] = path
    return image_map


def select_frames(frame_numbers, stride):
    """Mantém 1 a cada `stride` quadros, contando a partir do primeiro anotado do clipe."""
    ordered = sorted(frame_numbers)
    return set(ordered[::stride])


def main():
    parser = argparse.ArgumentParser(description='LISA -> formato YOLO, separado por clipe')
    parser.add_argument('--root', default='data/archive', help='Pasta do LISA extraído')
    parser.add_argument('--out', default='data/detection_dataset', help='Pasta de saída')
    parser.add_argument('--annotation', choices=['box', 'bulb'], default='box',
                        help='box = semáforo inteiro (padrão); bulb = só a lâmpada acesa')
    parser.add_argument('--val-clips', default=','.join(DEFAULT_VAL_CLIPS),
                        help='Clipes de treino usados como validação, separados por vírgula')
    parser.add_argument('--stride', type=int, default=5, help='1 a cada N quadros no treino e na validação')
    parser.add_argument('--test-stride', type=int, default=1, help='1 a cada N quadros no teste')
    parser.add_argument('--val-stride', type=int, default=0,
                        help='1 a cada N quadros na validação (0 = igual a --stride). Mais quadros deixam a '
                             'validação mais estável, mas não mais independente: o IC por blocos mostra o ganho real')
    parser.add_argument('--symlink', action='store_true',
                        help='Cria links para as imagens em vez de copiar (economiza disco; Linux/macOS)')
    args = parser.parse_args()
    val_clips = {c.strip() for c in args.val_clips.split(',') if c.strip()}

    df, csv_files = load_annotations(args.root, args.annotation)
    if df is None:
        print(f"ERRO: nenhum {CSV_NAMES[args.annotation]} encontrado em {args.root}")
        return
    print(f"{len(csv_files)} arquivos {CSV_NAMES[args.annotation]} lidos ({len(df)} anotações).")

    image_map = map_images(args.root)
    print(f"{len(image_map)} imagens encontradas no disco.")

    df['basename'] = df['Filename'].map(os.path.basename)
    parsed = df['basename'].map(parse_frame_name)
    df['clip'] = parsed.map(lambda p: p[0])
    df['frame'] = parsed.map(lambda p: p[1])

    unknown_tags = Counter(df.loc[~df['Annotation tag'].isin(CLASS_MAP), 'Annotation tag'])
    if unknown_tags:
        print(f"Tags ignoradas (fora do mapa de classes): {dict(unknown_tags)}")
    df = df[df['Annotation tag'].isin(CLASS_MAP) & df['clip'].notna()]
    missing = df.loc[~df['basename'].isin(image_map), 'basename'].nunique()
    if missing:
        print(f"Aviso: {missing} quadros anotados sem imagem no disco (ignorados).")
    df = df[df['basename'].isin(image_map)]
    if df.empty:
        print("ERRO: nenhuma anotação corresponde a uma imagem no disco.")
        return

    found_val = val_clips & set(df['clip'])
    if found_val != val_clips:
        print(f"Aviso: clipes de validação não encontrados: {sorted(val_clips - found_val)}")

    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    splits = ['train', 'val', 'test_day', 'test_night']
    for split in splits:
        os.makedirs(os.path.join(args.out, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(args.out, split, 'labels'), exist_ok=True)

    stats = {s: {'images': 0, 'boxes': Counter(), 'clips': set()} for s in splits}
    per_clip = defaultdict(lambda: {'split': None, 'images': 0, 'boxes': 0})
    skipped_boxes = 0
    groups = df.groupby('clip')
    for clip, clip_df in tqdm(groups, desc='clipes'):
        split = split_of(clip, val_clips)
        stride = (args.test_stride if split.startswith('test')
                  else (args.val_stride or args.stride) if split == 'val' else args.stride)
        keep = select_frames(clip_df['frame'].unique(), stride)
        for basename, img_df in clip_df[clip_df['frame'].isin(keep)].groupby('basename'):
            src = image_map[basename]
            img = cv2.imread(src)
            if img is None:
                continue
            h_img, w_img = img.shape[:2]
            lines = []
            for _, row in img_df.iterrows():
                bbox = to_yolo(row['Upper left corner X'], row['Upper left corner Y'],
                               row['Lower right corner X'], row['Lower right corner Y'], w_img, h_img)
                if bbox is None:
                    skipped_boxes += 1
                    continue
                cls = CLASS_MAP[row['Annotation tag']]
                lines.append(f"{cls} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}")
                stats[split]['boxes'][CLASS_NAMES[cls]] += 1
            # Os nomes do LISA já são únicos por clipe ("dayClip1--00042.jpg").
            dst = os.path.join(args.out, split, 'images', basename)
            if args.symlink:
                os.symlink(os.path.abspath(src), dst)
            else:
                shutil.copy(src, dst)
            label = os.path.join(args.out, split, 'labels', os.path.splitext(basename)[0] + '.txt')
            with open(label, 'w') as fh:
                fh.write('\n'.join(lines) + ('\n' if lines else ''))
            stats[split]['images'] += 1
            stats[split]['clips'].add(clip)
            per_clip[clip]['split'] = split
            per_clip[clip]['images'] += 1
            per_clip[clip]['boxes'] += len(lines)

    out_abs = os.path.abspath(args.out)
    names_yaml = ''.join(f"  {i}: {n}\n" for i, n in CLASS_NAMES.items())
    yamls = {
        'data.yaml': "train: train/images\nval: val/images\ntest: [test_day/images, test_night/images]\n",
        'data_test_day.yaml': "train: train/images\nval: val/images\ntest: test_day/images\n",
        'data_test_night.yaml': "train: train/images\nval: val/images\ntest: test_night/images\n",
    }
    for name, body in yamls.items():
        with open(os.path.join(args.out, name), 'w') as fh:
            fh.write(f"path: {out_abs}\n{body}\nnames:\n{names_yaml}")

    manifest = {
        'annotation': args.annotation, 'stride': args.stride, 'test_stride': args.test_stride,
        'val_stride': args.val_stride or args.stride,
        'val_clips': sorted(val_clips), 'test_clips': sorted(TEST_CLIPS),
        'skipped_degenerate_boxes': skipped_boxes,
        'splits': {s: {'images': v['images'], 'boxes': dict(v['boxes']), 'clips': sorted(v['clips'])}
                   for s, v in stats.items()},
        'per_clip': dict(sorted(per_clip.items())),
    }
    with open(os.path.join(args.out, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    print("\nResumo (imagens | caixas por cor | clipes):")
    for s in splits:
        v = stats[s]
        print(f"  {s:<10} {v['images']:>6} | {dict(v['boxes'])} | {len(v['clips'])} clipes")
    print("\nPor clipe (divisão | imagens | caixas):")
    for clip, v in sorted(per_clip.items(), key=lambda kv: (kv[1]['split'], kv[0])):
        print(f"  {clip:<15} {v['split']:<10} {v['images']:>6} {v['boxes']:>6}")
    print(f"\nConcluído. Configuração em {args.out}/data.yaml; resumo em {args.out}/manifest.json")


if __name__ == '__main__':
    main()
