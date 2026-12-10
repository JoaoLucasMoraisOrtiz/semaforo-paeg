"""Converte o DriveU Traffic Light Dataset (DTLD, rótulos v2.0) para o formato YOLO do projeto.

O DTLD tem 11 cidades alemãs em zips de 2 a 25 GB. Não cabe tudo extraído no disco, então
o conversor trabalha UMA CIDADE POR VEZ (--cidade) e grava JPGs de 8 bits, ~10x menores que
os TIFFs originais. Depois de convertida, a cidade pode ser apagada (ver baixar_dtld.sh).

Decisões:
  - imagens: TIFF cru do sensor (padrão Bayer, 12 bits em 16). A ordem das cores do padrão
    Bayer é escolhida AUTOMATICAMENTE (--bayer auto): testa as 4 ordens possíveis e fica
    com a que deixa os semáforos rotulados como vermelhos mais vermelhos que verdes, e os
    verdes mais verdes que vermelhos. A taxa de acerto é impressa: tem que ser alta;
  - classes: state red/green/yellow -> Red/Green/Yellow; setas entram na cor (como no LISA);
  - ficam só semáforos DE FRENTE (direction == front) e de veículo: pedestre, bicicleta e
    bonde ficam de fora;
  - semáforos de frente que NÃO viram rótulo mas parecem um semáforo aceso (estado
    red_yellow ou unknown; pictogramas de pedestre/bicicleta/bonde) são cobertos com cinza
    na imagem (--mascarar). Sem isso o modelo aprenderia que "aquilo não é semáforo";
  - divisão: o arquivo de teste oficial vira test_dtld; do treino oficial, 1 em cada
    --val-every SEQUÊNCIAS (pasta de gravação) vai para a validação, escolhida por hash do
    nome: o resultado é o mesmo qualquer que seja a ordem em que as cidades são convertidas;
  - nomes no padrão do projeto ("<sequência>--<quadro>.jpg"), para o bootstrap por blocos.

Uso:
  python convert_dtld_to_detection.py --root ~/dtld --labels ~/dtld/v2.0 --cidade Bochum --out ~/dtld_yolo
  python convert_dtld_to_detection.py --root ~/dtld --labels ~/dtld/v2.0 --cidade Bochum --out ~/dtld_yolo --so-checar
"""
import argparse
import glob
import json
import os
import re
import zlib
from collections import Counter

import cv2
import numpy as np

CLASS_NAMES = {0: 'Green', 1: 'Red', 2: 'Yellow'}
STATE_TO_CLASS = {'green': 0, 'red': 1, 'yellow': 2}
NAO_VEICULO = ('pedestrian', 'bicycle', 'tram')
BAYER = {'BG': cv2.COLOR_BAYER_BG2BGR, 'GB': cv2.COLOR_BAYER_GB2BGR,
         'RG': cv2.COLOR_BAYER_RG2BGR, 'GR': cv2.COLOR_BAYER_GR2BGR}


CIDADES = ('Berlin', 'Bochum', 'Bremen', 'Dortmund', 'Duesseldorf', 'Essen', 'Frankfurt',
           'Fulda', 'Hannover', 'Kassel', 'Koeln')


def partes_da_cidade(image_path):
    """Pedaço do caminho a partir da pasta da cidade, onde quer que ela esteja no caminho
    gravado no JSON: '/scratch/.../Kassel/Kassel1/2015-.../x_k0.tiff' -> [Kassel, Kassel1, 2015-..., x_k0.tiff]."""
    parts = [p for p in re.split(r'[\\/]', image_path) if p]
    for i, p in enumerate(parts):
        if p.lower() in {c.lower() for c in CIDADES}:
            return parts[i:]
    return parts


def cidade_de(image_path):
    return partes_da_cidade(image_path)[0]


def local_path(image_path, root):
    """Caminho no disco: <root>/<Cidade>/<Cidade1>/<sequência>/<arquivo>."""
    return os.path.join(root, *partes_da_cidade(image_path))


def sequence_id(image_path):
    parts = partes_da_cidade(image_path)
    return 'dtld' + re.sub(r'[^0-9A-Za-z]+', '', parts[1] + parts[2])   # Kassel1 + 2015-05-15_14-21-35


def frame_id(image_path):
    """Hora da captura no nome do arquivo (HHMMSS + microssegundos): ordena os quadros."""
    m = re.search(r'_(\d{2})-(\d{2})-(\d{2})-(\d+)_k0', os.path.basename(image_path))
    return int(''.join(m.groups())) if m else zlib.crc32(image_path.encode())


def para_8bits(raw, bayer):
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, BAYER[bayer])
    if raw.dtype == np.uint16:
        raw = np.right_shift(raw, 4)          # 12 bits úteis -> 8 bits
    return np.clip(raw, 0, 255).astype(np.uint8)


def cor_dominante(img, lab):
    """Cor do pedaço mais brilhante da caixa: 'red' se o vermelho supera verde E azul (sem
    olhar o azul, a ordem que troca vermelho por azul passaria no teste), 'green' se o
    verde supera o vermelho, senão None."""
    x, y, w, h = lab['x'], lab['y'], lab['w'], lab['h']
    crop = img[max(0, y):y + h, max(0, x):x + w].reshape(-1, 3).astype(float)
    if len(crop) < 4:
        return None
    bright = crop[crop.max(1) >= np.percentile(crop.max(1), 90)]
    b, g, r = bright.mean(0)
    if r > g and r > b:
        return 'red'
    return 'green' if g > r else None


def escolher_bayer(amostras, root):
    """Testa as 4 ordens do padrão Bayer em semáforos vermelhos/verdes de frente."""
    votos = {k: [0, 0] for k in BAYER}
    for entry in amostras:
        raw = cv2.imread(local_path(entry['image_path'], root), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        for k in BAYER:
            img = para_8bits(raw, k)
            for lab in entry['labels']:
                a = lab['attributes']
                if a.get('direction') != 'front' or a.get('state') not in ('red', 'green') or lab['h'] < 12:
                    continue
                votos[k][0] += cor_dominante(img, lab) == a['state']
                votos[k][1] += 1
    taxas = {k: (ok / n if n else 0.0) for k, (ok, n) in votos.items()}
    return max(taxas, key=taxas.get), taxas, max(n for _, n in votos.values())


def classificar(lab):
    """'rotulo' (classe), 'mascara' (cobrir de cinza) ou 'ignorar'."""
    a = lab['attributes']
    if a.get('direction') != 'front':
        return 'ignorar', None              # de lado/de costas: não dá para ver a lâmpada
    if any(p in a.get('pictogram', '') for p in NAO_VEICULO):
        return 'mascara', None
    cls = STATE_TO_CLASS.get(a.get('state'))
    if cls is None:
        return ('ignorar', None) if a.get('state') == 'off' else ('mascara', None)
    return 'rotulo', cls


def folha_de_conferencia(itens, path):
    """Grade de recortes ampliados com a cor do rótulo, para conferir as cores a olho."""
    tiles = []
    for img, lab, cls in itens[:48]:
        x, y, w, h = lab['x'], lab['y'], lab['w'], lab['h']
        pad = max(w, h)
        crop = img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        if crop.size == 0:
            continue
        tile = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, CLASS_NAMES[cls][0], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % 8:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
    cv2.imwrite(path, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description='DTLD (v2.0) -> YOLO, uma cidade por vez')
    ap.add_argument('--root', required=True, help='Pasta onde as cidades foram extraídas (ex.: ~/dtld)')
    ap.add_argument('--labels', required=True, help='Pasta com os JSON v2.0 (ex.: ~/dtld/v2.0)')
    ap.add_argument('--cidade', required=True, help='Cidade a converter (ex.: Bochum)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--val-every', type=int, default=10, help='1 a cada N sequências do treino vai para validação')
    ap.add_argument('--bayer', default='auto', choices=['auto'] + list(BAYER))
    ap.add_argument('--jpg-qualidade', type=int, default=92)
    ap.add_argument('--sem-mascara', action='store_true', help='Não cobre de cinza os semáforos não usados')
    ap.add_argument('--so-checar', action='store_true', help='Só escolhe o Bayer e gera a folha de conferência')
    args = ap.parse_args()
    root, out = os.path.expanduser(args.root), os.path.expanduser(args.out)

    # A pasta v2.0 traz um JSON por cidade, um com tudo (DTLD_all) e a divisão oficial
    # (DTLD_train / DTLD_test). Só a divisão oficial é usada: os outros repetem as mesmas imagens.
    jsons = {}
    for jf in glob.glob(os.path.join(os.path.expanduser(args.labels), '**', '*.json'), recursive=True):
        nome = os.path.basename(jf).lower()
        if nome in ('dtld_train.json', 'dtld_test.json'):
            jsons['test' if 'test' in nome else 'train'] = jf
    if set(jsons) != {'train', 'test'}:
        raise SystemExit(f"DTLD_train.json e DTLD_test.json não encontrados em {args.labels}")
    entradas, exemplo = [], None
    for kind in ('train', 'test'):
        with open(jsons[kind]) as fh:
            imgs = json.load(fh)['images']
        exemplo = exemplo or (imgs[0]['image_path'] if imgs else None)
        da_cidade = [e for e in imgs if cidade_de(e['image_path']).lower() == args.cidade.lower()]
        print(f"{os.path.basename(jsons[kind])} ({kind}): {len(imgs)} imagens no total, {len(da_cidade)} de {args.cidade}")
        entradas += [(kind, e) for e in da_cidade]
    if not entradas:
        raise SystemExit(f"Nenhuma imagem de {args.cidade}. Exemplo de caminho no JSON: {exemplo}")
    presentes = [(k, e) for k, e in entradas if os.path.exists(local_path(e['image_path'], root))]
    print(f"{len(presentes)} de {len(entradas)} imagens encontradas no disco")
    if not presentes:
        raise SystemExit(f"Nenhuma imagem no disco. Procurei, por exemplo, em: "
                         f"{local_path(entradas[0][1]['image_path'], root)}")

    if args.bayer == 'auto':
        amostra = [e for _, e in presentes[::max(1, len(presentes) // 40)]][:40]
        bayer, taxas, n = escolher_bayer(amostra, root)
        print("Ordem Bayer (acerto da cor em " + str(n) + " semáforos de frente): " +
              ", ".join(f"{k} {v:.0%}" for k, v in sorted(taxas.items(), key=lambda kv: -kv[1])))
        if taxas[bayer] < 0.8:
            print("ATENÇÃO: nenhuma ordem passou de 80%. Confira a folha de conferência antes de seguir.")
    else:
        bayer = args.bayer
    print(f"Usando Bayer {bayer}")

    os.makedirs(out, exist_ok=True)
    conferencia = []
    if args.so_checar:
        for _, e in presentes[::max(1, len(presentes) // 30)]:
            img = para_8bits(cv2.imread(local_path(e['image_path'], root), cv2.IMREAD_UNCHANGED), bayer)
            conferencia += [(img, lab, c) for lab in e['labels'] for t, c in [classificar(lab)] if t == 'rotulo']
        p = os.path.join(out, f'conferencia_{args.cidade}.jpg')
        folha_de_conferencia(conferencia, p)
        print(f"Folha de conferência: {p}")
        return

    for s in ('train', 'val', 'test_dtld'):
        os.makedirs(os.path.join(out, s, 'images'), exist_ok=True)
        os.makedirs(os.path.join(out, s, 'labels'), exist_ok=True)
    stats = {s: {'images': 0, 'boxes': Counter()} for s in ('train', 'val', 'test_dtld')}
    descartes = Counter()
    for i, (kind, e) in enumerate(presentes):
        seq = sequence_id(e['image_path'])
        split = 'test_dtld' if kind == 'test' else ('val' if zlib.crc32(seq.encode()) % args.val_every == 0 else 'train')
        raw = cv2.imread(local_path(e['image_path'], root), cv2.IMREAD_UNCHANGED)
        if raw is None:
            descartes['imagem ilegível'] += 1
            continue
        img = para_8bits(raw, bayer)
        H, W = img.shape[:2]
        cinza = tuple(int(v) for v in np.median(img.reshape(-1, 3), 0))
        linhas = []
        for lab in e['labels']:
            tipo, cls = classificar(lab)
            x1, y1 = max(0, lab['x']), max(0, lab['y'])
            x2, y2 = min(W, lab['x'] + lab['w']), min(H, lab['y'] + lab['h'])
            if x2 - x1 < 1 or y2 - y1 < 1:
                descartes['caixa degenerada'] += 1
                continue
            if tipo == 'rotulo':
                bw, bh = x2 - x1, y2 - y1
                linhas.append(f"{cls} {(x1 + bw / 2) / W:.6f} {(y1 + bh / 2) / H:.6f} {bw / W:.6f} {bh / H:.6f}")
                stats[split]['boxes'][CLASS_NAMES[cls]] += 1
                if len(conferencia) < 48 and i % 7 == 0:
                    conferencia.append((img.copy(), lab, cls))
            else:
                descartes[f"{tipo}: {lab['attributes'].get('state')}/{lab['attributes'].get('pictogram')}"] += 1
                if tipo == 'mascara' and not args.sem_mascara:
                    cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), cinza, -1)
        base = f"{seq}--{frame_id(e['image_path'])}"
        cv2.imwrite(os.path.join(out, split, 'images', base + '.jpg'), img,
                    [cv2.IMWRITE_JPEG_QUALITY, args.jpg_qualidade])
        with open(os.path.join(out, split, 'labels', base + '.txt'), 'w') as fh:
            fh.write('\n'.join(linhas) + ('\n' if linhas else ''))
        stats[split]['images'] += 1
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(presentes)}")

    folha_de_conferencia(conferencia, os.path.join(out, f'conferencia_{args.cidade}.jpg'))
    names = ''.join(f"  {k}: {v}\n" for k, v in CLASS_NAMES.items())
    with open(os.path.join(out, 'data.yaml'), 'w') as fh:
        fh.write(f"path: {os.path.abspath(out)}\ntrain: train/images\nval: val/images\ntest: test_dtld/images\n\nnames:\n{names}")
    manifest = {'cidade': args.cidade, 'bayer': bayer, 'val_every': args.val_every,
                'imagens_no_json': len(entradas), 'imagens_no_disco': len(presentes),
                'splits': {s: {'images': v['images'], 'boxes': dict(v['boxes'])} for s, v in stats.items()},
                'descartes': dict(descartes.most_common())}
    with open(os.path.join(out, f'manifest_{args.cidade}.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(f"\n{args.cidade} (imagens | caixas por cor):")
    for s, v in stats.items():
        print(f"  {s:<10} {v['images']:>6} | {dict(v['boxes'])}")
    print("Descartes mais comuns:", dict(descartes.most_common(8)))
    print(f"Folha de conferência: {out}/conferencia_{args.cidade}.jpg")


if __name__ == '__main__':
    main()
