"""Monta um vídeo MP4 a partir dos quadros de uma sequência do LISA (ex.: daySequence1).

As sequências de teste do LISA são gravações contínuas de câmera de carro, horizontais, de dia e de noite,
com faixas pintadas e semáforos americanos. Servem de vídeo de teste do sistema completo (tracking, faixa,
TARGET) em condições mais representativas que a compilação noturna das primeiras demos, e não entram no treino.

Uso:
  python lisa_sequencia_para_video.py --root data/archive --sequence daySequence1 --out videos/daySequence1.mp4
"""
import argparse
import glob
import os
import re

import cv2

FRAME_RE = re.compile(r"--(\d+)\.(jpg|png)$")


def main():
    p = argparse.ArgumentParser(description="Quadros de uma sequência do LISA -> MP4")
    p.add_argument("--root", default="data/archive")
    p.add_argument("--sequence", default="daySequence1")
    p.add_argument("--out", default=None)
    p.add_argument("--fps", type=float, default=15.0, help="Quadros por segundo do vídeo gerado")
    p.add_argument("--max-frames", type=int, default=0, help="Limita o vídeo aos primeiros N quadros (0 = todos)")
    args = p.parse_args()

    paths = [f for f in glob.glob(os.path.join(args.root, "**", f"{args.sequence}--*.*"), recursive=True)
             if FRAME_RE.search(f) and not any(part.startswith("sample-") for part in f.split(os.sep))]
    unique = {}
    for f in paths:                       # o mesmo quadro pode aparecer em mais de uma pasta
        unique.setdefault(int(FRAME_RE.search(f).group(1)), f)
    frames = [unique[k] for k in sorted(unique)]
    if args.max_frames:
        frames = frames[:args.max_frames]
    if not frames:
        raise SystemExit(f"Nenhum quadro de {args.sequence} encontrado em {args.root}")

    out = args.out or os.path.join("videos", f"{args.sequence}.mp4")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    first = cv2.imread(frames[0])
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    for f in frames:
        img = cv2.imread(f)
        if img is not None and img.shape[:2] == (h, w):
            writer.write(img)
    writer.release()
    print(f"{len(frames)} quadros ({len(frames) / args.fps:.0f} s a {args.fps:g} FPS) -> {out}")


if __name__ == "__main__":
    main()
