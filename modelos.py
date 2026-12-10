"""Carrega o modelo certo do Ultralytics (RT-DETR ou YOLO) a partir dos pesos.

Os scripts antigos usavam sempre RTDETR(...). Para comparar arquiteturas com a mesma
receita, train/evaluate/vídeo passam a usar carregar(caminho), que decide a classe:
  - pesos iniciais pelo nome: rtdetr-*.pt -> RT-DETR; yolo*.pt -> YOLO;
  - pesos treinados (runs/.../last.pt): lê o tipo de rede salvo no próprio arquivo;
  - modelos exportados (OpenVINO/ONNX): pelo nome; sem pista, RT-DETR (o padrão do projeto).
"""
import os


def familia(caminho):
    nome = os.path.basename(os.path.normpath(caminho)).lower()
    if nome.startswith("rtdetr"):
        return "rtdetr"
    if nome.startswith("yolo"):
        return "yolo"
    if caminho.endswith(".pt") and os.path.exists(caminho):
        import torch
        ckpt = torch.load(caminho, map_location="cpu", weights_only=False)
        rede = ckpt.get("ema") or ckpt.get("model") if isinstance(ckpt, dict) else ckpt
        return "rtdetr" if "RTDETR" in type(rede).__name__ else "yolo"
    return "yolo" if "yolo" in caminho.lower() else "rtdetr"


def carregar(caminho):
    from ultralytics import RTDETR, YOLO
    return RTDETR(caminho) if familia(caminho) == "rtdetr" else YOLO(caminho)
