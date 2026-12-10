"""Ajuste fino (fine-tuning) de um detector pré-treinado no COCO (RT-DETR ou YOLO) para as cores do LISA.

O modelo parte dos pesos do COCO (já sabe o que é um semáforo) e aprende a separar
Green/Red/Yellow. A validação usa clipes inteiros fora do treino (ver o conversor), e o
teste (daySequence/nightSequence) não é usado aqui: ele só entra no evaluate.py, uma vez.

Exemplos:
  python train_detection.py                          # GPU 0, 20 épocas
  python train_detection.py --epochs 3 --fraction 0.1 --device cpu   # teste rápido do fluxo
  python train_detection.py --weights yolo11l.pt --name yolo11l_960  # outra arquitetura, mesma receita
"""
import argparse
import os

from modelos import carregar, familia


def main():
    p = argparse.ArgumentParser(description="Fine-tuning (RT-DETR ou YOLO) no LISA")
    p.add_argument("--data", default="data/detection_dataset/data.yaml")
    p.add_argument("--weights", default="rtdetr-l.pt", help="Pesos iniciais do COCO (rtdetr-l.pt, rtdetr-x.pt, yolo11l.pt...); baixados na 1ª vez")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5, help="Para se a validação não melhorar por N épocas")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0", help="'0' para a 1ª GPU, 'cpu' sem GPU")
    p.add_argument("--fraction", type=float, default=1.0, help="Fração do treino usada (teste rápido)")
    p.add_argument("--project", default="runs/detect")
    p.add_argument("--name", default="train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", choices=["nao", "ram", "disk"], default="nao",
                   help="ram: guarda as imagens já decodificadas na memória (treino bem mais rápido "
                        "quando há RAM de sobra; não muda o resultado)")
    p.add_argument("--workers", type=int, default=8, help="Processos que leem e preparam as imagens")
    args = p.parse_args()

    model = carregar(args.weights)
    print(f"Arquitetura: {familia(args.weights)} ({args.weights})")
    model.train(
        data=args.data, epochs=args.epochs, patience=args.patience, imgsz=args.imgsz, batch=args.batch,
        device=args.device, fraction=args.fraction, name=args.name,
        # caminho absoluto: versões novas do Ultralytics aninham um projeto relativo dentro de
        # runs/detect (ficava runs/detect/runs/detect/train)
        project=os.path.abspath(args.project),
        exist_ok=True, seed=args.seed, deterministic=True,
        cache=False if args.cache == "nao" else args.cache, workers=args.workers,
        # Aumentos de dados padrão mantidos: o espelhamento não muda a cor (setas viram a
        # mesma classe) e a variação de matiz padrão é pequena (hsv_h=0.015), então não
        # transforma vermelho em amarelo.
    )
    print(f"Treino finalizado. Pesos: {args.project}/{args.name}/weights/last.pt")


if __name__ == "__main__":
    main()
