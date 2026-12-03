# Roteiro de execução (quinta e sexta)

Três frentes que andam em paralelo. Os nomes são sugestão; troquem à vontade.

| Frente | Quem (sugestão) | Precisa de | Quando |
|---|---|---|---|
| A. Treino e avaliação na GPU | Rebeca | conta Google (Colab) e token do Kaggle | quinta cedo (o treino leva ~2 h) |
| B. CPU de referência e vídeo | João | o PC das medições (Ryzen 7 5700G) e o vídeo original | quinta e sexta |
| C. Conferência e documentação | Igor | só olhar imagens e preencher tabelas | quinta à tarde e sexta |

## Frente A: Colab

1. Abrir `notebooks/treino_avaliacao_colab.ipynb` no Colab (*Arquivo → Abrir notebook → GitHub*), GPU T4.
2. Rodar as células em ordem. Conferir o resumo do conversor: as quatro divisões com imagens e as três cores.
3. Treino: `--epochs 20 --patience 5`. Se o Colab cair, usar a célula de retomada.
4. Avaliação: gera `avaliacao_coco_hsv.json`, `avaliacao_lisa.json` e `avaliacao_lisa_caixa_hsv_cor.json` no Drive.
5. Mandar para o grupo: `best.pt`, `results.png`, `manifest.json` e os três JSONs.

**Feito em 02/12** (Kaggle, 2× T4): números em `docs/avaliacao.md`. Extras para quinta, na mesma GPU, se der tempo
(depois de `git pull` para pegar o `inspecionar_erros.py`):
```bash
# 1. os falsos positivos do dia são erros ou semáforos sem anotação? (gera pranchas de recortes)
python inspecionar_erros.py --model runs/detect/train/weights/best.pt --name lisa --split test_day --device 0
python inspecionar_erros.py --model runs/detect/train/weights/best.pt --name lisa --split test_night --device 0
# 2. o mesmo modelo enxergando a imagem maior: ajuda nos semáforos pequenos?
python evaluate.py --model runs/detect/train/weights/best.pt --name lisa_inferencia_960 --imgsz 960 --device 0
```
Nas pranchas de falsos positivos do dia, contar quantos recortes são semáforos de verdade (sem anotação no LISA)
e anotar em `docs/avaliacao.md`, item 5 da leitura.

## Frente B: PC do João

Quinta (não depende do treino):
```bash
git pull
pip install -r requirements.txt
pip install pytest && python -m pytest tests   # 13 testes devem passar

# três modos do TARGET no vídeo original, com amostra para conferência (cada um ~2 min)
python run_video_detection.py --video ~/Downloads/videCarr.mp4 --model rtdetr-l_openvino_model_640 \
  --no-display --skip-frames 1 --lane-roi-bottom 0.72 --lane-memory 0 --audit-every 15 --log resultados/alvo_A.json
python run_video_detection.py --video ~/Downloads/videCarr.mp4 --model rtdetr-l_openvino_model_640 \
  --no-display --skip-frames 1 --lane-roi-bottom 0.72 --lane-memory 15 --audit-every 15 --log resultados/alvo_B.json
python run_video_detection.py --video ~/Downloads/videCarr.mp4 --model rtdetr-l_openvino_model_640 \
  --no-display --skip-frames 1 --lane-roi-bottom 0.72 --lane-memory 15 --target-ref lane-or-center \
  --audit-every 15 --log resultados/alvo_C.json
```
Mandar as pastas `resultados/auditoria_alvo_A`, `_B` e `_C` para a frente C **sem dizer qual é qual**
(A = memória 0, B = memória 15, C = faixa ou centro). Guardar a correspondência.

Sexta (depois do `best.pt`), com o dataset convertido nesta máquina (`python convert_lisa_to_detection.py --test-stride 3`):
```bash
mkdir -p runs/detect/train/weights && cp best.pt runs/detect/train/weights/
python export_model.py --weights runs/detect/train/weights/best.pt --format openvino --imgsz 640
python export_model.py --weights runs/detect/train/weights/best.pt --format openvino --imgsz 640 \
  --int8 --data data/detection_dataset/data.yaml          # calibração com imagens do LISA
# tempo e acerto em CPU, todos na mesma máquina (--every 5 para caber no tempo)
python evaluate.py --model rtdetr-l_openvino_model_640 --name cpu_coco_hsv --every 5
python evaluate.py --model runs/detect/train/weights/best_openvino_model --name cpu_lisa_openvino_fp32 --every 5
python evaluate.py --model runs/detect/train/weights/best_int8_openvino_model --name cpu_lisa_openvino_int8 --every 5
# vídeo final com o modelo do LISA (a escolha automática já prefere ele)
python run_video_detection.py --video ~/Downloads/videCarr.mp4 --no-display --skip-frames 1 \
  --lane-roi-bottom 0.72 --save --output demos/demo_lisa.mp4 --log resultados/demo_lisa.json
```
O nome exato da pasta INT8 aparece no fim da exportação; usar o que for impresso.
Se o INT8 voltar a zerar as detecções, registrar isso: é um resultado (a quantização padrão não serve para
o RT-DETR), e o FP32 fica como versão recomendada.

## Frente C: conferência e documentação

1. Para cada pasta de auditoria, abrir as imagens em ordem e preencher a coluna `conferencia` do
   `conferencia.csv` com um código por linha: `s`, `c`, `n`, `f` ou `v` (significados em `docs/avaliacao.md`, seção 4).
2. `python resumir_conferencia.py resultados/auditoria_alvo_*/conferencia.csv`
3. Preencher as tabelas de `docs/avaliacao.md` (seções 3 e 4) com os JSONs e o resumo.
4. Escrever as conclusões em 3 a 5 frases: o ajuste fino ajudou? Dia contra noite? Qual modo do TARGET fica?
   Quanto o INT8 custa?

## O que fica pronto na sexta

- Detector avaliado com gabarito, dia e noite, COCO + HSV contra modelo ajustado.
- Tabela de acerto × tempo em CPU para as versões exportadas.
- TARGET conferido em três modos, com a escolha justificada.
- Documentação sem afirmações que os números não sustentam.
