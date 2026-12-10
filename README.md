> ## 📌 Autoria e divisão do trabalho
>
> Este repositório tem duas partes, separadas também no histórico do git:
>
> | Parte | Autor | Commits |
> |---|---|---|
> | **Base do projeto** (pré-existente) | Igor Gonçalves ([@Bolodarie](https://github.com/Bolodarie/traffic-lights-pro)) | os 9 primeiros commits, de 04/12/2025 |
> | **Melhorias e continuidade** (trabalho avaliado) | João Lucas Morais Ortiz | commits de 2026 em diante |
> | **Avaliação, correção do dataset e alvo** (dez/2026) | Rebeca ([@rebecaruivo](https://github.com/rebecaruivo)) | ver [Revisão de dezembro de 2026](#-revisão-de-dezembro-de-2026-avaliação) |
>
> Detalhes na seção [Contribuições de João Lucas Morais Ortiz](#-contribuições-de-joão-lucas-morais-ortiz) no fim deste arquivo.

# 🚦 Traffic Light Detection com RT-DETR (Transformer)

Este projeto implementa um sistema de detecção e classificação de semáforos em tempo real utilizando **Deep Learning** e **Computer Vision**. 

Diferente de abordagens clássicas de classificação (que apenas dizem a cor de uma imagem recortada), este projeto utiliza um **Vision Transformer (RT-DETR)** para localizar múltiplos semáforos na cena completa e identificar seus estados (Verde, Vermelho, Amarelo) simultaneamente.

## Resultados em resumo (dez/2026)

Medidos nas sequências oficiais de teste do LISA (2.491 imagens de dia, 3.594 de noite) e no teste do Bosch (8.334 imagens), com gabarito.
"Ponta a ponta" = semáforos encontrados **e** com a cor certa. Detalhes e metodologia: [`docs/avaliacao.md`](docs/avaliacao.md).

| Configuração | Ponta a ponta, dia / noite | Tempo por imagem |
|---|---|---|
| RT-DETR-L do COCO + cor por HSV (demos anteriores) | 41% / 26% | — |
| RT-DETR-L ajustado no LISA, 640 px | 67–69% / 60–68% | 32 ms (RTX 5060 Ti) · 470 ms (CPU, OpenVINO FP32) |
| RT-DETR-L ajustado no LISA, 960 px | 72% / 64% | 44 ms (RTX 5060 Ti) |
| RT-DETR-L ajustado no LISA, 960 px + recortes ampliados (`--tiles 2`) | 76% / 73% | 216 ms (RTX 5060 Ti) |
| **RT-DETR-L ajustado em LISA + Bosch, 960 px** (modelo atual) | **79% / 64%** · Bosch: **84%** | — |

- A cor dada pelo modelo está certa em 99,8% dos semáforos encontrados.
- Mais dados renderam mais que ajustes: juntar o Bosch Small Traffic Lights ao treino deu +7 pontos de dia (intervalo de confiança de 95%: +3 a +12) e levou o acerto no teste do Bosch de 13% para 84%. O modelo só-LISA quase não funcionava fora do LISA. A noite ficou igual (o Bosch é todo diurno).
- O gargalo são semáforos minúsculos à noite (10–16 px). Treinar com imagem maior (960 ou 1280 px) não os melhora. No modelo só-LISA, recortes ampliados na inferência ajudaram (32% → 47% à noite); no modelo LISA + Bosch, baixar o limiar de confiança para 0,15 dá o mesmo recall e a mesma precisão sem custo, então os recortes foram descartados.
- Em CPU, OpenVINO FP32 mantém o acerto e é 35% mais rápido que o PyTorch; o INT8 perde ~30% de detecção.
- O sistema completo (detecção, rastreamento, faixa e alvo) roda a ~25 quadros por segundo numa GPU T4.

## 🎯 Objetivo
O projeto foi desenvolvido como parte de um estudo prático sobre **Transformers Visuais**, migrando de arquiteturas CNN tradicionais (como ResNet) para modelos de detecção de objetos de última geração (SOTA).

**Principais Funcionalidades:**
- 🧹 **Pipeline de Engenharia de Dados:** Conversão automática do dataset LISA (CSV/Anotações complexas) para o formato padrão YOLO/Detection.
- 🧠 **Treinamento com RT-DETR:** Utilização da biblioteca Ultralytics para Fine-Tuning do modelo `rtdetr-l` (Large).
- 🎥 **Inferência em Vídeo:** Script para processamento de vídeos reais com visualização de bounding boxes em tempo real.

## 🛠️ Stack Tecnológico
* **Linguagem:** Python 3.10
* **Core:** [Ultralytics](https://github.com/ultralytics/ultralytics) (RT-DETR)
* **Visão Computacional:** OpenCV
* **Manipulação de Dados:** Pandas, Scikit-Learn
* **Dataset:** LISA Traffic Light Dataset

## 📂 Estrutura do Projeto

```text
├── convert_lisa_to_detection.py  # LISA -> formato YOLO, dividido por clipe
├── convert_bosch_to_detection.py # Bosch Small Traffic Lights -> mesmo formato
├── convert_dtld_to_detection.py  # DriveU (DTLD) -> mesmo formato, uma cidade por vez
├── train_detection.py            # Treino (RT-DETR ou YOLO, via modelos.py)
├── evaluate.py, eval_metrics.py  # Avaliação com gabarito, com IC 95%
├── bootstrap.py                  # IC e comparação pareada entre modelos
├── fila.py                       # Fila automática de experimentos
├── run_video_detection.py        # Sistema completo em vídeo (detecção, rastreamento, faixa, alvo)
├── docs/                         # Avaliação, protocolo e roteiro de execução
├── requirements.txt              # Dependências do projeto
└── README.md                     # Documentação
```

🚀 Como Rodar o Projeto
1. Instalação
Clone o repositório e instale as dependências:

Bash

pip install -r requirements.txt
2. Preparação dos Dados
Este projeto utiliza o LISA Traffic Light Dataset.

Baixe o dataset e extraia para a pasta data/archive.

Execute o script de conversão para organizar as pastas e gerar os labels:

Bash

python convert_lisa_to_detection.py
Isso criará a pasta data/detection_dataset pronta para o treino.

3. Treinamento
Para iniciar o treinamento do RT-DETR (Transfer Learning):

Bash

python train_detection.py
Nota: O script está configurado para detectar GPU automaticamente. Se não houver, rodará em CPU (mais lento).

4. Teste / Inferência
Para testar o modelo treinado em um vídeo MP4:

Bash

python run_video_detection.py --video seu_video_teste.mp4
📊 Resultados e Métricas
O modelo é treinado para detectar 3 classes principais:

0: Green (Verde)

1: Red (Vermelho)

2: Yellow (Amarelo)

---

## 🧩 Contribuições de João Lucas Morais Ortiz

### O que já existia (base de Igor Gonçalves)
- `convert_lisa_to_detection.py`: ETL do dataset LISA para o formato YOLO/Detection.
- `train_detection.py`: fine-tuning do RT-DETR-L com Ultralytics.
- `run_video_detection.py` (versão original, ~36 linhas): inferência frame a frame com `model.predict` e `results[0].plot()`, com caminho de vídeo fixo no código.
- `requirements.txt` e a primeira parte deste README.

### O que foi adicionado neste trabalho

| Arquivo | Situação | O que faz |
|---|---|---|
| `lane_detection.py` | **novo** | Detecção da faixa do próprio veículo (ego-lane) com Canny + Transformada de Hough. |
| `run_video_detection.py` | **reescrito** | Tracking com ByteTrack (ID por semáforo), histórico de estado dos últimos 5 frames contra *flickering*, cor do semáforo via HSV, escolha do semáforo **TARGET** alinhado à faixa, frame skipping com cache das detecções, `--imgsz`, `--save` (MP4 com fallback AVI, salva mesmo com CTRL+C), `--display-scale`, `--video`, e escolha automática do modelo (treinado no LISA antes do COCO; OpenVINO → ONNX → `.pt`). Revisão de 13/10/2026: TARGET restrito a semáforos e com casos indeterminados/ambíguos, histórico de cor sem votos repetidos dos quadros pulados, `--model`, `--device`, medição de tempo por quadro e registro JSON de cada execução (versões, pesos, comando, métricas). |
| `lane_detection.py` (revisão) | **alterado** | Retorna `None` e um status (`ok`/`partial`/`none`/`invalid`) quando não encontra a faixa, em vez do centro da imagem; `--lane-roi-bottom` exclui o capô. |
| `export_model.py` | **novo** | Exporta o modelo para ONNX ou OpenVINO, com quantização INT8 (`--data` para calibração) e resolução de entrada configurável. Atenção: o INT8 com calibração padrão zerou as detecções. |
| `cpp_runner/` (`main.cpp`, `CMakeLists.txt`) | **novo** | Esqueleto inicial em C++ com OpenCV DNN: carrega o modelo e executa o *forward*, sem pós-processamento, tracking, faixa ou cor. |
| `DOCUMENTACAO_MELHORIAS.md` | **novo** | Documentação das melhorias de arquitetura. |
| `resultados/` | **novo** | Registros JSON das execuções de demonstração (versões, hashes dos pesos, comandos, tempos, contagens). |
| `requirements-testado.txt` | **novo** | Versões exatas das bibliotecas usadas nas medições. |
| `.gitignore` | **novo** | Exclui pesos, vídeos e datasets do versionamento. |

Para ver exatamente o que mudou em relação à base: `git diff a271f84 HEAD`.

### Como rodar a versão melhorada
```bash
pip install -r requirements.txt
python export_model.py --format openvino --imgsz 640   # opcional: ~29% mais rápido na CPU, mesmas detecções
python run_video_detection.py --video seu_video.mp4 --skip-frames 1 --save
# cada execução grava um registro em resultados/<video>_<data>.json
```
Avaliação com gabarito (teste do LISA) e treino: ver [`docs/roteiro-execucao.md`](docs/roteiro-execucao.md).

---

## 🧪 Revisão de dezembro de 2026: avaliação

Até aqui o projeto media **velocidade**, mas não **acerto**: nenhuma demo tinha gabarito, e todas usaram o modelo
pré-treinado no COCO (classe genérica `traffic light`, cor por HSV). Esta revisão cria a régua e corrige o dataset.
Metodologia completa e resultados: [`docs/avaliacao.md`](docs/avaliacao.md). Passo a passo para rodar: [`docs/roteiro-execucao.md`](docs/roteiro-execucao.md).

| Arquivo | Situação | O que faz |
|---|---|---|
| `convert_lisa_to_detection.py` | **reescrito** | Só caixas BOX (antes misturava BOX e BULB, duas caixas por semáforo); separação **por clipe** (antes aleatória por quadro, com quadros quase idênticos no treino e na validação); sequências oficiais de teste do LISA (`daySequence1/2`, `nightSequence1/2`) só no teste, separadas em dia e noite; `--stride`; `manifest.json` com as contagens. |
| `evaluate.py`, `eval_metrics.py` | **novos** | Avaliação no teste do LISA: AP50 de detecção, mAP50 por cor, precisão/recall e acerto de cor no ponto de operação do vídeo, recall por tamanho, tempo por imagem. Compara modelos nas mesmas imagens. |
| `train_detection.py` | **alterado** | Parâmetros por linha de comando (épocas, parada antecipada, fração, dispositivo, semente). |
| `notebooks/treino_avaliacao_colab.ipynb` | **novo** | Download do LISA, conversão, treino e avaliação numa GPU do Google Colab. |
| `lane_detection.py` | **alterado** | `LaneTracker`: memória da faixa (borda única + largura lembrada; retenção por até N inferências), sempre com status próprio. Compatível com OpenCV 5. |
| `run_video_detection.py` | **alterado** | `--lane-memory`, `--target-ref` (faixa, centro da imagem ou faixa com centro como reserva) e `--audit-every` (quadros + CSV para conferir o TARGET à mão). |
| `color_hsv.py` | **novo** | Cor por HSV separada do script de vídeo (mesmo resultado, verificado), para ser usada também na avaliação. |
| `resumir_conferencia.py` | **novo** | Precisão e cobertura do TARGET a partir da conferência manual. |
| `tests/` | **novo** | Testes das métricas, da cor, da memória da faixa, dos recortes e do bootstrap (`python -m pytest tests`). |

### Rodada de dezembro, parte 3: protocolo, mais dados e escala

Decisões passam a sair da validação, e o teste é aberto uma vez no fim ([`docs/protocolo_avaliacao.md`](docs/protocolo_avaliacao.md)).
Resultados e leitura: [`docs/avaliacao.md`](docs/avaliacao.md), seção 3.4.

| Arquivo | O que faz |
|---|---|
| `bootstrap.py` | Intervalo de confiança de 95% de cada métrica por bootstrap em blocos de quadros seguidos; com dois arquivos, comparação pareada e veredito. `evaluate.py` já sai com o IC e salva `resultados/registros_<nome>.json.gz` (o resultado de cada imagem). |
| `tiling.py` | Recortes ampliados na inferência (`evaluate.py --tiles 2`). |
| `convert_bosch_to_detection.py` | Bosch Small Traffic Lights no mesmo formato do LISA; validação por trechos de todas as gravações; gera `data_lisa_bosch.yaml`. |
| `convert_dtld_to_detection.py`, `baixar_dtld.sh` | DriveU (DTLD, 11 cidades alemãs): converte uma cidade por vez (cores do sensor escolhidas e conferidas automaticamente, só semáforos de veículo de frente, JPG de 8 bits) e apaga os originais, para caber no disco. |
| `modelos.py` | Treino, avaliação e vídeo aceitam RT-DETR (L, X) e YOLO com a mesma receita. |
| `fila.py`, `fila_exemplo.json` | Fila de experimentos: espera a GPU, treina (ou retoma), avalia nas validações de LISA, Bosch e DriveU, compara com a referência e escreve `resultados/resumo_<nome>.md`. |
