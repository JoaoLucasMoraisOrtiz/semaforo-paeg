# Avaliação: metodologia, achados e resultados

## 1. Por que avaliar

As demos anteriores mediam só tempo (quadros por segundo) e contagens (quantos semáforos apareceram,
quantas vezes a faixa foi encontrada). Contagem não diz se a detecção está **certa**: um poste de luz
marcado como "Red" conta como detecção. Para dizer se o sistema funciona é preciso um **gabarito**.

Três perguntas, cada uma com a sua régua:

| Pergunta | Régua | Onde |
|---|---|---|
| O detector encontra os semáforos e acerta a cor? | Sequências de teste do LISA, que têm caixas e cores anotadas | `evaluate.py` |
| Quanto a otimização (OpenVINO, INT8, resolução) custa em acerto? | A mesma régua, rodando cada versão exportada | `evaluate.py --model <exportado>` |
| O sistema aponta o semáforo certo (TARGET)? | Conferência manual de uma amostra de quadros do vídeo | `--audit-every` + `resumir_conferencia.py` |

## 2. Problemas encontrados no preparo do dataset (corrigidos)

1. **Duas anotações por semáforo.** O LISA traz, para cada clipe, `frameAnnotationsBOX.csv` (o semáforo
   inteiro) e `frameAnnotationsBULB.csv` (só a lâmpada acesa). O conversor anterior lia todo `*.csv`, então
   cada semáforo entrava no treino com duas caixas de tamanhos diferentes, uma dentro da outra. O modelo
   recebia como certo duas respostas incompatíveis para o mesmo objeto. Agora só BOX é usado (`--annotation`).
2. **Vazamento entre treino e validação.** A separação era aleatória por quadro. Os quadros do LISA vêm de
   vídeos: o quadro 41 e o 42 de um clipe são quase idênticos, e iam um para o treino e outro para a
   validação. A validação media memorização, não generalização. Agora a separação é **por clipe**
   (`dayClip5`, `dayClip11` e `nightClip3` inteiros na validação).
3. **Teste oficial misturado ao treino.** As sequências contínuas que o LISA reserva para teste
   (`daySequence1/2`, `nightSequence1/2`) entravam no treino. Agora ficam só no teste, e separadas em dia
   e noite, porque o comportamento é muito diferente nas duas condições.
4. **Pastas `sample-*`** repetem quadros de clipes de treino; são ignoradas.

O `manifest.json` gerado pelo conversor registra quantas imagens e caixas de cada cor caíram em cada divisão.

## 3. Métricas do detector (`evaluate.py`)

Uma detecção é **acerto** se a sua caixa cobre a do gabarito com IoU ≥ 0,5 (interseção dividida pela união),
e cada caixa do gabarito só pode ser acertada uma vez.

- **AP50 de detecção (qualquer cor):** o semáforo foi encontrado? Ignora a cor, por isso compara de forma
  justa o modelo COCO (que só conhece "traffic light") com o modelo ajustado no LISA.
- **mAP50 por cor:** encontrado **e** com a cor certa (média do AP de verde, vermelho e amarelo).
- **Ponto de operação (confiança 0,3, a mesma do vídeo):** precisão, recall, acerto de cor entre os
  encontrados, recall por tamanho do semáforo (pequeno < 20 px, médio 20–40 px, grande ≥ 40 px de altura) e
  matriz de confusão de cores.
- **Tempo por imagem** (média, p50, p95), só comparável entre execuções na mesma máquina.

AP (*average precision*) resume a curva precisão × recall de todas as confianças em um número entre 0 e 1.
Por isso a avaliação roda com confiança mínima de 0,01 e aplica o ponto de operação depois.

### Experimentos

| Nome | Modelo | Cor vem de | Pergunta que responde |
|---|---|---|---|
| `coco_hsv` | `rtdetr-l.pt` (COCO) | HSV | Como estava a demo |
| `lisa` | ajustado no LISA | classe do modelo | O ajuste fino ajuda? |
| `lisa_caixa_hsv_cor` | ajustado no LISA | HSV | O ganho vem de *achar* melhor ou de *classificar a cor* melhor? |
| `lisa_openvino_fp32` | exportado | classe | A exportação muda o acerto? |
| `lisa_openvino_int8` | exportado, INT8 calibrado no LISA | classe | Quanto acerto o INT8 custa, e quanto tempo economiza? |

### Treino

Kaggle, 2 GPUs T4, Ultralytics 8.4.225. Divisões do conversor (`--stride 5 --test-stride 3`):

| Divisão | Imagens | Verde | Vermelho | Amarelo |
|---|---|---|---|---|
| treino (15 clipes) | 2.836 | 3.656 | 3.904 | 235 |
| validação (dayClip5, dayClip11, nightClip3) | 775 | 1.196 | 1.328 | 79 |
| teste dia (daySequence1/2) | 2.491 | 2.569 | 3.283 | 151 |
| teste noite (nightSequence1/2) | 3.594 | 5.842 | 7.046 | 336 |

20 épocas pedidas, parada antecipada na 14ª (sem melhora por 5 épocas); melhor época: 9ª, com mAP50 de 0,69 na
validação (verde 0,70, vermelho 0,87, amarelo 0,50). 24 minutos de treino. As curvas de validação oscilam bastante
de uma época para outra (0,51 a 0,69), sinal de que a validação, com 3 clipes, é pequena: a escolha da época
tem incerteza.

### Resultados no teste (GPU)

Mesmas imagens para os três experimentos; IoU ≥ 0,5; ponto de operação na confiança 0,3. "Ponta a ponta" =
semáforos encontrados **e** com a cor certa, sobre todos os do gabarito. Recall por tamanho = altura da caixa
< 20 px / 20–40 px / ≥ 40 px.

| Experimento | Divisão | AP50 det. | mAP50 cor | Precisão | Recall | Cor certa | Ponta a ponta | Recall por tamanho |
|---|---|---|---|---|---|---|---|---|
| coco_hsv | dia | 0,249 | 0,265 | 0,231 | 0,547 | 0,755 | 0,413 | 0,30 / 0,60 / 0,66 |
| coco_hsv | noite | 0,130 | 0,096 | 0,242 | 0,269 | 0,969 | 0,260 | 0,04 / 0,37 / 0,37 |
| lisa | dia | **0,564** | **0,574** | 0,533 | 0,690 | **0,998** | **0,689** | 0,54 / 0,67 / 0,85 |
| lisa | noite | **0,675** | **0,639** | 0,743 | 0,680 | **0,998** | **0,679** | 0,42 / 0,72 / 0,87 |
| lisa_caixa_hsv_cor | dia | 0,564 | 0,374 | 0,533 | 0,690 | 0,753 | 0,520 | 0,54 / 0,67 / 0,85 |
| lisa_caixa_hsv_cor | noite | 0,675 | 0,483 | 0,743 | 0,680 | 0,965 | 0,656 | 0,42 / 0,72 / 0,87 |

O tempo por imagem na GPU (~65 ms, igual nos três) não é comparável com CPU e não entra na conclusão.

### Leitura

1. **O ajuste fino resolve a maior parte do problema.** Encontrar o semáforo com a cor certa (ponta a ponta) passa
   de 41% para 69% de dia e de 26% para 68% à noite. O COCO quase não enxerga semáforos à noite (recall 27%) e
   praticamente nenhum pequeno (4%).
2. **O ganho tem duas partes, separadas pelo terceiro experimento.** De dia, o mAP50 por cor sobe de 0,265 para
   0,374 só por trocar as caixas (o modelo do LISA encontra mais semáforos), e de 0,374 para 0,574 por trocar a
   cor do HSV pela classe do modelo.
3. **Onde o HSV erra:** de dia, metade dos verdes encontrados vira "Unknown" (884 de 1.749). Causa provável: a faixa de
   verde do HSV (matiz 40–90) não cobre o verde dos semáforos, que tende ao azul-esverdeado (a conferir nos recortes). À noite, o erro típico é amarelo
   lido como vermelho (148 de 199): provavelmente porque, à noite, o âmbar saturado fica perto do vermelho no matiz. Com o modelo do LISA, a
   cor está certa em 99,8% dos semáforos encontrados.
4. **O gargalo agora é encontrar, não classificar.** Cerca de 31% dos semáforos não são encontrados, e o recall
   cai muito nos pequenos (54% de dia, 42% à noite, contra 85–87% nos grandes). As imagens do LISA têm 1280×960 e o
   modelo as reduz para 640: um semáforo de 15 px vira um de 7 px. Próximo experimento natural: avaliar (e depois
   treinar) com `--imgsz 960`.
5. **Noite melhor que dia, mesmo com mais dia no treino (11 de 15 clipes).** A diferença está na precisão (0,53 de
   dia contra 0,74 à noite), não no recall. Duas hipóteses: semáforos acesos à noite têm mais contraste, ou parte
   dos "falsos positivos" do dia são semáforos reais que o gabarito do LISA não anotou (por exemplo, os de outras
   vias). Verificável com `inspecionar_erros.py --split test_day`: olhar as pranchas de falsos positivos e contar.
6. **Amarelo é raro** (3% das caixas no treino). O AP do amarelo é o mais baixo à noite (0,53) e na validação
   (0,50). Com só 151 + 336 amarelos no teste, esse número tem mais incerteza que os outros.

### Resultados em CPU (exportação)

*Preencher com `evaluate.py --every 5` no PC de referência (Ryzen 7 5700G).*

| Experimento | Divisão | AP50 det. | mAP50 cor | Ponta a ponta | ms/imagem (p50) |
|---|---|---|---|---|---|
| cpu_coco_hsv (OpenVINO FP32) | dia | | | | |
| cpu_coco_hsv (OpenVINO FP32) | noite | | | | |
| cpu_lisa_openvino_fp32 | dia | | | | |
| cpu_lisa_openvino_fp32 | noite | | | | |
| cpu_lisa_openvino_int8 | dia | | | | |
| cpu_lisa_openvino_int8 | noite | | | | |

## 4. Seleção do TARGET

### Diagnóstico no vídeo de demonstração

O vídeo das demos é uma compilação noturna, com chuva, cortes entre trechos e marcas d'água. Medindo a
detecção de faixa nos quadros de inferência da demo (`demos/demo_curta_openvino_fp32_640.mp4`, 357
inferências, a mesma configuração do registro `demo_openvino_fp32_640.json`):

- a faixa com as duas bordas só aparece em **14%** das inferências; em 36% só uma borda é vista (o vídeo é
  vertical e estreito, então uma das bordas costuma ficar fora da imagem) e em 51% nenhuma;
- parte dos "ok" é falsa: as linhas vêm do logotipo animado da marca d'água ou de reflexos no asfalto molhado;
- **dentro dos cruzamentos não há faixa pintada.** No último trecho, onde estão os semáforos vermelhos, a
  faixa não é encontrada em nenhum quadro. A referência some justamente onde o TARGET mais importa.

### O que mudou

- **Memória da faixa (`LaneTracker`, `--lane-memory 15`):** com uma borda só, o centro é estimado pela
  largura medida há pouco; sem nenhuma, o último centro vale por até 15 inferências (1 s com
  `--skip-frames 1`). Cada estimativa tem status próprio (`one_border`, `held`) e aparece em laranja na tela.
  No vídeo da demo, a referência fica disponível em **69%** das inferências (antes 14%). Disponível não quer
  dizer certa: a retenção atravessa cortes da compilação, por isso a conferência manual abaixo.
- **`--target-ref`:** `lane` (padrão), `center` (centro da imagem, supondo câmera centrada) ou
  `lane-or-center` (faixa; centro quando não houver faixa). Sempre registrado de onde veio a referência.

### Conferência manual

`--audit-every 15` salva 1 a cada 15 inferências como imagem, mais um `conferencia.csv`. Uma pessoa preenche
a coluna `conferencia` olhando cada imagem:

| Código | Significado |
|---|---|
| `s` | alvo certo e cor certa |
| `c` | alvo certo, cor errada |
| `n` | alvo errado |
| `f` | havia um semáforo para a faixa do carro e o sistema ficou indeterminado |
| `v` | indeterminado, e de fato não havia alvo (certo) |

`python resumir_conferencia.py <csv>` calcula a **precisão do alvo** (dos alvos apontados, quantos eram o
semáforo certo), a **cobertura** (dos quadros com alvo, em quantos ele foi apontado) e o acerto ponta a
ponta. Para comparar os modos, a conferência deve ser feita **sem saber qual modo gerou cada pasta**.

| Modo | Quadros conferidos | Precisão do alvo | Cobertura | Alvo e cor certos |
|---|---|---|---|---|
| `lane --lane-memory 0` (como antes) | | | | |
| `lane --lane-memory 15` | | | | |
| `lane-or-center` | | | | |

## 5. Limitações conhecidas

- O LISA é de San Diego (EUA), com semáforos horizontais e verticais americanos; o vídeo da demo é de outro
  lugar e em condição muito pior (noite e chuva). O teste do LISA mede o detector; o vídeo mostra o sistema
  numa condição difícil, sem gabarito além da conferência manual.
- A conferência manual é de uma pessoa, numa amostra pequena.
- Tempo real em CPU não foi atingido na melhor configuração com detecções (7,7 quadros/s contra 30 do vídeo).
