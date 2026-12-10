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
| lisa_inferencia_960 | dia | 0,539 | 0,555 | 0,500 | 0,666 | 0,999 | 0,666 | 0,52 / 0,68 / 0,77 |
| lisa_inferencia_960 | noite | 0,697 | 0,605 | 0,730 | 0,685 | 0,999 | 0,684 | 0,45 / 0,73 / 0,86 |

O tempo por imagem na GPU (~65 ms em 640, ~116 ms em 960) não é comparável com CPU e não entra na conclusão.
`lisa_inferencia_960` é o mesmo modelo (treinado em 640) recebendo a imagem em 960.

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
   modelo as reduz para 640: um semáforo de 15 px vira um de 7 px. **Só aumentar a entrada na hora de usar não
   resolve** (e treinar em 960 também não resolve os pequenos; seção 3.2): com o mesmo modelo em 960, o recall dos pequenos quase não muda (0,54 → 0,52 de dia; 0,42 → 0,45 à
   noite) e o dos grandes cai de dia (0,85 → 0,77), porque o modelo aprendeu semáforos no tamanho em que os viu no
   treino. O treino em 960 foi feito depois (seção 3.2).
5. **Noite melhor que dia, mesmo com mais dia no treino (11 de 15 clipes).** A diferença está na precisão (0,53 de
   dia contra 0,74 à noite), não no recall. A inspeção dos erros (seção 3.1) mostra que a maior parte dos
   "falsos positivos" do dia são semáforos reais: a precisão medida é um **limite inferior**, e a diferença entre
   dia e noite vem em boa parte do gabarito, não do modelo.
6. **Amarelo é raro** (3% das caixas no treino). O AP do amarelo é o mais baixo à noite (0,53) e na validação
   (0,50). Com só 151 + 336 amarelos no teste, esse número tem mais incerteza que os outros.

### 3.1 Inspeção dos erros (`inspecionar_erros.py`)

80 falsos positivos e 80 semáforos perdidos por divisão, sorteados entre 400 imagens de teste (confiança 0,3), em
`resultados/erros_lisa_test_day/` e `resultados/erros_lisa_test_night/`. Contagem visual das pranchas:

- **Falsos positivos de dia: a grande maioria é semáforo de verdade, aceso e virado para a câmera**, que o gabarito
  não anotou ou anotou com uma caixa que não se sobrepõe o suficiente (IoU < 0,5). Uma parte menor são semáforos
  apagados ou de lado; erros de fato são poucos (fachada de prédio, letreiro de caminhão, céu estourado pelo sol).
- **Os mesmos semáforos aparecem nas duas pranchas do dia.** Quando a caixa do gabarito está deslocada em relação à
  lâmpada (por exemplo, cobrindo o poste abaixo dela), o modelo acerta o semáforo, mas a métrica conta um falso
  positivo (a caixa do modelo) e um perdido (a do gabarito). Esse erro de régua pesa mais nos semáforos pequenos, em
  que poucos pixels de deslocamento derrubam o IoU.
- **Falsos positivos à noite:** também majoritariamente semáforos reais; os erros de fato são lanternas e faróis de
  carros e luzes de rua.
- **Perdidos à noite:** quase todos minúsculos (10–16 px de altura, borrados) ou o oposto, lâmpadas tão fortes que o
  halo esconde a forma do semáforo.

Conclusão: as métricas de detecção de dia **subestimam** o modelo. Para quantificar, a mesma avaliação com IoU 0,3
(`evaluate.py --iou 0.3`) separaria o que é erro de localização do que é erro de detecção (não executado).

### Resultados em CPU (exportação)

CPU do Kaggle, 1 a cada 10 imagens de teste (250 de dia, 360 de noite), todas as versões na mesma máquina. Os valores
do PyTorch em CPU batem com os da avaliação completa em GPU (0,551 contra 0,564 de dia; 0,675 contra 0,675 à noite),
então a amostra representa bem o teste.

| Versão | Divisão | AP50 det. | mAP50 cor | Ponta a ponta | ms/imagem (p50) |
|---|---|---|---|---|---|
| COCO, OpenVINO FP32 (demos antigas) | dia | 0,260 | 0,297 | 0,419 | 466 |
| COCO, OpenVINO FP32 (demos antigas) | noite | 0,129 | 0,095 | 0,249 | 466 |
| LISA, PyTorch | dia | 0,551 | 0,571 | 0,677 | 723 |
| LISA, PyTorch | noite | 0,675 | 0,622 | 0,679 | 733 |
| **LISA, OpenVINO FP32** | dia | **0,549** | **0,569** | **0,675** | **470** |
| **LISA, OpenVINO FP32** | noite | **0,677** | **0,626** | **0,679** | **474** |
| LISA, OpenVINO INT8 (calibrado no LISA) | dia | 0,393 | 0,432 | 0,613 | 375 |
| LISA, OpenVINO INT8 (calibrado no LISA) | noite | 0,471 | 0,425 | 0,573 | 379 |

- **OpenVINO FP32 é "de graça":** mesmo acerto do PyTorch, 35% mais rápido. É a versão recomendada para CPU.
- **INT8:** com a calibração padrão (imagens do COCO) o modelo não detectava nada; calibrado com imagens do LISA, volta
  a funcionar. Mas custa caro: o AP50 de detecção cai 28–30% para ganhar 20% de velocidade sobre o FP32. A
  quantização de 8 bits é conhecida por afetar as camadas de atenção dos transformers; quantização mista (manter
  essas camadas em FP32) seria o próximo passo, não testado.
- **Tempo real em CPU continua fora de alcance:** ~2 imagens por segundo na CPU do Kaggle. Na GPU (T4), o sistema
  completo roda a ~25 quadros por segundo (seção 4).

### 3.2 Resolução de entrada: treino em 640 contra 960

Pergunta: treinar com a imagem maior resolve o gargalo dos semáforos pequenos? Para a comparação ser justa, os dois
modelos foram treinados de novo **com a mesma receita, na mesma máquina** (RTX 5060 Ti, Ultralytics 8.4.225):

- nova divisão, com 5 clipes de validação em vez de 3 (`--val-clips dayClip3,dayClip5,dayClip11,nightClip3,nightClip5`):
  2.507 imagens de treino e 1.104 de validação; **o teste é o mesmo** (2.491 de dia, 3.594 de noite);
- 20 épocas, sem parada antecipada (`--patience 0`), avaliando o **modelo da última época** (`last.pt`). Com a validação
  pequena e instável, escolher a "melhor época" por ela adicionaria ruído; com a receita fixa, nenhuma decisão depende
  da validação, e quem mede é o teste.

| | 640 px (`lisa_640_last`) | 960 px (`lisa_960_v2_last`) |
|---|---|---|
| AP50 de detecção, dia / noite | 0,562 / 0,686 | **0,643 / 0,716** |
| mAP50 por cor, dia / noite | 0,571 / 0,656 | 0,711 / 0,643 |
| Precisão @0,3, dia / noite | 0,607 / 0,845 | 0,664 / 0,871 |
| Ponta a ponta, dia / noite | 0,673 / 0,603 | **0,715 / 0,638** |
| Recall pequenos (< 20 px), dia / noite | 0,68 / 0,31 | 0,68 / 0,32 |
| Recall médios (20–40 px), dia / noite | 0,69 / 0,60 | 0,74 / 0,65 |
| Recall grandes (≥ 40 px), dia / noite | 0,65 / 0,88 | 0,72 / 0,92 |
| ms por imagem (5060 Ti, p50) | 32 | 44 |

- **Treinar em 960 melhora a detecção** (+8 pontos de AP50 de dia, +3 à noite; +4 pontos ponta a ponta), ao custo de
  37% mais tempo por imagem. O `best.pt` do 960 dá números próximos (AP50 0,613 / 0,713).
- **Mas o ganho não vem dos pequenos, que ficam iguais.** Vem dos médios e grandes. Os semáforos que o modelo perde à
  noite têm 10–16 px e estão borrados (seção 3.1): a imagem maior não traz um detalhe que a câmera não captou. A
  hipótese de que a redução de 1280 para 640 px era a causa do gargalo não se confirmou.
- **Recomendação:** 960 px quando há GPU (ainda acima de 20 imagens por segundo); 640 px em OpenVINO FP32 para CPU,
  onde 960 seria cerca de 2,25 vezes mais lento.
- **Variação entre treinos:** a detecção geral do 640 se repetiu entre o treino do Kaggle e este (AP50 de dia 0,564 e
  0,562), mas o recall por tamanho mudou bastante (grandes de dia: 0,85 contra 0,65). Com um treino por configuração,
  a quebra por tamanho é indicativa; a detecção geral é a comparação mais firme.
- O 960 avaliado na época 2 de um treino interrompido (`avaliacao_lisa_treino_960_ep2.json`, AP50 0,613 / 0,628) ficou
  registrado só como histórico.

### 3.3 Treino em 1280 e recortes ampliados na inferência (tiling)

Dois testes finais sobre o gargalo dos semáforos pequenos, ambos com o teste de sempre:

| | 960 px (`lisa_960_v2_last`) | 1280 px (`bateria_r1280`) | 960 px + recortes (`lisa_960_tiles2`) |
|---|---|---|---|
| AP50 de detecção, dia / noite | 0,643 / 0,716 | 0,626 / 0,733 | 0,657 / 0,741 |
| Ponta a ponta, dia / noite | 0,715 / 0,638 | 0,700 / 0,645 | **0,759 / 0,727** |
| Precisão @0,3, dia / noite | 0,664 / 0,871 | 0,696 / 0,886 | 0,590 / 0,763 |
| Recall pequenos (< 20 px), dia / noite | 0,68 / 0,32 | 0,69 / 0,33 | 0,69 / **0,47** |
| Recall médios, dia / noite | 0,74 / 0,65 | 0,71 / 0,65 | 0,76 / 0,76 |
| Recall grandes, dia / noite | 0,72 / 0,92 | 0,70 / 0,93 | 0,83 / 0,93 |
| ms por imagem (RTX 5060 Ti) | 44 | 60 | 216 |

- **Treinar em 1280 px** (resolução nativa, mesma receita) fica praticamente igual ao 960 px, com 36% mais tempo:
  treinar com imagem maior não melhora os pequenos. 960 px é o ponto de equilíbrio para o treino.
- **Recortes ampliados na inferência** (`--tiles 2`, `tiling.py`): o mesmo modelo de 960 px recebe a imagem inteira
  e mais 4 recortes sobrepostos (20%), cada um redimensionado para 960 px; as detecções voltam às coordenadas da
  imagem e as duplicadas são removidas (IoU > 0,5 ou interseção sobre a menor caixa > 0,8, sem olhar a classe).
  **É o primeiro experimento que melhora os pequenos à noite: 32% → 47%**, e o ponta a ponta noturno sobe 9 pontos.
- Leitura: o limite não era o detalhe captado pela câmera, e sim o tamanho com que o semáforo chegava ao modelo. Num
  recorte ampliado, um semáforo de 10–16 px passa a ter o tamanho dos que o modelo aprendeu a detectar.
- Custo: cerca de 5 vezes o tempo (216 ms, ~4,6 imagens por segundo) e menos precisão. Parte dos falsos positivos a
  mais pode ser de semáforos reais sem anotação (seção 3.1), o que não foi medido. Recortar só a faixa superior da
  imagem, onde ficam os semáforos, deve cortar o custo pela metade; o tiling ainda não está no script de vídeo.
- O treino em 960 px com mais quadros (`--stride 2`, `d960`) foi avaliado (`avaliacao_bateria_d960*.json`), mas não
  entrou nesta tabela.

### 3.4 Protocolo novo e mais dados: LISA + Bosch

**Protocolo** ([`protocolo_avaliacao.md`](protocolo_avaliacao.md)): decisões saem da validação; o teste é aberto
uma vez, para a configuração escolhida. Cada métrica sai com IC de 95% por bootstrap em blocos de quadros seguidos
(`bootstrap.py`), e dois modelos são comparados de forma pareada, nas mesmas amostras sorteadas. O IC não cobre a
variação de treinar de novo (os dois treinos 640 variaram 20 pontos no recall dos grandes de dia).

**Dados.** O Bosch Small Traffic Lights (Califórnia, 1280×720, largura mediana dos semáforos ~8,6 px) entrou no
treino: 3.942 imagens de treino, 993 de validação (40 trechos de 25 imagens, tirados das 7 gravações) e 8.334 de
teste. Mesma receita do 960 só-LISA (`train960_v2`): 20 épocas, `--patience 0`, `last.pt`; 2 h 45 min na RTX 5060 Ti.

**Validação** (encontrado + cor certa; B = LISA + Bosch, A = só LISA): no Bosch, 0,393 → 0,888 (IC da diferença
+0,46 a +0,53); no LISA, 0,753 → 0,819 (−0,003 a +0,146, no limite). AP50 de detecção no LISA: 0,594 → 0,804
(+0,08 a +0,32). Decisão: LISA + Bosch passa a ser o modelo principal.

**Teste** (aberto uma vez):

| Conjunto | Só LISA | LISA + Bosch | Diferença (IC 95%) |
|---|---|---|---|
| LISA dia | 0,715 | **0,787** | +0,072 (+0,031 a +0,116) |
| LISA noite | 0,638 | 0,635 | −0,004 (−0,023 a +0,014) |
| Bosch | 0,132 | **0,839** | +0,707 (+0,667 a +0,745) |

- O modelo só-LISA quase não funciona em outra câmera e cidade (AP50 de 0,04 no Bosch): os números medidos só no
  LISA não valiam para semáforos em geral.
- A noite não mudou: o Bosch é todo diurno. À noite, o modelo acha 94% dos semáforos grandes e 30% dos pequenos.
- Os semáforos pequenos pioraram um pouco nos três conjuntos (−0,040, −0,046, −0,027), cada um no limite do IC:
  um padrão consistente, ainda sem causa conhecida.
- **Recortes no modelo novo** (validação do LISA): com o limiar de confiança em 0,15, o modelo sem recortes empata com
  os recortes (recall 0,862 contra 0,866; precisão 0,725 contra 0,714). Recortes descartados; limiar entre 0,15 e 0,2.

**Próximo passo:** DriveU (DTLD, ~40 mil imagens de 11 cidades) e comparação de arquiteturas com `fila.py`.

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

### Sistema completo nos vídeos do LISA

`daySequence1` (2.030 inferências) e `nightSequence1` (2.497), montadas como vídeo (`lisa_sequencia_para_video.py`,
15 FPS), modelo do LISA, GPU T4, `--skip-frames 1`. O sistema completo (detecção, tracking, faixa, TARGET, painel)
processou **~25 quadros por segundo** nos dois vídeos.

| Vídeo | Faixa com as duas bordas | Referência disponível (memória 15) | TARGET escolhido: A / B / C |
|---|---|---|---|
| dia | 24% | 49% | 177 / 432 / 1.013 (9% / 21% / 50%) |
| noite | 32% | 53% | 401 / 701 / 1.318 (16% / 28% / 53%) |

A = só a faixa do quadro; B = faixa com memória; C = faixa ou centro da imagem. Mais decisões não quer dizer decisões
certas: a conferência abaixo diz quantas estão corretas. No modo C, "ambíguo" (dois semáforos quase igualmente
alinhados) passa a ser o principal motivo de indecisão (19% de dia, 36% à noite).

### Conferência

186 quadros (31 por vídeo e modo), embaralhados e sem o painel (`conferencia_cega.py`). Quadros idênticos aparecem
mais de uma vez quando dois modos tomaram a mesma decisão no mesmo quadro (86 imagens distintas). **A conferência foi
feita pelo Claude (IA), não por uma pessoa**, às cegas: os códigos foram atribuídos olhando só as imagens, e a chave
que diz o modo de cada uma só foi aberta depois. Uma conferência humana de uma amostra seria a validação natural.

| Modo | Quadros | Alvo apontado e certo (s) | Alvo errado (n) | Havia alvo, ficou indefinido (f) | Sem alvo, indefinido (v) | Precisão do alvo | Cobertura |
|---|---|---|---|---|---|---|---|
| A: só a faixa do quadro | 62 | 8 | 1 | 45 | 8 | 89% | 15% |
| B: faixa com memória | 62 | 18 | 1 | 35 | 8 | 95% | 33% |
| **C: faixa com memória ou centro da imagem** | 62 | **31** | 2 | 21 | 8 | **94%** | **60%** |

Por vídeo, a cobertura vai de 12% / 17% (A, dia / noite) a 24% / 41% (B) e 60% / 55% (C).

- **Quando o sistema aponta um alvo, quase sempre acerta** (89–95% nos três modos), e a cor do alvo apontado estava
  certa em todos os casos conferidos (nenhum código `c`).
- **O problema é deixar de decidir.** Com só a faixa do quadro (A), o sistema fica indefinido em 45 de 54 quadros que
  tinham um semáforo para o carro. A memória da faixa dobra a cobertura (B), e usar o centro da imagem quando não há
  faixa (C) chega a 60%, sem perder precisão. **C passou a ser o padrão** (`--target-ref lane-or-center`).
- Os erros (`n`) foram uma detecção falsa sobre a copa de uma árvore contra o sol e um caso com dois semáforos alinhados
  em que o sistema escolheu o mais distante.
- Os 21 indefinidos que sobram no modo C são sobretudo quadros com dois semáforos quase igualmente alinhados (motivo
  "ambíguo") ou com o semáforo relevante não detectado.

## 5. Limitações conhecidas

- As comparações das seções 3.2 e 3.3 (640, 960, 1280, recortes) foram feitas no teste, porque a validação de 5 clipes
  era pequena demais para decidir. A partir da seção 3.4, as decisões saem da validação.
- O LISA é de San Diego (EUA), com semáforos horizontais e verticais americanos; o vídeo da demo é de outro
  lugar e em condição muito pior (noite e chuva). O teste do LISA mede o detector; o vídeo mostra o sistema
  numa condição difícil, sem gabarito além da conferência manual.
- A conferência manual é de uma pessoa, numa amostra pequena.
- Tempo real em CPU não foi atingido na melhor configuração com detecções (7,7 quadros/s contra 30 do vídeo).
