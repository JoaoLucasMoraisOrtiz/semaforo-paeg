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

### Resultados

*Preencher com a saída do `evaluate.py` (arquivos `resultados/avaliacao_*.json`).*

| Experimento | Divisão | AP50 det. | mAP50 cor | Precisão @0,3 | Recall @0,3 | Cor certa | ms/imagem (CPU, p50) |
|---|---|---|---|---|---|---|---|
| coco_hsv | dia | | | | | | |
| coco_hsv | noite | | | | | | |
| lisa | dia | | | | | | |
| lisa | noite | | | | | | |
| lisa_caixa_hsv_cor | dia | | | | | | |
| lisa_caixa_hsv_cor | noite | | | | | | |
| lisa_openvino_fp32 | dia | | | | | | |
| lisa_openvino_int8 | dia | | | | | | |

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
