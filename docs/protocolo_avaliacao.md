# Protocolo de avaliação

## Papéis de cada divisão

| Divisão | Clipes | Uso |
|---|---|---|
| treino | 13 clipes do LISA (`dayClip*`, `nightClip*` exceto os de validação) | o modelo aprende |
| validação | `dayClip3`, `dayClip5`, `dayClip11`, `nightClip3`, `nightClip5` | **decidir**: resolução, recortes, limiar, modelo |
| teste | `daySequence1/2`, `nightSequence1/2` | **medir uma vez**, no fim, a configuração escolhida |

Como o treino usa receita fixa (20 épocas, `--patience 0`, avaliação do `last.pt`), a
validação não influencia os pesos: ela é um simulado limpo.

Ressalva: até a versão com recortes (tiling), as comparações 640 x 960 x 1280 x recortes
foram feitas no teste. Daqui pra frente, as decisões saem da validação.

## Como decidir

1. Avaliar as opções na validação (`evaluate.py --splits val`), que já sai com IC 95%.
2. Comparar duas opções de forma pareada:
   `python bootstrap.py resultados/registros_A.json.gz resultados/registros_B.json.gz`.
   Só é diferença real quando o IC 95% de B−A não inclui o zero.
3. Escolhida a configuração, avaliar uma única vez no teste e reportar esse número com o IC.

## O que o IC cobre e o que não cobre

- **Cobre** a variação de "quais imagens caíram na amostra": bootstrap em blocos de 50
  imagens consecutivas, dentro de cada sequência (quadros vizinhos não são independentes).
- **Não cobre** a variação de treino: treinar a mesma receita de novo muda o resultado
  (os dois treinos 640 variaram 20 pontos no recall dos grandes de dia). Diferenças entre
  modelos treinados separadamente precisam de mais de uma semente para serem afirmadas.
- O bloco de 50 é uma escolha: quadros de blocos vizinhos ainda se parecem, então o IC é
  um pouco otimista. Para conferir, rode com `--bloco 100`. Se o IC quase não alargar, o
  bloco de 50 basta.
