# Roteiro de execução (quinta 03/12 e sexta 04/12)

Daqui em diante, uma pessoa só. Tudo o que precisa de modelo roda no Kaggle (GPU e CPU); no computador
pessoal fica só olhar imagens, preencher planilhas e escrever. O vídeo noturno das primeiras demos sai do
plano: o sistema completo passa a ser testado nas sequências de teste do LISA, que são horizontais, de dia
e de noite, têm faixas pintadas e não entram no treino.

Já feito em 02/12: treino no Kaggle e avaliação no teste do LISA em GPU (`docs/avaliacao.md`, seção 3).

## Quinta de manhã

**1. Publicar o código novo (10 min).** O Kaggle clona o repositório, então os commits novos precisam estar
no GitHub. Duas opções:
- pedir ao dono do repositório acesso de colaboradora (*Settings → Collaborators*) e dar `git am` + `git push`;
- ou fazer um fork, aplicar os patches nele e apontar a variável `REPO` do notebook para o fork.

**2. Rodar `notebooks/kaggle_parte2.ipynb` (~2 h, quase tudo sem acompanhar).** Antes: GPU T4 x2, Internet
ligada, dataset do LISA como entrada e um dataset novo com o `best.pt` de ontem. O notebook:
1. converte o LISA com os mesmos parâmetros (mesmas imagens de teste);
2. gera recortes dos erros do detector (dia e noite);
3. avalia o mesmo modelo com a imagem de entrada em 960;
4. exporta para OpenVINO FP32 e INT8 (calibrado no LISA) e mede acerto e tempo em CPU, todas as versões na
   mesma máquina;
5. transforma `daySequence1` e `nightSequence1` em vídeos e roda o sistema completo nos três modos do TARGET,
   guardando ~30 quadros por execução;
6. embaralha os quadros para a conferência às cegas e empacota tudo em `parte2.zip`.

Se uma célula falhar, copie o erro e me mande; o resto do notebook não depende das partes 3 e 4.

## Quinta à tarde

**3. Pranchas de erros (30 min).** Em `resultados/erros_lisa_test_day/falsos_positivos_*.jpg`, contar quantos
recortes vermelhos são semáforos de verdade (sem anotação no LISA) e quantos são outra coisa (lanterna de carro,
placa, poste). Anotar as duas contagens. Repetir na noite. Nos `perdidos_*`, anotar o padrão (pequenos, de
lado, apagados, encobertos).

**4. Conferência às cegas do TARGET (~1 h para ~180 imagens).** Em `resultados/conferencia_cega/`, abrir as
imagens em ordem e preencher a coluna `conferencia` de `conferencia.csv`, um código por linha:

| Código | Quando usar |
|---|---|
| `s` | o TARGET marcado é o semáforo da faixa do carro, com a cor certa |
| `c` | TARGET certo, cor errada |
| `n` | TARGET errado (é o semáforo de outra faixa ou outra via) |
| `f` | havia um semáforo para a faixa do carro e nenhum foi marcado como TARGET |
| `v` | nenhum TARGET e de fato não havia semáforo para a faixa do carro |

Não abrir `chave.csv` antes de terminar. Depois: `python conferencia_cega.py resumir resultados/conferencia_cega`
(só precisa de Python; roda no computador pessoal).

**5. Mandar para o Claude:** os JSONs de `resultados/` (avaliacao_*, alvo_*), as contagens do passo 3 e a saída
do passo 4.

## Sexta

**6. Documentação final.** Com os números, preencher as tabelas restantes de `docs/avaliacao.md` (CPU e TARGET),
escrever as conclusões e um resumo de resultados no topo do README (o que o sistema faz, o quanto acerta, em que
condições, o que falta).

**7. Escolher o modo padrão do TARGET** pelo resultado da conferência e deixá-lo como padrão em
`run_video_detection.py`. Atualizar o modelo padrão para a versão exportada que tiver o melhor equilíbrio entre
acerto e tempo.

**8. Fechar:** commit, push, conferir no GitHub se o README e os documentos aparecem certos e se os vídeos de
demonstração novos (`videos/*_B.mp4`) estão no lugar indicado (vídeos grandes: subir no Drive ou YouTube e pôr o
link no README, em vez de versionar).

## Se faltar tempo, nesta ordem de prioridade

1. Passos 2, 4 e 6 (são os que respondem "o sistema funciona?").
2. Passo 3 (explica o resultado de dia contra noite).
3. Imagem em 960 e INT8 (melhorias; se o INT8 zerar de novo, registrar e seguir com FP32).
