#!/usr/bin/env bash
# Baixa, converte e apaga cada cidade do DTLD, uma por vez, para caber no disco.
# Pico de uso: a maior cidade (~25 GB de zip + ~25 GB extraída). Fica só o JPG convertido.
#
# Uso (dentro de um screen, porque leva horas):
#   bash baixar_dtld.sh                 # todas as cidades que ainda não foram convertidas
#   bash baixar_dtld.sh Bremen Fulda    # só estas
# Pode ser interrompido e rodado de novo: cidade com manifest_<cidade>.json é pulada,
# e o download continua de onde parou.
set -euo pipefail
DTLD=${DTLD:-$HOME/dtld}            # onde ficam zips, TIFFs e os rótulos (v2.0)
OUT=${OUT:-$HOME/dtld_yolo}         # dataset convertido
REPO=$(cd "$(dirname "$0")" && pwd)
URL=https://cloudstore.uni-ulm.de/training/DTLD
# da menor para a maior: se faltar disco, falha o mais tarde possível
CIDADES=${*:-Bochum Bremen Fulda Kassel Essen Berlin Frankfurt Duesseldorf Koeln Dortmund Hannover}

# A senha vai num arquivo temporário só seu (chmod 600), não na linha de comando: no
# servidor compartilhado, a linha de comando de um processo é visível para outros usuários.
read -r -s -p "Senha do DTLD (usuário dtld): " SENHA; echo
NETRC=$(mktemp); chmod 600 "$NETRC"
printf 'machine cloudstore.uni-ulm.de login dtld password %s\n' "$SENHA" > "$NETRC"
trap 'rm -f "$NETRC"' EXIT
unset SENHA

mkdir -p "$DTLD" "$OUT"; cd "$DTLD"
for c in $CIDADES; do
  if [ -f "$OUT/manifest_$c.json" ]; then echo "== $c: já convertida, pulando"; continue; fi
  echo "== $c: baixando ($(date +%H:%M))"
  # -C -: continua de onde parou; --retry: tenta de novo se a conexão cair
  curl -f -C - --retry 5 --retry-delay 30 --netrc-file "$NETRC" -o "$c.zip" "$URL/$c.zip"
  echo "== $c: extraindo"; unzip -q -o "$c.zip"
  echo "== $c: convertendo"
  python3 "$REPO/convert_dtld_to_detection.py" --root "$DTLD" --labels "$DTLD/v2.0" --cidade "$c" --out "$OUT"
  echo "== $c: apagando zip e TIFFs originais"; rm -rf "${DTLD:?}/$c" "${DTLD:?}/$c.zip"
  echo "== $c: pronta. Disco:"; df -h "$DTLD" | tail -1; du -sh "$OUT"
done
echo "Concluído. Dataset em $OUT (data.yaml dentro)."
