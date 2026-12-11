#!/usr/bin/env bash
# Vigia da fila de experimentos. Roda pelo cron a cada 10 minutos e faz o que uma pessoa faria:
#   - fila rodando e GPU ok ............ anota o progresso (época atual) e não mexe em nada;
#   - fila rodando e GPU caiu .......... encerra a fila (o processo fica travado esperando a GPU);
#   - fila parada e GPU ok ............. reinicia a fila: ela RETOMA o treino da última época salva;
#   - fila parada e GPU fora ........... só anota e espera o administrador;
#   - GPU sem uso por 1 h com a fila rodando: trata como travada, encerra e reinicia;
#   - no máximo MAX_REINICIOS por dia: uma GPU que cai sob carga não deve ser forçada sem parar;
#   - todos os resumos prontos ......... anota "concluída" e não faz mais nada.
# Tudo fica em resultados/vigia.log (uma linha por mudança, e o progresso a cada hora).
#
# Instalar:  (crontab -l 2>/dev/null; echo "*/10 * * * * bash $HOME/semaforo-paeg/vigia.sh") | crontab -
# Ver:       tail -20 ~/semaforo-paeg/resultados/vigia.log
# Remover:   crontab -l | grep -v vigia.sh | crontab -
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH
REPO=${REPO:-$HOME/semaforo-paeg}
VENV=${VENV:-$HOME/venv-treino}
CFG=${CFG:-fila.json}
MAX_REINICIOS=${MAX_REINICIOS:-4}
EU=$(id -un)                       # no cron, $USER pode vir vazio
cd "$REPO" || exit 1
mkdir -p resultados
LOG=resultados/vigia.log
EST=resultados/.vigia_estado        # linhas chave=valor
exec 9>resultados/.vigia.lock; flock -n 9 || exit 0   # nunca duas cópias ao mesmo tempo

agora=$(date '+%d/%m %H:%M'); hoje=$(date +%F); hora=$(date +%H)
log() { echo "$agora | $*" >> "$LOG"; }
get() { grep -s "^$1=" "$EST" | cut -d= -f2-; }
put() { { grep -sv "^$1=" "$EST"; echo "$1=$2"; } > "$EST.tmp"; mv "$EST.tmp" "$EST"; }
mudou() { [ "$(get ultimo)" != "$1" ] && { log "$1"; put ultimo "$1"; }; }

# 1) Todos os experimentos já têm resumo?
faltam=$("$VENV/bin/python" - "$CFG" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
print(sum(not os.path.exists(f"resultados/resumo_{e['nome']}.md") for e in cfg["experimentos"]))
PY
)
if [ "$faltam" = "0" ]; then mudou "fila concluída: todos os resumos prontos"; exit 0; fi

fila_pid=$(pgrep -u "$EU" -f "fila\.py $CFG" | head -1)
if nvidia-smi >/dev/null 2>&1; then
  gpu=ok; uso=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
else
  gpu=fora; uso=0
fi

encerrar() {  # só processos deste usuário, da fila e do que ela chama
  pkill -u "$EU" -f "fila\.py $CFG"; pkill -u "$EU" -f "train_detection\.py"; pkill -u "$EU" -f "evaluate\.py"
  pkill -u "$EU" -f "carregar\(.*\)\.train\(resume=True\)"
  sleep 20; pkill -9 -u "$EU" -f "train_detection\.py|evaluate\.py|fila\.py $CFG" 2>/dev/null
}

if [ -n "$fila_pid" ]; then
  if [ "$gpu" = fora ]; then
    encerrar; put ociosa 0; mudou "GPU caiu com a fila rodando: fila encerrada; espero a GPU voltar"; exit 0
  fi
  # GPU parada por 6 checagens seguidas (1 h) = treino travado
  if [ "${uso:-0}" -lt 5 ]; then n=$(( $(get ociosa || echo 0) + 1 )); else n=0; fi
  put ociosa "$n"
  if [ "$n" -ge 6 ]; then encerrar; put ociosa 0; log "GPU sem uso há 1 h com a fila rodando: fila encerrada para reiniciar"; exit 0; fi
  # progresso, uma vez por hora
  if [ "$(get hora_log)" != "$hoje-$hora" ]; then
    csv=$(ls -t runs/detect/*/results.csv 2>/dev/null | head -1)
    ep=$([ -n "$csv" ] && echo "$(basename "$(dirname "$csv")"): $(($(wc -l < "$csv") - 1)) épocas" || echo "carregando dados")
    log "rodando ($ep, GPU ${uso}%)"; put hora_log "$hoje-$hora"; put ultimo "rodando"
  fi
  exit 0
fi

# fila parada
if [ "$gpu" = fora ]; then mudou "fila parada e GPU fora do ar: aguardando o administrador"; exit 0; fi
[ "$(get dia)" != "$hoje" ] && { put dia "$hoje"; put reinicios 0; }
r=$(get reinicios); r=${r:-0}
if [ "$r" -ge "$MAX_REINICIOS" ]; then
  mudou "limite de $MAX_REINICIOS reinícios hoje atingido: não reinicio mais (mande o vigia.log para análise)"; exit 0
fi
put reinicios $((r + 1)); put ociosa 0; put ultimo "reiniciada"
log "fila parada com GPU ok: reiniciando (reinício $((r + 1)) de $MAX_REINICIOS hoje)"
# 9>&-: a fila não herda a trava do vigia (senão as próximas checagens achariam outro vigia rodando)
setsid nohup "$VENV/bin/python" fila.py "$CFG" >> resultados/fila_log.txt 2>&1 < /dev/null 9>&- &
