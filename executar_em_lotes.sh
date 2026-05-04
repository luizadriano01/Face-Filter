#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Pipeline em modo CHUNKED (com checkpoint em tempo real).
#
# Estrategia:  baixa N URLs -> detecta rostos -> classifica real x sintetico
#              -> apaga as imagens processadas -> repete ate zerar o backlog.
# Dimensionado para um SSD de 500 GB e 2x RTX 5090.
#
# Uso:
#   ./executar_em_lotes.sh <entrada.json> <saida.json>
#
# Variaveis de ambiente (opcionais):
#   CHUNK=5000000        tamanho do lote de download (padrao: 5M URLs)
#   CONC=512             concorrencia do downloader async
#   GPUS=2               quantidade de GPUs a usar
#   BATCH=96             tamanho do lote do detector SCRFD
#   CLIP_BATCH=384       tamanho do lote do classificador CLIP
#   WORKERS_PER_GPU=2    processos por GPU na deteccao
#   KEEP_REALS=0         1 => mantem as imagens classificadas como reais (auditoria)
#   FLUSH_EACH_CHUNK=1   1 => regrava o JSON filtrado a cada chunk (checkpoint)
# ----------------------------------------------------------------------------
set -euo pipefail

ENTRADA="${1:?uso: executar_em_lotes.sh <entrada.json> <saida.json>}"
SAIDA="${2:?uso: executar_em_lotes.sh <entrada.json> <saida.json>}"

DB="${DB:-state.db}"
CACHE="${CACHE:-cache}"
CHUNK="${CHUNK:-5000000}"
CONCORRENCIA="${CONC:-512}"
GPUS="${GPUS:-2}"
LOTE_DETECT="${BATCH:-96}"
LOTE_CLIP="${CLIP_BATCH:-384}"
WORKERS_POR_GPU="${WORKERS_PER_GPU:-2}"
MANTER_REAIS="${KEEP_REALS:-0}"
# 1 (padrao): regrava o JSON filtrado apos cada chunk (checkpoint).
# 0        : escreve o JSON apenas no final (mais rapido em entradas gigantes).
GRAVAR_A_CADA_CHUNK="${FLUSH_EACH_CHUNK:-1}"

# Carrega libs CUDA 12 dos wheels do pip (resolve libcublasLt.so.12 ausente).
# Nao falha se o arquivo nao existir.
[ -f ambiente_cuda.sh ] && source ambiente_cuda.sh

mkdir -p "$CACHE"

echo "=========================================="
echo "  face_filter — pipeline em LOTES"
echo "  entrada : $ENTRADA"
echo "  saida   : $SAIDA"
echo "  banco   : $DB"
echo "  cache   : $CACHE"
echo "  chunk   : $CHUNK URLs por lote"
echo "  gpus    : $GPUS  (lote_detect=$LOTE_DETECT, lote_clip=$LOTE_CLIP)"
echo "=========================================="

# ----------------------------------------------------------------------------
# Etapa 1 (executada uma unica vez): extrair URLs do JSON pro state.db.
# ----------------------------------------------------------------------------
if ! sqlite3 "$DB" "SELECT 1 FROM urls LIMIT 1;" >/dev/null 2>&1; then
  echo "=== [$(date '+%F %T')] Etapa 1: extraindo URLs unicas do JSON ==="
  python extrair_urls.py --input "$ENTRADA" --db "$DB"
else
  echo "=== state.db ja existe, pulando extracao ==="
fi

TOTAL_URLS=$(sqlite3 "$DB" "SELECT COUNT(*) FROM urls;")
echo "=== total de URLs unicas: $TOTAL_URLS ==="

# ----------------------------------------------------------------------------
# Warmup: baixa os modelos UMA vez antes do loop pra evitar race condition
# entre os processos filhos no primeiro acesso.
# ----------------------------------------------------------------------------
echo "=== [$(date '+%F %T')] warmup: baixando modelos (InsightFace + CLIP) ==="
python - <<'PYEOF' || { echo "!! falha ao baixar modelos"; exit 1; }
from insightface.app import FaceAnalysis
detector = FaceAnalysis(name="buffalo_sc", allowed_modules=["detection"])
detector.prepare(ctx_id=-1, det_size=(416, 416))
print("insightface buffalo_sc ok")

import open_clip
modelo, _, _ = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai")
print("open_clip ViT-L-14-quickgelu ok")
PYEOF

# ----------------------------------------------------------------------------
# Loop principal em chunks.
# ----------------------------------------------------------------------------
ITERACAO=0
while true; do
  PENDENTES=$(sqlite3 "$DB" "SELECT COUNT(*) FROM urls WHERE downloaded=0;")
  echo ""
  echo "=== [$(date '+%F %T')] iteracao=$ITERACAO  pendentes=$PENDENTES ==="
  if [ "$PENDENTES" -eq 0 ]; then
    echo "=== nao ha mais downloads pendentes ==="
    break
  fi
  ITERACAO=$((ITERACAO+1))

  # Esta iteracao baixa no maximo $CHUNK URLs pendentes.
  echo "--- [2/5] download (chunk=$CHUNK, concorrencia=$CONCORRENCIA) ---"
  python baixar_imagens.py \
      --db "$DB" \
      --cache "$CACHE" \
      --concurrency "$CONCORRENCIA" \
      --limit "$CHUNK"

  echo "--- [3/5] deteccao de rostos (SCRFD, $GPUS GPUs) ---"
  python detectar_rostos.py \
      --db "$DB" \
      --cache "$CACHE" \
      --gpus "$GPUS" \
      --batch "$LOTE_DETECT" \
      --workers-per-gpu "$WORKERS_POR_GPU"

  echo "--- [4/5] classificacao real x sintetico (CLIP ViT-L/14, $GPUS GPUs) ---"
  if [ "$GPUS" -ge 2 ]; then
    CUDA_VISIBLE_DEVICES=0 python classificar_reais.py \
        --db "$DB" --cache "$CACHE" \
        --gpu 0 --shard 0 --num-shards 2 --batch "$LOTE_CLIP" &
    PID0=$!
    CUDA_VISIBLE_DEVICES=1 python classificar_reais.py \
        --db "$DB" --cache "$CACHE" \
        --gpu 0 --shard 1 --num-shards 2 --batch "$LOTE_CLIP" &
    PID1=$!
    wait $PID0 $PID1
  else
    python classificar_reais.py \
        --db "$DB" --cache "$CACHE" \
        --gpu 0 --shard 0 --num-shards 1 --batch "$LOTE_CLIP"
  fi

  echo "--- [5/5] limpeza das imagens processadas ---"
  if [ "$MANTER_REAIS" = "1" ]; then
    python limpar_cache.py --db "$DB" --cache "$CACHE" --keep-reals
  else
    python limpar_cache.py --db "$DB" --cache "$CACHE"
  fi

  echo "--- status do disco / banco ---"
  df -h "$CACHE" | tail -1 || true
  sqlite3 "$DB" "
      SELECT 'baixadas='||COUNT(*) FROM urls WHERE downloaded=1;
      SELECT 'rostos='  ||COUNT(*) FROM urls WHERE is_face=1;
      SELECT 'reais='   ||COUNT(*) FROM urls WHERE is_real=1;
      SELECT 'pendentes='||COUNT(*) FROM urls WHERE downloaded=0;"

  # Checkpoint em tempo real: regrava o JSON filtrado com o que ja foi
  # validado. Roda em BACKGROUND pra nao segurar o proximo download.
  if [ "$GRAVAR_A_CADA_CHUNK" = "1" ]; then
    echo "--- [6/6] checkpoint: salvando $SAIDA (em background) ---"
    (
      python filtrar_json.py \
          --input "$ENTRADA" \
          --output "${SAIDA}.tmp" \
          --db "$DB" \
        && mv -f "${SAIDA}.tmp" "$SAIDA" \
        && echo "[$(date '+%F %T')] checkpoint salvo em $SAIDA"
    ) &
    CHECKPOINT_PID=$!
  fi
done

# Espera o ultimo checkpoint em background terminar (se houver).
if [ -n "${CHECKPOINT_PID:-}" ]; then
  wait $CHECKPOINT_PID || true
fi

# ----------------------------------------------------------------------------
# Etapa final: garante o JSON filtrado consolidado.
# ----------------------------------------------------------------------------
echo ""
echo "=== [$(date '+%F %T')] Etapa final: gravando JSON filtrado ==="
python filtrar_json.py --input "$ENTRADA" --output "$SAIDA" --db "$DB"
echo ""
echo "=== [$(date '+%F %T')] TUDO PRONTO -> $SAIDA ==="
sqlite3 "$DB" "SELECT 'TOTAL DE ROSTOS REAIS='||COUNT(*) FROM urls WHERE is_real=1;"
