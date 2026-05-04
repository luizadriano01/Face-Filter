#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Pipeline ponta-a-ponta (modo simples, sem chunking).
#
# Retomavel: pode-se dar Ctrl-C e rodar de novo que cada etapa pula o que ja
# foi feito (consulta o state.db). Para rodar com cache controlado em discos
# pequenos, prefira o `executar_em_lotes.sh`.
#
# Uso:
#   ./executar.sh <entrada.json> <saida.json>
# ----------------------------------------------------------------------------
set -euo pipefail

ENTRADA="${1:?uso: executar.sh <entrada.json> <saida.json>}"
SAIDA="${2:?uso: executar.sh <entrada.json> <saida.json>}"

DB="${DB:-state.db}"
CACHE="${CACHE:-cache}"
CONCORRENCIA="${CONC:-400}"
GPUS="${GPUS:-2}"
TAMANHO_LOTE="${BATCH:-64}"
WORKERS_POR_GPU="${WORKERS_PER_GPU:-2}"

echo "=== Etapa 1/4: extrair URLs unicas do JSON ==="
python extrair_urls.py --input "$ENTRADA" --db "$DB"

echo "=== Etapa 2/4: baixar imagens (concorrencia=$CONCORRENCIA) ==="
python baixar_imagens.py --db "$DB" --cache "$CACHE" --concurrency "$CONCORRENCIA"

echo "=== Etapa 3/4: deteccao de rostos em GPU ($GPUS GPUs) ==="
python detectar_rostos.py \
    --db "$DB" \
    --cache "$CACHE" \
    --gpus "$GPUS" \
    --batch "$TAMANHO_LOTE" \
    --workers-per-gpu "$WORKERS_POR_GPU"

echo "=== Etapa 4/4: gravar JSON filtrado ==="
python filtrar_json.py --input "$ENTRADA" --output "$SAIDA" --db "$DB"

echo "=== CONCLUIDO -> $SAIDA ==="
