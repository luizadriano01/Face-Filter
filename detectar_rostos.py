"""
Etapa 3 do pipeline: detecção de rostos em GPU + validação por tamanho/score.

Um processo por GPU (filhos `multiprocessing` com `spawn`) carrega o modelo
SCRFD do InsightFace via ONNX Runtime CUDA e processa lotes de imagens vindos
de uma fila comum.

Critérios para considerar um rosto "válido":

  - SCRFD detecta pelo menos 1 rosto com `det_score >= LIMIAR_SCORE`
  - bbox do rosto tem largura e altura >= LIMIAR_TAMANHO_ROSTO_PX
  - bbox cobre pelo menos LIMIAR_AREA_ROSTO_PCT da área da imagem
    (filtra rostos minúsculos em banners grandes — geralmente falsos positivos)
  - imagem tem pixels reais (não é arquivo zerado nem 1x1)

A classificação "real x sintético" é responsabilidade da etapa seguinte
(`classificar_reais.py`); aqui só descartamos o que claramente *não é* um rosto.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import numpy as np  # noqa: F401  (importado pelo InsightFace transitivamente)
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Limiares de aceitação. Ajustados empiricamente para thumbnails de avatar do
# YouTube (~88x88 a ~512x512 px). Não mexer sem rodar testes A/B antes.
# ---------------------------------------------------------------------------
LIMIAR_SCORE = 0.60
LIMIAR_TAMANHO_ROSTO_PX = 40
LIMIAR_AREA_ROSTO_PCT = 0.03   # rosto precisa cobrir >= 3% da imagem
LIMIAR_TAMANHO_IMAGEM_PX = 20
TAMANHO_MINIMO_ARQUIVO_BYTES = 200

# Resolução interna do SCRFD. 416 é ~2x mais rápido que 640 e mantém precisão
# para imagens de avatar (rostos ocupam boa parte do frame).
RESOLUCAO_DETECTOR = (416, 416)
# `buffalo_sc` (SCRFD-500MF) é ~10x mais leve que o `buffalo_l` e tem precisão
# equivalente para o nosso domínio.
NOME_PACOTE_MODELO = "buffalo_sc"

# Tamanho do lote de UPDATE no banco e timeout do worker.
TAMANHO_LOTE_COMMIT = 5_000
TIMEOUT_FILA_RESULTADOS_SEGUNDOS = 30


def _trabalhador_gpu(
    id_gpu: int,
    id_trabalhador: int,
    fila_tarefas: mp.Queue,
    fila_resultados: mp.Queue,
    diretorio_cache: str,
) -> None:
    """Processo filho que roda o detector em uma GPU.

    IMPORTANTE: precisa setar `CUDA_VISIBLE_DEVICES` antes de importar
    `onnxruntime` ou `insightface`, senão a libcuda é amarrada à GPU 0.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(id_gpu)
    os.environ.setdefault("ORT_DISABLE_WARNINGS", "1")

    # Import tardio (pós CUDA_VISIBLE_DEVICES).
    from insightface.app import FaceAnalysis

    provedores = [
        (
            "CUDAExecutionProvider",
            {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"},
        ),
        "CPUExecutionProvider",
    ]
    detector = FaceAnalysis(
        name=NOME_PACOTE_MODELO,
        allowed_modules=["detection"],
        providers=provedores,
    )
    detector.prepare(ctx_id=0, det_size=RESOLUCAO_DETECTOR)

    cache = Path(diretorio_cache)
    print(f"[gpu{id_gpu}.w{id_trabalhador}] pronto", flush=True)

    while True:
        lote_shas = fila_tarefas.get()
        if lote_shas is None:
            # Sentinela de fim de fila — devolve None pra contagem do produtor.
            fila_resultados.put(None)
            return

        saida: list[tuple[int, float, int, int, str]] = []
        for sha in lote_shas:
            caminho = cache / sha[:2] / sha
            try:
                if not caminho.exists() or caminho.stat().st_size < TAMANHO_MINIMO_ARQUIVO_BYTES:
                    saida.append((0, 0.0, 0, 0, sha))
                    continue

                imagem = cv2.imread(str(caminho))
                if imagem is None:
                    saida.append((0, 0.0, 0, 0, sha))
                    continue

                altura, largura = imagem.shape[:2]
                if largura < LIMIAR_TAMANHO_IMAGEM_PX or altura < LIMIAR_TAMANHO_IMAGEM_PX:
                    saida.append((0, 0.0, largura, altura, sha))
                    continue

                rostos = detector.get(imagem)
                melhor_score = 0.0
                rosto_valido = 0
                area_imagem = float(largura * altura)

                for rosto in rostos:
                    score_atual = float(rosto.det_score)
                    if score_atual < LIMIAR_SCORE:
                        continue
                    x1, y1, x2, y2 = rosto.bbox.astype(int)
                    largura_rosto = x2 - x1
                    altura_rosto = y2 - y1
                    if largura_rosto < LIMIAR_TAMANHO_ROSTO_PX or altura_rosto < LIMIAR_TAMANHO_ROSTO_PX:
                        continue
                    if (largura_rosto * altura_rosto) / area_imagem < LIMIAR_AREA_ROSTO_PCT:
                        continue
                    rosto_valido = 1
                    if score_atual > melhor_score:
                        melhor_score = score_atual

                saida.append((rosto_valido, melhor_score, largura, altura, sha))
            except Exception:
                # Imagem corrompida, JPEG truncado, etc. — descarta silenciosamente.
                saida.append((0, 0.0, 0, 0, sha))

        fila_resultados.put(saida)


def executar(
    caminho_db: str,
    diretorio_cache: str,
    quantidade_gpus: int,
    tamanho_lote: int,
    trabalhadores_por_gpu: int = 1,
) -> None:
    """Coordena os processos GPU: distribui lotes e persiste resultados."""
    conexao = sqlite3.connect(caminho_db)
    shas_pendentes = [
        linha[0]
        for linha in conexao.execute(
            "SELECT sha FROM urls WHERE downloaded=1 AND is_face=-1"
        ).fetchall()
    ]
    total_trabalhadores = quantidade_gpus * trabalhadores_por_gpu
    print(
        f"[detect] pendentes={len(shas_pendentes):,}  gpus={quantidade_gpus}  "
        f"workers/gpu={trabalhadores_por_gpu}  total_workers={total_trabalhadores}  "
        f"lote={tamanho_lote}"
    )
    if not shas_pendentes:
        conexao.close()
        return

    contexto = mp.get_context("spawn")
    fila_tarefas: mp.Queue = contexto.Queue(maxsize=total_trabalhadores * 4)
    fila_resultados: mp.Queue = contexto.Queue()

    processos = []
    for id_gpu in range(quantidade_gpus):
        for id_worker in range(trabalhadores_por_gpu):
            processo = contexto.Process(
                target=_trabalhador_gpu,
                args=(id_gpu, id_worker, fila_tarefas, fila_resultados, diretorio_cache),
                daemon=True,
            )
            processo.start()
            processos.append(processo)

    def _alimentar_fila() -> None:
        """Thread produtora: quebra o trabalho em lotes e envia para a fila."""
        for inicio in range(0, len(shas_pendentes), tamanho_lote):
            fila_tarefas.put(shas_pendentes[inicio : inicio + tamanho_lote])
        for _ in range(total_trabalhadores):
            fila_tarefas.put(None)  # sentinela de "fim de trabalho"

    threading.Thread(target=_alimentar_fila, daemon=True).start()

    barra = tqdm(total=len(shas_pendentes), unit="img", smoothing=0.02)
    buffer_resultados: list[tuple[int, float, int, int, str]] = []
    workers_finalizados = 0
    total_processado = 0
    inicio = time.time()

    while workers_finalizados < total_trabalhadores:
        try:
            item = fila_resultados.get(timeout=TIMEOUT_FILA_RESULTADOS_SEGUNDOS)
        except queue.Empty:
            # Detecção de workers mortos pra evitar deadlock (ex.: OOM no
            # carregamento do modelo, crash de driver CUDA, etc.).
            vivos = [p for p in processos if p.is_alive()]
            if len(vivos) == 0:
                print(
                    f"[detect] !! TODOS os workers morreram. "
                    f"Abortando estagio (processados={total_processado:,}).",
                    flush=True,
                )
                break
            if len(vivos) < total_trabalhadores - workers_finalizados:
                mortos = total_trabalhadores - workers_finalizados - len(vivos)
                print(
                    f"[detect] !! {mortos} worker(s) morreram. "
                    f"Continuando com {len(vivos)} vivo(s).",
                    flush=True,
                )
                workers_finalizados += mortos
            continue

        if item is None:
            workers_finalizados += 1
            continue

        buffer_resultados.extend(item)
        barra.update(len(item))
        total_processado += len(item)

        if len(buffer_resultados) >= TAMANHO_LOTE_COMMIT:
            conexao.executemany(
                "UPDATE urls SET is_face=?, score=?, width=?, height=? WHERE sha=?",
                buffer_resultados,
            )
            conexao.commit()
            buffer_resultados.clear()

    if buffer_resultados:
        conexao.executemany(
            "UPDATE urls SET is_face=?, score=?, width=?, height=? WHERE sha=?",
            buffer_resultados,
        )
        conexao.commit()
    barra.close()

    for processo in processos:
        processo.join(timeout=5)

    total_com_rosto = conexao.execute(
        "SELECT COUNT(*) FROM urls WHERE is_face=1"
    ).fetchone()[0]
    total_sem_rosto = conexao.execute(
        "SELECT COUNT(*) FROM urls WHERE is_face=0"
    ).fetchone()[0]
    conexao.close()

    decorrido = time.time() - inicio
    throughput = total_processado / max(decorrido, 1)
    print(
        f"[detect] CONCLUIDO rostos_validos={total_com_rosto:,}  "
        f"rejeitados={total_sem_rosto:,}  decorrido={decorrido:,.0f}s  "
        f"throughput={throughput:,.0f} img/s"
    )


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Detecta rostos com SCRFD em GPU e marca `is_face` no banco de estado."
    )
    parser.add_argument("--db", default="state.db")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=2,
        help=(
            "Processos compartilhando cada GPU (padrao: 2; suba pra 3-4 em GPUs "
            "mais fracas para sobrepor transferencia PCIe com a computacao)."
        ),
    )
    return parser


if __name__ == "__main__":
    argumentos = _construir_parser().parse_args()
    executar(
        argumentos.db,
        argumentos.cache,
        argumentos.gpus,
        argumentos.batch,
        argumentos.workers_per_gpu,
    )
