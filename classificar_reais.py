"""
Etapa 3.5 do pipeline: separar rostos REAIS de rostos SINTÉTICOS.

Roda APÓS a etapa de detecção (`detectar_rostos.py`). Usa o OpenCLIP
`ViT-L-14-quickgelu` (pesos OpenAI) para gerar embeddings das imagens e
comparar contra dois conjuntos de prompts textuais — um descrevendo
rostos humanos REAIS e outro descrevendo conteúdo SINTÉTICO
(cartoon, anime, IA generativa, render 3D, logo, ilustração, ...).

Lógica de decisão:

    score_real = sim(imagem, embedding_medio_prompts_reais)
    score_sintetico = sim(imagem, embedding_medio_prompts_sinteticos)
    is_real = 1 se (score_real - score_sintetico) > MARGEM_DECISAO
    real_score = score_real - score_sintetico

O `--shard` permite particionar a tabela `urls` por `rowid % num_shards` e
rodar uma instância em cada GPU em paralelo (ver `executar_em_lotes.sh`).
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Configuração do classificador.
# ---------------------------------------------------------------------------
# 0.0 = mais permissivo (qualquer empate vira REAL); subir para 0.02-0.05
# torna o filtro mais rigoroso (libera só os rostos claramente reais).
MARGEM_DECISAO = 0.0

# Em RTX 5090 com ViT-L/14 fp16 cabem ~512; 384 deixa folga pra picos de RAM.
TAMANHO_LOTE_PADRAO = 384
# Threads de I/O do DataLoader pra alimentar a GPU sem deixá-la ociosa.
NUMERO_WORKERS_PADRAO = 8

NOME_MODELO = "ViT-L-14-quickgelu"
PESOS_PRE_TREINADOS = "openai"

# Tamanho do batch antes de fazer commit no SQLite.
TAMANHO_LOTE_COMMIT = 5_000

# ---------------------------------------------------------------------------
# Prompts. A média dos embeddings textuais funciona melhor do que escolher um
# único prompt — suaviza o viés de cada formulação isolada.
# ---------------------------------------------------------------------------
PROMPTS_REAIS = [
    "a photograph of a real human face",
    "a real person's selfie",
    "a candid photo of a real person",
    "a professional portrait photograph",
    "a photo of a real human taken with a camera",
]

PROMPTS_SINTETICOS = [
    "a cartoon character",
    "an anime drawing of a face",
    "a 3d rendered character",
    "a video game avatar",
    "an AI generated synthetic face",
    "a digital painting of a person",
    "a logo or icon",
    "a drawing or illustration of a face",
    "a sticker or emoji",
    "a screenshot of a character",
]


class DatasetRostos(Dataset):
    """Dataset PyTorch que lê imagens do cache em disco e aplica o pré-processamento do CLIP."""

    def __init__(self, lista_shas: list[str], diretorio_cache: str, pre_processar) -> None:
        self._shas = lista_shas
        self._cache = Path(diretorio_cache)
        self._pre_processar = pre_processar

    def __len__(self) -> int:
        return len(self._shas)

    def __getitem__(self, indice: int):
        sha = self._shas[indice]
        caminho = self._cache / sha[:2] / sha
        try:
            imagem = Image.open(caminho).convert("RGB")
            return sha, self._pre_processar(imagem)
        except Exception:
            # Devolve um tensor zerado pra não derrubar o batch — o sha
            # ainda será marcado, só não "polui" os scores.
            return sha, torch.zeros(3, 224, 224)


def _agrupar_lote(itens):
    """Função `collate_fn` do DataLoader: separa shas e empilha tensores."""
    shas = [x[0] for x in itens]
    tensores = torch.stack([x[1] for x in itens])
    return shas, tensores


def _calcular_embeddings_de_texto(modelo, tokenizador, prompts: list[str], dispositivo: str):
    """Tokeniza, codifica e tira a média de uma lista de prompts.

    Retorna um tensor unitário (1, dim) já normalizado, pronto pra produto
    interno com embeddings de imagem.
    """
    tokens = tokenizador(prompts).to(dispositivo)
    embeddings = modelo.encode_text(tokens)
    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
    media = embeddings.mean(dim=0, keepdim=True)
    media = media / media.norm(dim=-1, keepdim=True)
    return media


def executar(
    caminho_db: str,
    diretorio_cache: str,
    id_gpu: int,
    indice_shard: int,
    quantidade_shards: int,
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
    numero_workers: int = NUMERO_WORKERS_PADRAO,
) -> None:
    """Roda a classificação para a shard (`rowid % num_shards == indice_shard`)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(id_gpu)

    # Import tardio: depois de fixar CUDA_VISIBLE_DEVICES.
    import open_clip

    dispositivo = "cuda:0"
    print(
        f"[clip.gpu{id_gpu}.sh{indice_shard}/{quantidade_shards}] "
        f"carregando {NOME_MODELO}...",
        flush=True,
    )
    modelo, _, pre_processar = open_clip.create_model_and_transforms(
        NOME_MODELO, pretrained=PESOS_PRE_TREINADOS, device=dispositivo
    )
    modelo.eval()
    tokenizador = open_clip.get_tokenizer(NOME_MODELO)

    # Pré-calcula os embeddings dos prompts (textuais) — feitos uma única vez.
    with torch.no_grad(), torch.amp.autocast("cuda"):
        embedding_real = _calcular_embeddings_de_texto(
            modelo, tokenizador, PROMPTS_REAIS, dispositivo
        )
        embedding_sintetico = _calcular_embeddings_de_texto(
            modelo, tokenizador, PROMPTS_SINTETICOS, dispositivo
        )

    conexao = sqlite3.connect(caminho_db)
    conexao.execute("PRAGMA journal_mode=WAL;")

    # Pega só os shas com rosto válido (`is_face=1`) ainda não classificados
    # (`is_real=-1`) que pertencem a esta shard.
    shas_pendentes = [
        linha[0]
        for linha in conexao.execute(
            f"SELECT sha FROM urls WHERE is_face=1 AND is_real=-1 "
            f"AND (rowid % {quantidade_shards}) = {indice_shard}"
        ).fetchall()
    ]
    print(
        f"[clip.gpu{id_gpu}.sh{indice_shard}] pendentes={len(shas_pendentes):,}",
        flush=True,
    )
    if not shas_pendentes:
        conexao.close()
        return

    dataset = DatasetRostos(shas_pendentes, diretorio_cache, pre_processar)
    loader = DataLoader(
        dataset,
        batch_size=tamanho_lote,
        num_workers=numero_workers,
        pin_memory=True,
        collate_fn=_agrupar_lote,
        persistent_workers=True,
    )

    buffer_resultados: list[tuple[int, float, str]] = []
    total_processado = 0
    inicio = time.time()
    barra = tqdm(total=len(shas_pendentes), unit="img", smoothing=0.02)

    for shas_lote, imagens in loader:
        imagens = imagens.to(dispositivo, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            embeddings_imagem = modelo.encode_image(imagens)
            embeddings_imagem = embeddings_imagem / embeddings_imagem.norm(
                dim=-1, keepdim=True
            )
            similaridade_real = (embeddings_imagem @ embedding_real.T).squeeze(-1)
            similaridade_sintetica = (
                embeddings_imagem @ embedding_sintetico.T
            ).squeeze(-1)
            diferencas = (
                (similaridade_real - similaridade_sintetica).float().cpu().tolist()
            )

        for sha, diferenca in zip(shas_lote, diferencas):
            classificacao_real = 1 if diferenca > MARGEM_DECISAO else 0
            buffer_resultados.append((classificacao_real, float(diferenca), sha))

        total_processado += len(shas_lote)
        barra.update(len(shas_lote))

        if len(buffer_resultados) >= TAMANHO_LOTE_COMMIT:
            conexao.executemany(
                "UPDATE urls SET is_real=?, real_score=? WHERE sha=?",
                buffer_resultados,
            )
            conexao.commit()
            buffer_resultados.clear()

    if buffer_resultados:
        conexao.executemany(
            "UPDATE urls SET is_real=?, real_score=? WHERE sha=?",
            buffer_resultados,
        )
        conexao.commit()
    barra.close()

    total_reais = conexao.execute(
        "SELECT COUNT(*) FROM urls WHERE is_real=1"
    ).fetchone()[0]
    total_sinteticos = conexao.execute(
        "SELECT COUNT(*) FROM urls WHERE is_real=0"
    ).fetchone()[0]
    conexao.close()

    decorrido = time.time() - inicio
    throughput = total_processado / max(decorrido, 1)
    print(
        f"[clip.gpu{id_gpu}.sh{indice_shard}] CONCLUIDO  "
        f"reais={total_reais:,}  rejeitados={total_sinteticos:,}  "
        f"decorrido={decorrido:,.0f}s  throughput={throughput:,.0f} img/s",
        flush=True,
    )


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classifica rostos reais x sinteticos com OpenCLIP ViT-L/14."
    )
    parser.add_argument("--db", default="state.db")
    parser.add_argument("--cache", default="cache")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=TAMANHO_LOTE_PADRAO)
    parser.add_argument("--workers", type=int, default=NUMERO_WORKERS_PADRAO)
    return parser


if __name__ == "__main__":
    argumentos = _construir_parser().parse_args()
    executar(
        argumentos.db,
        argumentos.cache,
        argumentos.gpu,
        argumentos.shard,
        argumentos.num_shards,
        argumentos.batch,
        argumentos.workers,
    )
