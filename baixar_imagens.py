"""
Etapa 2 do pipeline: download em massa das fotos de autor.

Lê do banco de estado (`state.db`) todas as URLs com `downloaded = 0` e baixa
cada imagem para `cache/<sha[:2]>/<sha>` usando `aiohttp` com alta
concorrência. É 100% retomável: rodar de novo só pega o que ainda falta.

Uso:
    python baixar_imagens.py --db state.db --cache cache --concurrency 400

No modo "chunked" o `--limit` permite processar apenas N URLs pendentes por
vez, evitando estourar o disco em VMs com SSD pequeno.
"""
from __future__ import annotations

import argparse
import asyncio
import sqlite3
import time
from pathlib import Path

import aiofiles
import aiohttp
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Constantes de comportamento.
# ---------------------------------------------------------------------------
TAMANHO_MINIMO_IMAGEM = 200          # bytes; abaixo disso é spam/erro/1x1 gif
TIMEOUT_REQUISICAO_SEGUNDOS = 20     # timeout total por GET
TIMEOUT_SESSAO_SEGUNDOS = 30         # timeout da ClientSession
TIMEOUT_CONEXAO_SEGUNDOS = 10
TAMANHO_LOTE_UPDATE_BANCO = 5_000    # quantos resultados acumular antes do commit

# Códigos compatíveis com o esquema definido em extrair_urls.py.
STATUS_DOWNLOAD_OK = 1
STATUS_DOWNLOAD_FALHOU = 2

CABECALHOS_HTTP = {
    "User-Agent": "Mozilla/5.0 (face-filter-pipeline) Python/aiohttp",
    "Accept": "image/*,*/*;q=0.8",
}


async def baixar_uma(
    sessao: aiohttp.ClientSession,
    semaforo: asyncio.Semaphore,
    url: str,
    sha: str,
    diretorio_cache: Path,
) -> tuple[str, int]:
    """Baixa uma única imagem e retorna (sha, status).

    O status segue a convenção do schema:
        1 = OK
        2 = falhou (rede, timeout, status != 200, conteúdo muito pequeno...)
    """
    async with semaforo:
        subdiretorio = diretorio_cache / sha[:2]
        subdiretorio.mkdir(parents=True, exist_ok=True)
        caminho_destino = subdiretorio / sha

        # Já temos um arquivo válido em disco? Marca como OK sem refazer requisição.
        if caminho_destino.exists() and caminho_destino.stat().st_size > 0:
            return sha, STATUS_DOWNLOAD_OK

        try:
            timeout = aiohttp.ClientTimeout(total=TIMEOUT_REQUISICAO_SEGUNDOS)
            async with sessao.get(url, timeout=timeout) as resposta:
                if resposta.status == 200:
                    conteudo = await resposta.read()
                    if len(conteudo) >= TAMANHO_MINIMO_IMAGEM:
                        async with aiofiles.open(caminho_destino, "wb") as arquivo:
                            await arquivo.write(conteudo)
                        return sha, STATUS_DOWNLOAD_OK
        except Exception:
            # Qualquer falha (DNS, timeout, SSL, conexão fechada, ...) cai aqui;
            # não logamos pra não poluir a saída em runs com milhões de URLs.
            pass

        # Cria um sentinela vazio pra não tentar baixar de novo nesta execução.
        try:
            caminho_destino.touch()
        except Exception:
            pass
        return sha, STATUS_DOWNLOAD_FALHOU


def _carregar_pendentes(
    conexao: sqlite3.Connection, limite: int
) -> list[tuple[str, str]]:
    """Retorna a lista de (url, sha) ainda não baixadas."""
    if limite and limite > 0:
        return conexao.execute(
            "SELECT url, sha FROM urls WHERE downloaded=0 LIMIT ?", (limite,)
        ).fetchall()
    return conexao.execute(
        "SELECT url, sha FROM urls WHERE downloaded=0"
    ).fetchall()


async def executar(
    caminho_db: str,
    diretorio_cache: str,
    concorrencia: int,
    limite: int = 0,
) -> None:
    """Loop principal: dispara N downloads simultâneos e atualiza o banco."""
    conexao = sqlite3.connect(caminho_db)
    pendentes = _carregar_pendentes(conexao, limite)
    print(
        f"[download] pendentes={len(pendentes):,}  concorrencia={concorrencia}  "
        f"limite={limite or 'TODAS'}"
    )
    if not pendentes:
        conexao.close()
        return

    diretorio = Path(diretorio_cache)
    diretorio.mkdir(parents=True, exist_ok=True)

    semaforo = asyncio.Semaphore(concorrencia)
    conector = aiohttp.TCPConnector(
        limit=concorrencia,
        ttl_dns_cache=600,
        force_close=False,
        enable_cleanup_closed=True,
    )
    timeout_sessao = aiohttp.ClientTimeout(
        total=TIMEOUT_SESSAO_SEGUNDOS,
        connect=TIMEOUT_CONEXAO_SEGUNDOS,
    )

    resultados: list[tuple[int, str]] = []
    inicio = time.time()

    async with aiohttp.ClientSession(
        connector=conector, timeout=timeout_sessao, headers=CABECALHOS_HTTP
    ) as sessao:
        tarefas = [
            asyncio.create_task(baixar_uma(sessao, semaforo, url, sha, diretorio))
            for url, sha in pendentes
        ]
        barra = tqdm(total=len(tarefas), unit="img", smoothing=0.02)
        for futuro in asyncio.as_completed(tarefas):
            sha, status = await futuro
            resultados.append((status, sha))
            barra.update(1)
            if len(resultados) >= TAMANHO_LOTE_UPDATE_BANCO:
                conexao.executemany(
                    "UPDATE urls SET downloaded=? WHERE sha=?", resultados
                )
                conexao.commit()
                resultados.clear()
        barra.close()

    if resultados:
        conexao.executemany(
            "UPDATE urls SET downloaded=? WHERE sha=?", resultados
        )
        conexao.commit()

    # Estatísticas finais para diagnóstico.
    total_ok = conexao.execute(
        "SELECT COUNT(*) FROM urls WHERE downloaded=1"
    ).fetchone()[0]
    total_falha = conexao.execute(
        "SELECT COUNT(*) FROM urls WHERE downloaded=2"
    ).fetchone()[0]
    conexao.close()
    print(
        f"[download] CONCLUIDO ok={total_ok:,}  falhas={total_falha:,}  "
        f"decorrido={time.time() - inicio:,.0f}s"
    )


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Baixa em paralelo todas as fotos de autor pendentes no banco de estado."
    )
    parser.add_argument("--db", default="state.db", help="Banco de estado SQLite.")
    parser.add_argument("--cache", default="cache", help="Diretorio raiz do cache de imagens.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=400,
        help="Numero de downloads simultaneos (padrao: 400).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Baixa no maximo N URLs pendentes (0 = todas). Usado pelo modo chunked.",
    )
    return parser


if __name__ == "__main__":
    argumentos = _construir_parser().parse_args()
    asyncio.run(
        executar(
            argumentos.db,
            argumentos.cache,
            argumentos.concurrency,
            argumentos.limit,
        )
    )
