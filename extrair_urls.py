"""
Etapa 1 do pipeline: extração das URLs únicas de `foto_autor`.

Lê o JSON de entrada (que pode ter dezenas de GB) em modo streaming com `ijson`,
de forma que o uso de RAM permanece praticamente constante independentemente do
tamanho do arquivo, e popula um banco SQLite (`state.db`) com cada URL única
encontrada — esse banco será o estado compartilhado entre todas as etapas
seguintes do pipeline.

Uso:
    python extrair_urls.py --input entrada.json --db state.db
"""
from __future__ import annotations

import argparse
import hashlib
import sqlite3
import time
from pathlib import Path

import ijson


# ---------------------------------------------------------------------------
# Esquema do banco de estado.
#
# Convenção dos códigos numéricos (ficam mais leves do que strings em SQLite
# e mantêm compatibilidade com queries SQL já documentadas no README):
#
#   downloaded:  0 = pendente   | 1 = baixado com sucesso | 2 = falhou
#   is_face:    -1 = desconhecido| 0 = sem rosto válido    | 1 = rosto detectado
#   is_real:    -1 = desconhecido| 0 = sintético (cartoon, IA, 3D, logo, ...)
#                                | 1 = rosto humano real
# ---------------------------------------------------------------------------
ESQUEMA_BANCO = """
CREATE TABLE IF NOT EXISTS urls (
    url         TEXT PRIMARY KEY,
    sha         TEXT NOT NULL,
    downloaded  INTEGER NOT NULL DEFAULT 0,
    is_face     INTEGER NOT NULL DEFAULT -1,
    score       REAL    NOT NULL DEFAULT 0.0,
    width       INTEGER NOT NULL DEFAULT 0,
    height      INTEGER NOT NULL DEFAULT 0,
    is_real     INTEGER NOT NULL DEFAULT -1,
    real_score  REAL    NOT NULL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_sha        ON urls(sha);
CREATE INDEX IF NOT EXISTS idx_downloaded ON urls(downloaded);
CREATE INDEX IF NOT EXISTS idx_isface     ON urls(is_face);
CREATE INDEX IF NOT EXISTS idx_isreal     ON urls(is_real);
"""

# Caminho dentro do JSON onde estão os comentários a iterar.
CAMINHO_COMENTARIOS = "canais.item.videos.item.comentarios.item"

# Tamanho do lote de inserção. Valores muito altos não trazem ganho real e
# aumentam o pico de memória; 10k já satura o I/O do SQLite em modo WAL.
TAMANHO_LOTE_INSERCAO = 10_000

# Frequência (em comentários lidos) com que imprimimos progresso parcial.
INTERVALO_LOG_PROGRESSO = 500_000


def _calcular_sha(url: str) -> str:
    """Gera o hash SHA-1 da URL.

    Esse hash é usado tanto como nome de arquivo no cache em disco
    (`cache/<sha[:2]>/<sha>`) quanto como chave nas tabelas auxiliares.
    """
    return hashlib.sha1(url.encode("utf-8")).hexdigest()


def _abrir_banco(caminho_db: str) -> sqlite3.Connection:
    """Abre a conexão SQLite e aplica os pragmas para inserções em massa."""
    conexao = sqlite3.connect(caminho_db)
    conexao.executescript(ESQUEMA_BANCO)
    # WAL + synchronous=NORMAL deixa o INSERT em massa muito mais rápido sem
    # comprometer a durabilidade pra esse caso de uso (pipeline batch).
    conexao.execute("PRAGMA journal_mode=WAL;")
    conexao.execute("PRAGMA synchronous=NORMAL;")
    conexao.commit()
    return conexao


def executar(caminho_json_entrada: str, caminho_db: str) -> None:
    """Faz o streaming do JSON de entrada e popula a tabela `urls`."""
    conexao = _abrir_banco(caminho_db)

    inicio = time.time()
    total_comentarios = 0
    total_unicas = 0
    lote: list[tuple[str, str]] = []
    ja_vistas: set[str] = set()

    with open(caminho_json_entrada, "rb") as arquivo:
        for comentario in ijson.items(arquivo, CAMINHO_COMENTARIOS):
            total_comentarios += 1
            url = comentario.get("foto_autor")

            if not url or url in ja_vistas:
                if total_comentarios % INTERVALO_LOG_PROGRESSO == 0:
                    decorrido = time.time() - inicio
                    print(
                        f"[extract] lidos={total_comentarios:,}  "
                        f"unicas={total_unicas:,}  "
                        f"decorrido={decorrido:,.0f}s",
                        flush=True,
                    )
                continue

            ja_vistas.add(url)
            total_unicas += 1
            lote.append((url, _calcular_sha(url)))

            if len(lote) >= TAMANHO_LOTE_INSERCAO:
                conexao.executemany(
                    "INSERT OR IGNORE INTO urls(url, sha) VALUES (?, ?)", lote
                )
                conexao.commit()
                lote.clear()

    # Despeja o lote remanescente no banco antes de fechar.
    if lote:
        conexao.executemany(
            "INSERT OR IGNORE INTO urls(url, sha) VALUES (?, ?)", lote
        )
        conexao.commit()

    conexao.close()
    print(
        f"[extract] CONCLUIDO. comentarios={total_comentarios:,}  "
        f"urls_unicas={total_unicas:,}  "
        f"decorrido={time.time() - inicio:,.0f}s"
    )


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extrai URLs unicas de `foto_autor` do JSON de entrada para o banco de estado."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Caminho do JSON gigante de entrada (canais -> videos -> comentarios).",
    )
    parser.add_argument(
        "--db",
        default="state.db",
        help="Caminho do SQLite que guarda o estado do pipeline (padrao: state.db).",
    )
    return parser


if __name__ == "__main__":
    argumentos = _construir_parser().parse_args()
    executar(argumentos.input, argumentos.db)
