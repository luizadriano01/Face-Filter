"""
Limpeza do cache em disco entre os "chunks" do pipeline.

Apaga as imagens já processadas (rosto detectado *e*, quando aplicável,
classificação real/sintético concluída) mas mantém o veredicto no SQLite
para que `filtrar_json.py` consiga reconstruir o JSON final.

Dois modos:

  - padrão : apaga TUDO que já foi processado, inclusive os rostos reais.
             economia máxima de disco — ideal para o loop chunked.
  - --keep-reals : preserva as imagens classificadas como reais para auditoria
                   visual posterior.

Uso:
    python limpar_cache.py --db state.db --cache cache
    python limpar_cache.py --db state.db --cache cache --keep-reals
"""
from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path


# Quantos arquivos apagar entre prints de progresso.
INTERVALO_LOG_PROGRESSO = 100_000


def _selecionar_shas_para_apagar(
    conexao: sqlite3.Connection, manter_reais: bool
) -> list[str]:
    """Devolve a lista de shas cujo arquivo pode ser removido do disco."""
    if manter_reais:
        # Modo auditoria: só apaga o que já foi rejeitado.
        consulta = (
            "SELECT sha FROM urls WHERE downloaded=1 "
            "AND (is_face=0 OR is_real=0)"
        )
    else:
        # Modo padrão: apaga tudo que já tem veredicto, real ou sintético.
        consulta = (
            "SELECT sha FROM urls WHERE downloaded=1 "
            "AND (is_face=0 OR is_real IN (0,1))"
        )
    return [linha[0] for linha in conexao.execute(consulta).fetchall()]


def executar(caminho_db: str, diretorio_cache: str, manter_reais: bool = False) -> None:
    """Apaga arquivos elegíveis e imprime estatísticas de espaço liberado."""
    conexao = sqlite3.connect(caminho_db)
    conexao.execute("PRAGMA journal_mode=WAL;")

    shas = _selecionar_shas_para_apagar(conexao, manter_reais)
    conexao.close()

    cache = Path(diretorio_cache)
    print(
        f"[cleanup] candidatos={len(shas):,}  manter_reais={manter_reais}",
        flush=True,
    )

    apagados = 0
    bytes_liberados = 0
    inicio = time.time()

    for sha in shas:
        caminho = cache / sha[:2] / sha
        if not caminho.exists():
            continue
        try:
            bytes_liberados += caminho.stat().st_size
            caminho.unlink()
            apagados += 1
            if apagados % INTERVALO_LOG_PROGRESSO == 0:
                print(
                    f"[cleanup] apagados={apagados:,}  "
                    f"liberado={bytes_liberados / 1e9:.2f} GB",
                    flush=True,
                )
        except Exception:
            # Arquivo pode ter sumido entre o list() e o unlink() — sem stress.
            pass

    print(
        f"[cleanup] CONCLUIDO apagados={apagados:,}  "
        f"liberado={bytes_liberados / 1e9:.2f} GB  "
        f"decorrido={time.time() - inicio:,.0f}s"
    )


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Apaga do disco as imagens ja processadas pelo pipeline."
    )
    parser.add_argument("--db", default="state.db")
    parser.add_argument("--cache", default="cache")
    parser.add_argument(
        "--keep-reals",
        action="store_true",
        help="Mantem as imagens classificadas como reais (auditoria).",
    )
    return parser


if __name__ == "__main__":
    argumentos = _construir_parser().parse_args()
    executar(argumentos.db, argumentos.cache, argumentos.keep_reals)
