"""
Etapa final do pipeline: reconstrução do JSON filtrado.

Faz duas passadas em streaming sobre o JSON original:

  Passada 1: lê todas as URLs validadas do banco para um `set` em memória
             (lookup O(1)) e percorre o JSON apenas contando, por video e por
             canal, quantos comentarios serão preservados — necessário para
             recalcular `total_videos` e `total_comentarios` em todos os níveis.

  Passada 2: percorre o JSON novamente e escreve o JSON filtrado de forma
             incremental no disco, sem nunca carregar o documento inteiro
             em memória.

Uso:
    python filtrar_json.py --input entrada.json --output saida.json --db state.db
"""
from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path  # noqa: F401  (mantido para uso futuro / type hints)

import ijson
import orjson


# ---------------------------------------------------------------------------
# Helpers de baixo nível.
# ---------------------------------------------------------------------------
def _serializar(valor) -> bytes:
    """Serializa um valor JSON usando orjson (~5x mais rápido que `json`)."""
    return orjson.dumps(valor, option=orjson.OPT_NON_STR_KEYS)


def carregar_urls_validas(caminho_db: str) -> set[str]:
    """Carrega para a memória todas as URLs aprovadas pelo pipeline.

    Critério principal: rosto detectado **e** classificado como real pelo CLIP
    (`is_face=1 AND is_real=1`). Caso a etapa do CLIP ainda não tenha rodado,
    cai no critério mais permissivo `is_face=1` para permitir testes parciais.
    """
    conexao = sqlite3.connect(caminho_db)

    quantidade_classificados = conexao.execute(
        "SELECT COUNT(*) FROM urls WHERE is_real=1"
    ).fetchone()[0]

    if quantidade_classificados > 0:
        cursor = conexao.execute(
            "SELECT url FROM urls WHERE is_face=1 AND is_real=1"
        )
        criterio = "is_face=1 AND is_real=1"
    else:
        cursor = conexao.execute("SELECT url FROM urls WHERE is_face=1")
        criterio = "is_face=1 (CLIP nao rodou)"

    urls = {linha[0] for linha in cursor}
    conexao.close()
    print(f"[filter] URLs validas em cache: {len(urls):,}  (criterio: {criterio})")
    return urls


# ---------------------------------------------------------------------------
# Passada 1 — apenas conta, não escreve nada.
# ---------------------------------------------------------------------------
def primeira_passada_contar(
    caminho_json_entrada: str, urls_validas: set[str]
) -> tuple[dict[str, int], dict[str, int], int, int]:
    """Conta comentários válidos por video e por canal.

    Retorna:
        comentarios_por_video : {video_id: quantidade}
        comentarios_por_canal : {canal_id: quantidade}
        total_videos          : número total de vídeos no JSON
        total_comentarios     : número total de comentários preservados
    """
    comentarios_por_video: dict[str, int] = {}
    comentarios_por_canal: dict[str, int] = {}
    total_comentarios = 0
    total_videos = 0

    inicio = time.time()
    with open(caminho_json_entrada, "rb") as arquivo:
        parser = ijson.parse(arquivo)
        canal_atual = None
        video_atual = None

        for prefixo, evento, valor in parser:
            if prefixo == "canais.item.canal_id" and evento == "string":
                canal_atual = valor
                comentarios_por_canal.setdefault(canal_atual, 0)

            elif prefixo == "canais.item.videos.item.video_id" and evento == "string":
                video_atual = valor
                comentarios_por_video[video_atual] = 0
                total_videos += 1

            elif (
                prefixo == "canais.item.videos.item.comentarios.item.foto_autor"
                and evento == "string"
                and valor in urls_validas
            ):
                comentarios_por_video[video_atual] = (
                    comentarios_por_video.get(video_atual, 0) + 1
                )
                comentarios_por_canal[canal_atual] = (
                    comentarios_por_canal.get(canal_atual, 0) + 1
                )
                total_comentarios += 1

    print(
        f"[filter] passada1 concluida  videos={total_videos:,}  "
        f"comentarios_mantidos={total_comentarios:,}  "
        f"decorrido={time.time() - inicio:,.0f}s"
    )
    return comentarios_por_video, comentarios_por_canal, total_videos, total_comentarios


# ---------------------------------------------------------------------------
# Passada 2 — escreve o JSON filtrado de forma incremental.
# ---------------------------------------------------------------------------
def _escrever_video(
    saida,
    video: dict,
    urls_validas: set[str],
    comentarios_por_video: dict[str, int],
) -> None:
    """Escreve um nó `video` já com a lista de comentários filtrada."""
    video_id = video.get("video_id", "")
    comentarios_mantidos = [
        comentario
        for comentario in video.get("comentarios", [])
        if comentario.get("foto_autor") in urls_validas
    ]

    saida.write(b"        {\n")
    saida.write(b'          "video_id": ' + _serializar(video_id) + b",\n")
    saida.write(b'          "titulo": ' + _serializar(video.get("titulo", "")) + b",\n")
    saida.write(b'          "url": ' + _serializar(video.get("url", "")) + b",\n")
    saida.write(
        b'          "total_comentarios": '
        + _serializar(len(comentarios_mantidos))
        + b",\n"
    )

    if comentarios_mantidos:
        saida.write(b'          "comentarios": [\n')
        partes = [b"            " + _serializar(c) for c in comentarios_mantidos]
        saida.write(b",\n".join(partes))
        saida.write(b"\n          ]\n")
    else:
        saida.write(b'          "comentarios": []\n')

    saida.write(b"        }")


def _escrever_canal(
    saida,
    canal: dict,
    urls_validas: set[str],
    comentarios_por_video: dict[str, int],
    comentarios_por_canal: dict[str, int],
) -> None:
    """Escreve um nó `canal` (incluindo seus vídeos filtrados)."""
    canal_id = canal.get("canal_id", "")
    username = canal.get("username", "")
    videos = canal.get("videos", [])

    saida.write(b"    {\n")
    saida.write(b'      "canal_id": ' + _serializar(canal_id) + b",\n")
    saida.write(b'      "username": ' + _serializar(username) + b",\n")
    saida.write(b'      "total_videos": ' + _serializar(len(videos)) + b",\n")
    saida.write(
        b'      "total_comentarios": '
        + _serializar(comentarios_por_canal.get(canal_id, 0))
        + b",\n"
    )
    saida.write(b'      "videos": [\n')

    primeiro = True
    for video in videos:
        if not primeiro:
            saida.write(b",\n")
        primeiro = False
        _escrever_video(saida, video, urls_validas, comentarios_por_video)

    saida.write(b"\n      ]\n    }")


def segunda_passada_escrever(
    caminho_json_entrada: str,
    caminho_json_saida: str,
    urls_validas: set[str],
    comentarios_por_video: dict[str, int],
    comentarios_por_canal: dict[str, int],
    total_videos: int,
    total_comentarios: int,
) -> None:
    """Streama a entrada novamente e escreve o JSON filtrado no destino."""
    inicio = time.time()
    with open(caminho_json_entrada, "rb") as entrada, open(
        caminho_json_saida, "wb"
    ) as saida:
        # Estratégia robusta e barata em RAM: kvitems no root para pegar os
        # campos escalares antes de iterar sobre `canais` em modo lazy.
        iterador_root = ijson.kvitems(entrada, "")
        exportado_em = ""
        total_canais = 0

        for chave, valor in iterador_root:
            if chave == "exportado_em":
                exportado_em = valor
            elif chave == "total_canais":
                total_canais = valor
            elif chave == "canais":
                # Cabeçalho do JSON filtrado.
                saida.write(b"{\n")
                saida.write(b'  "exportado_em": ' + _serializar(exportado_em) + b",\n")
                saida.write(b'  "total_canais": ' + _serializar(total_canais) + b",\n")
                saida.write(b'  "total_videos": ' + _serializar(total_videos) + b",\n")
                saida.write(
                    b'  "total_comentarios": '
                    + _serializar(total_comentarios)
                    + b",\n"
                )
                saida.write(b'  "canais": [\n')

                primeiro_canal = True
                # `valor` aqui é um gerador lazy do ijson — nunca materializa
                # a lista inteira de canais em memória.
                for canal in valor:
                    if not primeiro_canal:
                        saida.write(b",\n")
                    primeiro_canal = False
                    _escrever_canal(
                        saida,
                        canal,
                        urls_validas,
                        comentarios_por_video,
                        comentarios_por_canal,
                    )

                saida.write(b"\n  ]\n}\n")

    print(
        f"[filter] passada2 escreveu {caminho_json_saida}  "
        f"decorrido={time.time() - inicio:,.0f}s"
    )


def executar(caminho_json_entrada: str, caminho_json_saida: str, caminho_db: str) -> None:
    """Orquestrador da etapa final."""
    urls_validas = carregar_urls_validas(caminho_db)
    (
        comentarios_por_video,
        comentarios_por_canal,
        total_videos,
        total_comentarios,
    ) = primeira_passada_contar(caminho_json_entrada, urls_validas)
    segunda_passada_escrever(
        caminho_json_entrada,
        caminho_json_saida,
        urls_validas,
        comentarios_por_video,
        comentarios_por_canal,
        total_videos,
        total_comentarios,
    )


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reescreve o JSON original mantendo apenas comentarios com foto_autor validada."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--db", default="state.db")
    return parser


if __name__ == "__main__":
    argumentos = _construir_parser().parse_args()
    executar(argumentos.input, argumentos.output, argumentos.db)
