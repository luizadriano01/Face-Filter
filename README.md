# face_filter

> Manter só os comentários cujo avatar é um rosto humano de verdade.
> Cartoon, anime, logo, letra, render 3D, IA generativa, ilustração — tudo fora.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-2x%20RTX%205090-success.svg)](#hardware-alvo)
[![Status](https://img.shields.io/badge/status-prod-brightgreen.svg)](#)

---

## TL;DR

```bash
# 1. instalar (uma vez)
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
source ambiente_cuda.sh

# 2. rodar
chmod +x executar_em_lotes.sh
./executar_em_lotes.sh entrada.json saida.json
```

Sai do outro lado o **mesmo JSON**, só que sem os comentários de bot/cartoon
e com `total_canais`, `total_videos`, `total_comentarios` recalculados em
todos os níveis.

---

## Sumário

- [Como funciona](#como-funciona)
- [Hardware alvo](#hardware-alvo)
- [Instalação](#instalação)
- [Uso](#uso)
- [Arquitetura do pipeline](#arquitetura-do-pipeline)
- [Critério de "rosto real"](#critério-de-rosto-real)
- [Tunning e variáveis de ambiente](#tunning-e-variáveis-de-ambiente)
- [Auditoria com SQL](#auditoria-com-sql)
- [Throughput esperado](#throughput-esperado)
- [Dimensionamento de disco](#dimensionamento-de-disco)
- [Troubleshooting](#troubleshooting)

---

## Como funciona

Pipeline de 5 etapas, todas retomáveis (mantém estado num SQLite local):

```
   JSON gigante              cache em disco                   JSON limpo
        │                          │                              │
        ▼                          ▼                              ▼
 ┌─────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────────┐
 │ extrair_urls│─▶│baixar_imagens│─▶│detectar_     │─▶│ classificar_   │
 │   (ijson)   │  │  (aiohttp)   │  │ rostos       │  │ reais          │
 │             │  │              │  │ (SCRFD GPU)  │  │ (CLIP L/14)    │
 └─────────────┘  └──────────────┘  └──────────────┘  └────────────────┘
        │                                                      │
        ▼                                                      ▼
   state.db ◀────── todas as etapas leem/escrevem aqui ──── state.db
                                                              │
                                                              ▼
                                                      ┌────────────────┐
                                                      │  filtrar_json  │
                                                      │  (2 passadas,  │
                                                      │   streaming)   │
                                                      └────────────────┘
```

Em modo **batch chunked**, ainda entra um `limpar_cache` no meio pra apagar
imagens já processadas e segurar o pico de disco.

---

## Hardware alvo

| Recurso | Mínimo | Recomendado | Observação |
|---|---|---|---|
| GPU | 1x RTX 3090 | 2x RTX 5090 | Blackwell precisa de CUDA 12 |
| VRAM | 16 GB | 32 GB por GPU | CLIP ViT-L/14 fp16 ocupa ~6 GB |
| RAM | 32 GB | 64 GB+ | `ijson` mantém uso constante |
| SSD | 200 GB | 500 GB+ | depende do `CHUNK` (ver tabela) |
| Rede | 100 Mbps | 1 Gbps+ | downloader satura fácil 1 Gbps |

Foi testado em **vast.ai com 2x RTX 5090**, mas roda numa GPU só ajustando
`GPUS=1` — só fica mais lento.

---

## Instalação

> Receita pra subir do zero numa VM vast.ai (Ubuntu + driver NVIDIA).

```bash
# 1) Coloca o diretório no /workspace
cd /workspace
# (sftp/scp/git clone ...)
cd /workspace/face_filter

# 2) venv + dependências base
python -m venv .venv && source .venv/bin/activate
pip install -U pip wheel

# 3) PyTorch CUDA 12.1 (obrigatório pra Blackwell / RTX 5090)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4) Resto das libs
pip install -r requirements.txt

# 5) onnxruntime-gpu CUDA 12 (se o build padrão não enxergar a GPU)
pip install -U onnxruntime-gpu --extra-index-url \
  https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/

# 6) Carrega libs CUDA dos wheels do pip (resolve libcublasLt.so.12 ausente)
source ambiente_cuda.sh

# 7) Sanity-check da GPU
python -c "import torch; print('cuda=', torch.cuda.is_available(), torch.cuda.device_count())"
```

Os modelos (`buffalo_sc` do InsightFace + `ViT-L-14-quickgelu` do OpenCLIP)
baixam sozinhos na primeira execução. Total: ~2 GB.

---

## Uso

### Modo padrão (em lotes, com checkpoint)

É o que você quer rodar em produção.

```bash
chmod +x executar_em_lotes.sh
source ambiente_cuda.sh

./executar_em_lotes.sh /workspace/entrada.json /workspace/saida.json
```

A cada chunk processado, o `saida.json` é regravado com tudo que já foi
validado — então você pode parar a qualquer momento que o que ficou pronto
está em disco.

### Modo simples (sem chunking)

Útil só pra testar com um JSON pequeno, ou quando você tem disco sobrando.

```bash
./executar.sh entrada.json saida.json
```

### Sempre rode dentro de `tmux`

VMs caem, SSH cai, conexão de internet cai. **Não confie**:

```bash
apt-get install -y tmux
tmux new -s facefilter
source ambiente_cuda.sh
./executar_em_lotes.sh /workspace/entrada.json /workspace/saida.json

#  Ctrl+b  d         → desconecta deixando rodando
#  tmux attach -t facefilter   → volta pra sessão
```

### Retomar uma execução interrompida

Sem segredo: **roda o mesmo comando de novo**. Cada etapa consulta o
`state.db` e pula o que já foi feito. Nunca refaz download nem inferência
desnecessariamente.

---

## Arquitetura do pipeline

| # | Script | Tecnologia | O que faz |
|---|---|---|---|
| 1 | `extrair_urls.py` | `ijson` | Streaming do JSON gigante; popula `state.db` com cada `foto_autor` única. |
| 2 | `baixar_imagens.py` | `aiohttp` (async) | Baixa em paralelo (512 conexões por padrão); salva em `cache/<sha[:2]>/<sha>`. |
| 3 | `detectar_rostos.py` | InsightFace SCRFD | Um processo por GPU; marca `is_face` + `score` no banco. |
| 3.5 | `classificar_reais.py` | OpenCLIP ViT-L/14 | Separa rosto **real** de cartoon/anime/IA/3D/logo. Marca `is_real`. |
| 4 | `limpar_cache.py` | `pathlib` | Apaga do disco tudo que já tem veredicto (libera espaço). |
| 5 | `filtrar_json.py` | `ijson` + `orjson` | Duas passadas no JSON original; escreve o JSON limpo com contadores recalculados. |

Estado compartilhado entre as etapas: `state.db` (SQLite, tabela `urls`).

```sql
-- schema, pra referência:
url TEXT PRIMARY KEY,
sha TEXT,
downloaded INT (0=pendente, 1=ok, 2=falhou),
is_face   INT (-1=desconhecido, 0=não, 1=sim),
score     REAL,
width     INT,
height    INT,
is_real   INT (-1=desconhecido, 0=sintético, 1=real),
real_score REAL
```

---

## Critério de "rosto real"

### SCRFD (`detectar_rostos.py`)

Um avatar passa nessa etapa se **todas** as condições baterem:

- `det_score >= 0.60`
- bbox do rosto: largura **e** altura `>= 40 px`
- bbox cobre `>= 3%` da área da imagem
- imagem `>= 20x20 px` (filtra arquivos quebrados)

### OpenCLIP ViT-L/14 (`classificar_reais.py`)

Calcula similaridade média da imagem contra **dois conjuntos de prompts**
(prompts em inglês, porque o CLIP da OpenAI foi treinado só em inglês —
traduzir os prompts quebraria o classificador):

```text
prompts REAIS:        "a photograph of a real human face",
                      "a real person's selfie",
                      "a candid photo of a real person",
                      "a professional portrait photograph",
                      "a photo of a real human taken with a camera"

prompts SINTÉTICOS:   "a cartoon character",
                      "an anime drawing of a face",
                      "a 3d rendered character",
                      "a video game avatar",
                      "an AI generated synthetic face",
                      "a digital painting of a person",
                      "a logo or icon",
                      "a drawing or illustration of a face",
                      "a sticker or emoji",
                      "a screenshot of a character"
```

Decisão:

```python
real_score = sim(imagem, prompts_reais) - sim(imagem, prompts_sintéticos)
is_real = 1 if real_score > MARGEM_DECISAO else 0
```

`MARGEM_DECISAO` (em `classificar_reais.py`) regula quão rigoroso o filtro é:

| Valor | Comportamento |
|---|---|
| `0.00` (padrão) | Permissivo. Empate = vira REAL. |
| `0.03` | Equilibrado. Boa pra produção. |
| `0.08` | Rigoroso. Só passa rosto que é claramente humano. |

---

## Tunning e variáveis de ambiente

Tudo controlável via env var na hora de chamar o script:

```bash
CHUNK=5000000 \
CONC=512 \
GPUS=2 \
BATCH=96 \
CLIP_BATCH=384 \
WORKERS_PER_GPU=2 \
KEEP_REALS=0 \
FLUSH_EACH_CHUNK=1 \
  ./executar_em_lotes.sh entrada.json saida.json
```

| Variável | Padrão | O que faz |
|---|---|---|
| `CHUNK` | `5000000` | URLs baixadas por iteração do loop chunked |
| `CONC` | `512` | Downloads HTTP simultâneos (`aiohttp`) |
| `GPUS` | `2` | Quantidade de GPUs disponíveis |
| `BATCH` | `96` | Tamanho do lote do detector SCRFD |
| `CLIP_BATCH` | `384` | Tamanho do lote do classificador CLIP |
| `WORKERS_PER_GPU` | `2` | Processos por GPU na detecção (sobrepõe PCIe com compute) |
| `KEEP_REALS` | `0` | `1` mantém imagens classificadas como reais (auditoria visual) |
| `FLUSH_EACH_CHUNK` | `1` | `1` regrava `saida.json` a cada chunk; `0` só no final |
| `DB` | `state.db` | Caminho do SQLite |
| `CACHE` | `cache` | Diretório raiz das imagens baixadas |

---

## Auditoria com SQL

Como o `state.db` mantém todos os veredictos, dá pra inspecionar qualquer
coisa direto no SQLite:

```sql
-- estatísticas globais
SELECT 'total'      AS k, COUNT(*) FROM urls
UNION ALL SELECT 'baixadas',   COUNT(*) FROM urls WHERE downloaded=1
UNION ALL SELECT 'com rosto',  COUNT(*) FROM urls WHERE is_face=1
UNION ALL SELECT 'REAIS',      COUNT(*) FROM urls WHERE is_real=1
UNION ALL SELECT 'sintéticos', COUNT(*) FROM urls WHERE is_real=0;

-- distribuição da diferença de similaridade do CLIP
SELECT
  ROUND(real_score, 2) AS faixa,
  COUNT(*) AS quantidade
FROM urls
WHERE is_face = 1
GROUP BY faixa
ORDER BY faixa;
```

Casos suspeitos pra revisar visualmente:

```bash
# top 20 REJEITADAS com maior real_score
# (eram quase aceitas → vale conferir se são realmente sintéticas)
sqlite3 state.db "
  SELECT url, real_score
  FROM urls
  WHERE is_face = 1 AND is_real = 0
  ORDER BY real_score DESC
  LIMIT 20"

# top 20 ACEITAS com menor real_score
# (passaram raspando → vale conferir se não foram falso-positivos)
sqlite3 state.db "
  SELECT url, real_score
  FROM urls
  WHERE is_face = 1 AND is_real = 1
  ORDER BY real_score ASC
  LIMIT 20"
```

---

## Throughput esperado

Medições reais em **2x RTX 5090** com SSD NVMe e link de 1 Gbps:

| Etapa | Taxa |
|---|---|
| Download (`aiohttp`) | 2k–6k img/s |
| Detecção (SCRFD 416 px) | 3k–6k img/s **por GPU** |
| Classificação (CLIP L/14 fp16) | 2k–4k img/s **por GPU** |
| Filtragem JSON (2 passadas) | depende do disco |

Se a etapa de download estiver lenta, quase sempre é **rede**, não a CPU.
Suba `CONC` se a banda permitir.

---

## Dimensionamento de disco

Pico ≈ `CHUNK × ~60 KB/imagem` (média de thumbnails do YouTube).

| `CHUNK` | Pico de cache | Recomendação |
|---|---|---|
| 2.000.000 | ~120 GB | mais conservador, bom pra discos pequenos |
| **5.000.000** | **~300 GB** | **padrão; ideal pra SSD de 500 GB** |
| 10.000.000 | ~600 GB | só se você tiver disco sobrando |

> Em discos de 500 GB, **não suba o CHUNK pra 10M.** Vai estourar o disco
> antes do `limpar_cache` rodar e o pipeline trava.

---

## Troubleshooting

### `libcublasLt.so.12: cannot open shared object file`

Driver da máquina é CUDA 13 mas as libs vieram dos wheels CUDA 12 do pip.
Solução:

```bash
source ambiente_cuda.sh   # tem que rodar ANTES do python
```

### `CUDA out of memory` no `classificar_reais.py`

Reduza o batch:

```bash
CLIP_BATCH=192 ./executar_em_lotes.sh entrada.json saida.json
```

### `onnxruntime` carrega no CPU em vez da GPU

Provavelmente o build do `onnxruntime-gpu` não bate com sua versão de CUDA.
Reinstala forçando o build CUDA 12:

```bash
pip install -U onnxruntime-gpu --extra-index-url \
  https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/
```

### Disco enchendo durante o download

Você está rodando `executar.sh` (modo simples, sem chunk). Pra dataset
grande, **sempre** use `executar_em_lotes.sh` — ele apaga o cache entre
iterações. Ou diminua o `CHUNK`.

### `state.db` corrompido

Se o SQLite reclamar de "database disk image is malformed" (raro, geralmente
crash de hardware), o caminho mais rápido é apagar e reextrair:

```bash
rm state.db
python extrair_urls.py --input entrada.json --db state.db
```

Você perde o cache de veredictos, mas as imagens em `cache/` continuam lá
e o pipeline reconhece quais já estão baixadas.

---

## Stack

- **Python 3.10+**
- [`ijson`](https://github.com/ICRAR/ijson) — parser streaming de JSON
- [`aiohttp`](https://docs.aiohttp.org/) + [`aiofiles`](https://github.com/Tinche/aiofiles) — download assíncrono
- [`InsightFace`](https://github.com/deepinsight/insightface) (`buffalo_sc` / SCRFD-500MF) — detecção de rostos
- [`onnxruntime-gpu`](https://onnxruntime.ai/) (CUDA EP) — inferência ONNX
- [`open_clip`](https://github.com/mlfoundations/open_clip) (`ViT-L-14-quickgelu`, pesos OpenAI) — classificação real x sintético
- [`orjson`](https://github.com/ijl/orjson) — serialização JSON ~5x mais rápida que `json` nativo
- [`SQLite`](https://www.sqlite.org/) (modo WAL) — estado compartilhado entre etapas
