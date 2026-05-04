# ----------------------------------------------------------------------------
# Carrega as bibliotecas CUDA 12 distribuidas pelos wheels do pip.
# Resolve o erro "libcublasLt.so.12 not found" em hosts vast.ai cuja imagem
# do driver e do CUDA 13.
#
# Uso:  source ambiente_cuda.sh
# ----------------------------------------------------------------------------
DIRETORIO_SITE_PACKAGES="$(python -c 'import site,sys;print(site.getsitepackages()[0])')"
for PACOTE in cudnn cublas cuda_runtime cuda_nvrtc curand cusparse cusolver cufft nccl; do
  CAMINHO_LIB="$DIRETORIO_SITE_PACKAGES/nvidia/$PACOTE/lib"
  if [ -d "$CAMINHO_LIB" ]; then
    export LD_LIBRARY_PATH="$CAMINHO_LIB:$LD_LIBRARY_PATH"
  fi
done

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
# onnxruntime-gpu fica mais estavel quando limitamos as threads de OpenMP.
export OMP_NUM_THREADS=4
