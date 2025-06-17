#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="RecSys"
PYTHON_VERSION="3.12"
REQ_FILE="requirements.txt"

usage() {
  cat <<EOF
Usage: $0 \
  --data-dir <path> \
  --embeddings-dir <path> \
  [--num-days d1 d2 ...] \
  [--top-n N] \
  [--use-matrix-factorization] \
  [--embedding-size SIZE] \
  [--autoencoder-hidden-dim N] \
  [--refined-embeddings-dir <path>] \
  [--train-tasks t1 t2 ...] \
  [--log-name NAME] \
  [--accelerator gpu|cpu] \
  [--devices D] \
  [--disable-relevant-clients-check]

Example:
  $0 --data-dir data \\
     --embeddings-dir embeddings \\
     --num-days 1 7 30 \\
     --top-n 10 \\
     --use-matrix-factorization \\
     --embedding-size 128 \\
     --autoencoder-hidden-dim 1024 \\
     --refined-embeddings-dir embeddings_refined \\
     --train-tasks churn propensity_category propensity_sku \\
     --log-name baseline-test \\
     --accelerator gpu \\
     --devices 0 \\
     --disable-relevant-clients-check
EOF
  exit 1
}

# defaults - allow running without any args
DATA_DIR="shared/194.035-2025S/data/group_project/data_new"
EMB_DIR="embeddings"
NUM_DAYS=(1 7 30)
TOP_N=10
USE_MF=false
EMB_SIZE=128
HIDDEN_DIM=1024
REFINED_DIR=""
TRAIN_TASKS=(churn propensity_category propensity_sku)
LOG_NAME="baseline-test"
ACCELERATOR="gpu"
DEVICES=0
DISABLE_RELEVANT_CHECK=false

# parse args (any flags will override defaults)
while [[ $# -gt 0 ]]; do
  case $1 in
    --data-dir)        DATA_DIR=$2; shift 2;;
    --embeddings-dir)  EMB_DIR=$2;  shift 2;;
    --num-days)        shift; NUM_DAYS=(); 
                       while [[ $# -gt 0 && $1 != --* ]]; do NUM_DAYS+=($1); shift; done;;
    --top-n)           TOP_N=$2;    shift 2;;
    --use-matrix-factorization)
                       USE_MF=true; shift;;
    --embedding-size)  EMB_SIZE=$2; shift 2;;
    --autoencoder-hidden-dim)
                       HIDDEN_DIM=$2; shift 2;;
    --refined-embeddings-dir)
                       REFINED_DIR=$2; shift 2;;
    --train-tasks)     shift; TRAIN_TASKS=(); 
                       while [[ $# -gt 0 && $1 != --* ]]; do TRAIN_TASKS+=($1); shift; done;;
    --log-name)        LOG_NAME=$2; shift 2;;
    --accelerator)     ACCELERATOR=$2; shift 2;;
    --devices)         DEVICES=$2; shift 2;;
    --disable-relevant-clients-check)
                       DISABLE_RELEVANT_CHECK=true; shift;;
    *)                 usage;;
  esac
done

# default refined dir if not set
if [[ -z "$REFINED_DIR" ]]; then
  REFINED_DIR="${EMB_DIR}_refined"
fi

# 1) create & activate conda env
echo "Setting up conda env: $ENV_NAME"
eval "$(conda shell.bash hook)"
if ! conda env list | grep -q "^${ENV_NAME}[[:space:]]"; then
  conda create -yn $ENV_NAME python=$PYTHON_VERSION
fi
conda activate $ENV_NAME

# 2) install dependencies
echo "Installing dependencies from $REQ_FILE"
pip install --upgrade pip
pip install -r $REQ_FILE

# 3) split the data
echo "Splitting dataset"
python -m data_utils.split_data --challenge-data-dir "$DATA_DIR"
echo "Dataset split complete"

# 4) run create_embeddings
echo "Generating embeddings"
ND_ARGS=""
for d in "${NUM_DAYS[@]}"; do ND_ARGS+=" $d"; done

python -m models.create_embeddings \
  --data-dir "$DATA_DIR" \
  --embeddings-dir "$EMB_DIR" \
  --num-days $ND_ARGS \
  --top-n $TOP_N \
  $( $USE_MF && echo "--use-matrix-factorization" ) \
  --embedding-size $EMB_SIZE

echo "Embeddings saved to $EMB_DIR"

# 5) refine embeddings with autoencoder
echo "Refining embeddings with autoencoder (hidden_dim=$HIDDEN_DIM)"
python -m models.autoencoder \
  --embeddings-dir "$EMB_DIR" \
  --output-dir "$REFINED_DIR" \
  --hidden-dim $HIDDEN_DIM
echo "Refined embeddings saved to $REFINED_DIR"

# 6) run validator
echo "Running validator"
python -m validator.run \
  --data-dir "$DATA_DIR" \
  --embeddings-dir "$REFINED_DIR"