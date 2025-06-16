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
  [--embedding-size SIZE]

Example:
  $0 --data-dir data \\
     --embeddings-dir embeddings \\
     --num-days 1 7 30 \\
     --top-n 10 \\
     --use-matrix-factorization \\
     --embedding-size 128
EOF
  exit 1
}

# defaults
NUM_DAYS=(1 7 30)
TOP_N=10
USE_MF=false
EMB_SIZE=128

# parse args
if [ $# -eq 0 ]; then usage; fi
while [[ $# -gt 0 ]]; do
  case $1 in
    --data-dir)        DATA_DIR=$2; shift 2;;
    --embeddings-dir)  EMB_DIR=$2;  shift 2;;
    --num-days)        shift; NUM_DAYS=(); 
                       while [[ $1 != --* && $# -gt 0 ]]; do NUM_DAYS+=($1); shift; done;;
    --top-n)           TOP_N=$2;    shift 2;;
    --use-matrix-factorization)
                       USE_MF=true; shift;;
    --embedding-size)  EMB_SIZE=$2; shift 2;;
    *)                 usage;;
  esac
done
[[ -z "${DATA_DIR:-}" || -z "${EMB_DIR:-}" ]] && usage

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

python -m baseline.aggregated_features_baseline.create_embeddings \
  --data-dir "$DATA_DIR" \
  --embeddings-dir "$EMB_DIR" \
  --num-days $ND_ARGS \
  --top-n $TOP_N \
  $( $USE_MF && echo "--use-matrix-factorization" ) \
  --embedding-size $EMB_SIZE

echo "Embeddings saved to $EMB_DIR"

# 5) run validator
echo "Running validator"
python -m validator.run \
    --data-dir "$DATA_DIR" \
    --embeddings-dir "$EMB_DIR"