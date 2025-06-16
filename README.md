# Getting started

Run the shell file 'run.sh' to set up the environment and run our embedding pipeline.

```bash
bash run.sh
```


## Create conda environment:

```
conda create -n RecSys python=3.12
conda activate RecSys
```

## Install the required packages:

```bash
pip install numpy pandas pytorch_lightning torchmetrics tqdm neptune rich pyarrow
```

Depending on your system, install pytorch with or without CUDA:

```bash
# For CUDA
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
# For CPU
pip3 install torch torchvision torchaudio
```

# Steps for running the baseline/training pipeline

### 1. Download the [dataset](https://data.recsys.synerise.com/dataset/ubc_data/ubc_data.tar.gz), move it into the `data` folder and unzip it

#### Linux/Mac:

```bash
mkdir data
cd data
wget https://data.recsys.synerise.com/dataset/ubc_data/ubc_data.tar.gz
tar -xvzf ubc_data.tar.gz
cd ..
```

#### Windows:

```powershell
mkdir data
cd data
Invoke-WebRequest -Uri https://data.recsys.synerise.com/dataset/ubc_data/ubc_data.tar.gz -OutFile ubc_data.tar.gz
tar -xvzf ubc_data.tar.gz
cd ..
```

### 2. Split the dataset:

```bash
python -m data_utils.split_data --challenge-data-dir data
```

### 3. Create embeddings:

```bash
python -m baseline.aggregated_features_baseline.create_embeddings --data-dir data --embeddings-dir embeddings
```

## How you can use matrix factorization to create embeddings:
```bash
python -m baseline.aggregated_features_baseline.create_embeddings --data-dir data --embeddings-dir embeddings --use-matrix-factorization --embedding-size 128
```

### 4. Run baseline:

```bash
python -m training_pipeline.train --data-dir data --embeddings-dir embeddings --tasks churn propensity_category propensity_sku --log-name baseline-test --accelerator gpu --devices 0 --disable-relevant-clients-check
```

## Steps for Submission

### 1. Copy unsplit data into the `data_submission` folder:

#### Linux/Mac:

```bash
mkdir -p data_submission/input
mkdir data_submission/target
cp data/product_buy.parquet data_submission/input
cp data/remove_from_cart.parquet data_submission/input
cp data/add_to_cart.parquet data_submission/input
cp data/page_visit.parquet data_submission/input
cp data/search_query.parquet data_submission/input
cp data/input/relevant_clients.npy data_submission/input
cp data/product_properties.parquet data_submission
```

#### Windows:

```powershell
md data_submission\input -ea 0
md data_submission\target
Copy-Item data\product_buy.parquet -Destination data_submission\input
Copy-Item data\remove_from_cart.parquet -Destination data_submission\input
Copy-Item data\add_to_cart.parquet -Destination data_submission\input
Copy-Item data\page_visit.parquet -Destination data_submission\input
Copy-Item data\search_query.parquet -Destination data_submission\input
Copy-Item data\input\relevant_clients.npy -Destination data_submission\input
Copy-Item data\product_properties.parquet -Destination data_submission
```

### 2. Create embeddings:

```bash
python -m baseline.aggregated_features_baseline.create_embeddings --data-dir data_submission --embeddings-dir embeddings_submission
```

### 3. Validator for submission:

```bash
python -m validator.run --data-dir data_submission --embeddings-dir embeddings_submission
```

### 4. Submit [here](https://www.codabench.org/competitions/7230/#/participate-tab)
