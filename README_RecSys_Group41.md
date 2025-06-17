## IMPORTANT: OUR EMBEDDINGS ARE NOT TO JUPYTERHUB IN THE GROUP FOLDER ("/groups/194.035-2025S/Group_41/submission")

# Getting started

# Run the shell file 'run.sh' to set up the environment and run our embedding pipeline.

```bash
bash run.sh
```

# Alternativly, you can follow the steps below to set up the environment and run the pipeline manually


## Create conda environment:

```
conda create -n RecSys python=3.12
conda activate RecSys
```

## Install the required packages (you can also use the `requirements.txt` file):

```bash
pip install numpy pandas pytorch_lightning torchmetrics tqdm neptune rich pyarrow scipy neptune-client
```

Depending on your system, install pytorch with or without CUDA:

```bash
# For CUDA
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
# For CPU
pip3 install torch torchvision torchaudio
```

# Steps for running the training pipeline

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

### 3. Create base embeddings:

```bash
python -m models.create_embeddings --data-dir data --embeddings-dir embeddings
```

### 3.1  Create base embeddings with matrix factorization:
```bash
python -m models.create_embeddings --data-dir data --embeddings-dir embeddings --use-matrix-factorization --embedding-size 128
```

### 4. Refining the embeeddings using the autoencoder:

```bash
python -m models.autoencoder --embeddings-dir embeddings --output-dir embeddings_refined --hidden-dim 1024
```


### 5. Run the training pipeline:

```bash
python -m training_pipeline.train --data-dir data --embeddings-dir embeddings_refined --tasks churn propensity_category propensity_sku --log-name baseline-test --accelerator gpu --devices 0 --disable-relevant-clients-check
```

# Steps for Submission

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

### 2. Create base embeddings:

```bash
python -m models.create_embeddings --data-dir data_submission --embeddings-dir embeddings_submission
```

### 2.1  Create base embeddings with matrix factorization:
```bash
python -m models.create_embeddings --data-dir data_submission --embeddings-dir embeddings_submission --use-matrix-factorization --embedding-size 128
```

### 3. Refining the embeeddings using the autoencoder:

```bash
python -m models.autoencoder --embeddings-dir embeddings_submission --output-dir embeddings_submission_refined --hidden-dim 1024
```

### 4. Copy the client IDs to the final embeddings folder:

```bash
cp embeddings_submission/client_ids.npy embeddings_submission_refined
```

```powershell
Copy-Item embeddings_submission\client_ids.npy -Destination embeddings_submission_refined
```


### 5. Validator for submission:

```bash
python -m validator.run --data-dir data_submission --embeddings-dir embeddings_submission_refined
```

### 6. Submit [here](https://www.codabench.org/competitions/7230/#/participate-tab)
