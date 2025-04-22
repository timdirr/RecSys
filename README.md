# Todo list for Rec Sys group project
## General Todos
- [ ] Read Task Description on TUWEL
- [ ] Explore the dataset (https://www.recsyschallenge.com/2025/#dataset)
- [ ] Clone gitlab repo (after invitation, probably after 14th April)
- [ ] Familiarize with the baseline code
- [ ] Set up development environment
- [ ] Run the Baseline

## Steps for running the baseline

### 1. Download the [dataset](https://data.recsys.synerise.com/dataset/ubc_data/ubc_data.tar.gz), move it into the `data` folder and unzip it

### 2. Create conda environment with all the required packages:
```
numpy==2.1
pandas==2.2.3
pytorch_lightning==2.2.4
torch==2.5
torchmetrics==1.3.2
tqdm==4.65.0
neptune
rich
pyarrow==19.0.1
```

### 3. Split the dataset:
```bash	
python -m data_utils.split_data --challenge-data-dir data
```

### 4. Create embeddings: 
```bash
python -m baseline.aggregated_features_baseline.create_embeddings --data-dir data --embeddings-dir embeddings --top-n 10
```

### 5. Run baseline: 
```bash
python -m training_pipeline.train --data-dir data --embeddings-dir <your-embeddings-dir> --tasks churn propensity_category propensity_sku --log-name <my_experiment> --accelerator gpu --devices 0 --disable-relevant-clients-check
```

