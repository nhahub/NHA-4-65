# Data Directory

This repository intentionally excludes the AML dataset files from version control.
The raw CSV and the generated parquet files must be downloaded or regenerated locally before running the pipeline.

## Expected folder structure

- data/raw/
- data/processed/

The repository keeps these folders with placeholder files so the structure is preserved without committing the dataset itself.

## Dataset source

IBM Transactions for Anti Money Laundering (AML)

- Kaggle: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml

## Download instructions

1. Download the dataset from the Kaggle link above.
2. Download the file named HI-Small_Trans.csv.
3. Place it at:

   data/raw/HI-Small_Trans.csv

4. Keep the file local only; do not commit it to GitHub.

## Reproduction workflow

1. Place the raw CSV at data/raw/HI-Small_Trans.csv.
2. Run the full pipeline to generate the processed parquet files and train the model:

   ```bash
   python run_pipeline.py
   ```

   or:

   ```bash
   make train
   ```

3. The pipeline will create processed parquet files in data/processed/ such as:
   - train.parquet
   - val.parquet
   - test.parquet
   - 01_clean.parquet

4. The trained model artifact will be written to models/aml_model.pkl.

## Notes

- The dataset is large and is not shipped with this repository.
- The raw data and processed features are excluded via .gitignore to keep the repository lightweight and suitable for public release.
- The directory placeholders and this README ensure that the repository remains reproducible without committing the underlying data.
