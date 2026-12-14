# FastLogAD #
Official Implementation of "FastLogAD: Log Anomaly Detection with Mask-Guided Pseudo Anomaly Generation and Discrimination" [read here](https://arxiv.org/abs/2404.08750v1)
## Install Requirements ##
```
pip install -r requirements.txt
```

## Process Data

1. Download and extract the [HDFS dataset](https://zenodo.org/records/8196385). Set `raw_dir` below to the directory containing `HDFS.log` and `preprocessed/anomaly_label.csv`.
2. Parse the raw log and write the processed JSON splits. The parsed and processed directories must exist before the corresponding objects are created:

    from pathlib import Path
    from data.parser import Parser
    from data.processor import LogDataProcessor

    raw_dir = Path("./data/HDFS")
    parsed_dir = raw_dir / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    Parser(str(raw_dir), str(parsed_dir), "HDFS", "drain", {"depth": 5, "st": 0.5}).parse()

    # DeepLog is trained on normal sequences.
    deeplog_dir = raw_dir / "deeplog_data"
    deeplog_dir.mkdir(parents=True, exist_ok=True)
    LogDataProcessor(
        str(parsed_dir), str(deeplog_dir), "HDFS", "session", shuffle=False
    ).process(n_train=4855)

    # HitAnomaly uses the labels for binary classification, so include labeled
    # anomalies in its training/validation split.
    hitanomaly_dir = raw_dir / "hitanomaly_data"
    hitanomaly_dir.mkdir(parents=True, exist_ok=True)
    LogDataProcessor(
        str(parsed_dir), str(hitanomaly_dir), "HDFS", "session",
        shuffle=False, supervised=True
    ).process(n_train=4855)

These commands can be run in a Python shell after installing the requirements. They produce the four JSON files used by the baseline launcher. Keep the two output directories separate because their training splits differ.

## Run DeepLog and HitAnomaly

`run_baseline.py` trains and evaluates either baseline on processed JSON data. For DeepLog:

    python run_baseline.py --model deeplog --dataset HDFS --data-dir ./data/HDFS/deeplog_data

For HitAnomaly:

    python run_baseline.py --model hitanomaly --dataset HDFS --data-dir ./data/HDFS/hitanomaly_data

Both commands accept `--device cpu` or `--device cuda`, and `--epochs` and `--save-dir` can be used to change training length and checkpoint location. DeepLog also accepts `--batch-size`, `--window-size`, and `--top-k`. HitAnomaly uses the pretrained `bert-base-uncased` tokenizer and encoder to embed templates and parameters on first run, so that model must be downloadable from Hugging Face. Embeddings are cached under `data-dir/hitAnomaly/`.

To run another supported dataset, parse and process it with the matching log format and windowing method in `data/parser.py` and `data/processor.py`, then pass its JSON split directory with `--dataset` and `--data-dir`.

## Run FastLogAD ##
1. Set the proper directories and hyperparameters in each .yaml file under **configs**
2. Run the main module with your choice of the generator variant(MLM, Random)

    i.e. MLM generator variant on HDFS:
    ```
    python -m main --config hdfs.yaml
    ```

    Random generator variant on Thunderbird:
    ```
    python -m main --config thunderbird.yaml
    ```
