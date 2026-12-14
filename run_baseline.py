"""Train and evaluate the DeepLog or HitAnomaly baseline."""

import argparse
import os

import torch

from train_test.tester import DeepLogTester, HitAnomalyTester
from train_test.trainer import DeepLogTrainer, HitAnomalyTrainer
from utils import seed_all


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a baseline on processed FastLogAD JSON data."
    )
    parser.add_argument("--model", choices=("deeplog", "hitanomaly"), required=True)
    parser.add_argument("--dataset", choices=("HDFS", "BGL", "OpenStack", "Thunderbird"), default="HDFS")
    parser.add_argument("--data-dir", required=True,
                        help="Directory containing train.json, valid.json, test_normal.json, and test_abnormal.json.")
    parser.add_argument("--save-dir", default="./saved_models")
    parser.add_argument("--device", default=None, help="For example: cuda or cpu. Defaults to CUDA when available.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2048,
                        help="DeepLog batch size; HitAnomaly currently processes one sequence at a time.")
    parser.add_argument("--window-size", type=int, default=10, help="DeepLog input window size.")
    parser.add_argument("--top-k", type=int, default=None,
                        help="DeepLog anomaly threshold; defaults to 6 for HDFS and 150 otherwise.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    seed_all(args.seed)

    model_dir = os.path.join(args.save_dir, args.model, args.dataset.lower())
    common = {
        "dataset": args.dataset,
        "data_dir": args.data_dir,
        "save_dir": model_dir,
        "device": args.device,
        "epochs": args.epochs,
    }

    if args.model == "deeplog":
        top_k = args.top_k
        if top_k is None:
            top_k = 6 if args.dataset == "HDFS" else 150
        options = {
            **common,
            "model_dir": model_dir,
            "model_path": os.path.join(model_dir, "best_deeplog.pth"),
            "batch_size": args.batch_size,
            "window_size": args.window_size,
            "hidden_size": 64,
            "num_layers": 2,
            "embedding_dim": 64,
            "dropout": 0.1,
            "k": top_k,
            "lr": 0.001,
            "lr_step": (50, 80),
            "lr_decay_ratio": 0.1,
        }
        DeepLogTrainer(options).train()
        DeepLogTester(options).test()
    else:
        options = {
            **common,
            "embed_dim": 768,
            "hidden_dim": 128,
            "dff": 128,
            "heads": 4,
        }
        HitAnomalyTrainer(options).train()
        HitAnomalyTester(options).test()


if __name__ == "__main__":
    main()
