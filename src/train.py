import argparse
import copy
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

from torch_geometric.loader import DataLoader

from src.graph_dataset import load_dataset, NUM_FEATURES
from src.gnn import RiskGCN
from src.baseline import train_baseline, predict_baseline


LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
BATCH_SIZE = 8
MAX_EPOCHS = 300
PATIENCE = 30
HIDDEN_CHANNELS = 64
DROPOUT = 0.2

DEVICE = torch.device("cpu")
OUTPUT_DIR = Path("outputs/ml")


def set_seed(seed: int):
    """
    Sets random seed across all domains
    Args:
        seed (int): Seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(model: RiskGCN, loader, optimizer: torch.optim.Optimizer)-> float:
    """
    Trains model, clears gradients, predicts failure impact, calculates MSE loss, backpropogrates, and updates params
    Args:
        model (RiskGCN): Model for parameter training
        loader (torch_geometric.loader.DataLoader): Labeled training batches with node features, edges, and failure-impact labels
        optimizer (torch.optim.Optimizer): Optimizer that updates model params
    Returns:
        float: Average training MSE across epochs, weighted by num of nodes in batch
    """
    model.train()

    total_loss = 0.0
    total_nodes = 0

    for batch in loader:
        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(
            batch.x,
            batch.edge_index,
        )

        loss = F.mse_loss(
            predictions,
            batch.y,
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch.num_nodes
        total_nodes += batch.num_nodes

    return total_loss / total_nodes


@torch.no_grad()
def validate(model: RiskGCN, loader)-> dict[str, float]:
    """
    Evaluates model on labeled graph batches, runs predictions and accumulated error across nodes
    Args:
        model (RiskGCN): Model to evaluated
        loader (torch_geometric.loader.DataLoader): Collection of labeled evaluation batches
    Returns:
        dict[str, float]: mse, mae, rmse across evaluated nodes
    """
    model.eval()

    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_nodes = 0

    for batch in loader:
        batch = batch.to(DEVICE)

        predictions = model(
            batch.x,
            batch.edge_index,
        )

        errors = predictions - batch.y

        total_squared_error += (
            errors.square().sum().item()
        )

        total_absolute_error += (
            errors.abs().sum().item()
        )

        total_nodes += batch.num_nodes

    mse = total_squared_error / total_nodes

    return {
        "mse": mse,
        "mae": total_absolute_error / total_nodes,
        "rmse": mse ** 0.5,
    }


def train_gnn(dataset, seed=42):
    """
    Runs GCN and random forest training for given seed.
    Runs training until 30 consecutive epochs without MSE improvements
    Args:
        dataset (dict[str, list[torch_geometric.data.Data]_: train and validation graph lilsts with failure-impact labels
        seed (int): controls model initialization, training randomness, data shuffling, and random forest randomness
    Returns:
        dict: Seed, best epoch, number of epochs, training configs, validation metrics, and training history
    """
    set_seed(seed)

    output_dir = OUTPUT_DIR / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        dataset["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    validation_loader = DataLoader(
        dataset["validation"],
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = RiskGCN(
        input_channels=NUM_FEATURES,
        hidden_channels=HIDDEN_CHANNELS,
        dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    history = []

    print("=" * 65)
    print(f"GCN TRAINING — SEED {seed}")
    print("=" * 65)

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer
        )

        validation = validate(model, validation_loader)

        validation_loss = validation["mse"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_mae": validation["mae"],
            "validation_rmse": validation["rmse"],
        })

        if validation_loss < best_loss:

            best_loss = validation_loss
            best_epoch = epoch

            best_state = copy.deepcopy(model.state_dict())

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"Train MSE: {train_loss:.6f} | "
                f"Val MSE: {validation_loss:.6f} | "
                f"Val MAE: {validation['mae']:.6f}"
            )

        if epochs_without_improvement >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("No valid model checkpoint")

    # Restore the best validation checkpoint
    model.load_state_dict(best_state)

    gnn_metrics = validate(model, validation_loader)

    # Train the non-graph baseline using the same seed
    baseline = train_baseline(dataset["train"], seed=seed)

    baseline_predictions = predict_baseline(baseline, dataset["validation"])

    actual = np.concatenate([
        graph.y.numpy()
        for graph in dataset["validation"]
    ])

    errors = baseline_predictions - actual

    baseline_metrics = {
        "mae": float(np.mean(np.abs(errors))),
        "mse": float(np.mean(errors ** 2)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
    }

    # Save models
    torch.save(
        {
            "model_state_dict": best_state,
            "input_channels": NUM_FEATURES,
            "hidden_channels": HIDDEN_CHANNELS,
            "dropout": DROPOUT,
            "seed": seed,
            "best_epoch": best_epoch,
        },
        output_dir / "gnn_model.pt",
    )

    joblib.dump(baseline, output_dir / "random_forest.joblib")

    results = {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "configuration": {
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "hidden_channels": HIDDEN_CHANNELS,
            "dropout": DROPOUT,
            "device": str(DEVICE),
        },
        "gnn_validation": gnn_metrics,
        "baseline_validation": baseline_metrics,
        "history": history,
    }

    (output_dir / "training_results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("TRAINING SUMMARY")
    print("=" * 65)

    print(f"Best epoch: {best_epoch}")
    print(f"Epochs trained: {len(history)}")

    print("\nGCN Validation Results")
    print(f"MAE: {gnn_metrics['mae']:.6f}")
    print(f"RMSE: {gnn_metrics['rmse']:.6f}")

    print("\nRandom Forest Validation Results")
    print(f"MAE: {baseline_metrics['mae']:.6f}")
    print(f"RMSE: {baseline_metrics['rmse']:.6f}")

    print(f"\nModels saved to: {output_dir}")
    print("=" * 65)

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
    )

    args = parser.parse_args()

    # Small graphs generally do not require many CPU threads.
    torch.set_num_threads(2)

    dataset = load_dataset()

    for seed in args.seeds:
        train_gnn(dataset, seed)