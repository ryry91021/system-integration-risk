import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.graph_dataset import load_dataset


def flatten_graphs(graphs: list)-> tuple[np.ndarray, np.ndarray]:
    """
    Combines node features and labels into arrays, ignoring connections
    Args:
        graphs (list[torch_geometric.data.Data]): Graphs containing node features and labels
    Returns:
        tuple[np.ndarray, np.ndarray]: Features shaped (nodes, num of features), failure impacts shaped (total nodes)
    """
    x = np.concatenate([graph.x.cpu().numpy() for graph in graphs], axis=0)
    y = np.concatenate([graph.y.cpu().numpy() for graph in graphs], axis=0)
    return x, y


def train_baseline(graphs, seed=42)-> RandomForestRegressor:
    """
    Trains random forest for node failure impact prediction from node features
    Args:
        graphs (list[torch_geometric.data.Data]): Labeled training graphs
        seed (int=42): Random seed for reproducible training
    Returns:
        RandomForestRegressor: Fitted model for training
    """
    x_train, y_train = flatten_graphs(graphs)

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(x_train, y_train)

    return model


def predict_baseline(model: RandomForestRegressor, graphs)-> np.ndarray:
    """
    Uses trained Random Forest to predict failure impact for each node in supplied graph
    Args:
        model (RandomForestRegressor): Fitted model
        graphs (list[torch_geometric.data.Data]): Graphs with node features and labels. Labels required by flattening implementation
    Returns:
        np.ndarray: Predicted failure impacts (total_nodes), preserving graph and node order in each graph

    """
    x, _ = flatten_graphs(graphs)

    return model.predict(x)


if __name__ == "__main__":

    dataset = load_dataset()

    x_train, y_train = flatten_graphs(
        dataset["train"]
    )

    x_val, y_val = flatten_graphs(
        dataset["validation"]
    )

    print("=" * 50)
    print("RANDOM FOREST BASELINE")
    print("=" * 50)

    print(f"Training samples: {len(y_train)}")
    print(f"Validation samples: {len(y_val)}")
    print(f"Input features: {x_train.shape[1]}")

    print("\nTraining Random Forest...")

    model = train_baseline(
        dataset["train"],
        seed=42,
    )

    predictions = model.predict(x_val)

    assert predictions.shape == y_val.shape
    assert np.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()

    mae = mean_absolute_error(
        y_val, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )

    print("\nValidation Results")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")

    print("\nSample Predictions:")

    for i in range(min(10, len(predictions))):
        print(
            f"Predicted: {predictions[i]:.4f} "
            f"Actual: {y_val[i]:.4f}"
        )

    print("\nRandom Forest baseline successful.")
    print("=" * 50)