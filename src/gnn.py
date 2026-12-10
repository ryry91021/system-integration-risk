import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GCNConv

from src.graph_dataset import NUM_FEATURES


class RiskGCN(nn.Module):

    def __init__(
        self,
        input_channels: int = NUM_FEATURES,
        hidden_channels: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.dropout = dropout

        self.conv1 = GCNConv(
            input_channels,
            hidden_channels,
        )

        self.conv2 = GCNConv(
            hidden_channels,
            hidden_channels,
        )

        self.conv3 = GCNConv(
            hidden_channels,
            hidden_channels // 2,
        )

        self.output = nn.Linear(
            hidden_channels // 2,
            1,
        )

    def forward(self, x, edge_index):

        # First graph convolution
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        # Second graph convolution
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        x = F.dropout(
            x,
            p=self.dropout,
            training=self.training,
        )

        # Third graph convolution
        x = self.conv3(x, edge_index)
        x = F.relu(x)

        # Node-level regression
        x = self.output(x)

        # Constrain predictions to [0, 1]
        return torch.sigmoid(x).squeeze(-1)


if __name__ == "__main__":
    from src.graph_dataset import load_dataset

    torch.manual_seed(42)

    dataset = load_dataset()
    sample = dataset["train"][0]

    model = RiskGCN()
    model.eval()

    with torch.no_grad():
        predictions = model(
            sample.x,
            sample.edge_index,
        )

    assert predictions.shape == sample.y.shape
    assert torch.isfinite(predictions).all()
    assert ((predictions >= 0) & (predictions <= 1)).all()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("=" * 50)
    print("GCN MODEL VERIFICATION")
    print("=" * 50)

    print(model)

    print(f"\nTrainable parameters: {parameters:,}")

    print(f"\nGraph: {sample.graph_id}")
    print(f"Nodes: {sample.num_nodes}")
    print(f"Edges: {sample.num_edges}")
    print(f"Input shape: {tuple(sample.x.shape)}")
    print(f"Output shape: {tuple(predictions.shape)}")

    print("\nSample Predictions:")

    for i in range(min(10, sample.num_nodes)):
        print(
            f"{sample.node_ids[i]:<25} "
            f"Predicted: {predictions[i].item():.4f} "
            f"Actual: {sample.y[i].item():.4f}"
        )

    print("\nGCN forward pass successful.")
    print("=" * 50)