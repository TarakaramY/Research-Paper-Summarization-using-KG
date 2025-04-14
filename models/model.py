import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from torch_geometric.nn import GCNConv, GraphConv, GATConv, global_mean_pool,GATv2Conv


class GraphCNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=1, num_layers=3, dropout=0.5):
        super(GraphCNN, self).__init__()

        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # Input layer
        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Final conv layer
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))

        # MLP Head
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x, edge_index, edge_attr=None):
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            residual = x

            edge_weight = edge_attr.squeeze() if edge_attr is not None and edge_attr.ndim == 2 else None
            x = conv(x, edge_index, edge_weight=edge_weight)

            x = norm(x)
            x = F.gelu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

            if x.shape == residual.shape:
                x += residual  # Residual connection

        return self.mlp(x)


class GraphAttentionCNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=1, num_layers=3, heads=4, dropout=0.5, use_pool=False):
        super(GraphAttentionCNN, self).__init__()

        self.use_pool = use_pool
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        # First GAT layer
        self.layers.append(GATv2Conv(input_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        self.norms.append(nn.LayerNorm(hidden_dim))

        # Intermediate GAT layers
        for _ in range(num_layers - 2):
            self.layers.append(GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Final GAT layer (single head)
        self.layers.append(GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=True))
        self.norms.append(nn.LayerNorm(hidden_dim))

        # MLP prediction head
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        for i, (conv, norm) in enumerate(zip(self.layers, self.norms)):
            residual = x
            x = conv(x, edge_index)
            x = norm(x)
            x = F.leaky_relu(x, negative_slope=0.2)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if x.shape == residual.shape:
                x += residual  # residual connection

        if self.use_pool:
            x = global_mean_pool(x, batch)  # for whole-graph tasks

        return self.mlp(x)


class SummarizationModel:
    def __init__(self, input_dim, model_type="gcn", device=None):
        """
        Wrapper for the Graph CNN model

        Args:
            input_dim (int): Input feature dimension
            model_type (str): "gcn" or "gat"
            device (torch.device, optional): CPU or GPU (MPS for Mac)
        """
        self.input_dim = input_dim
        self.model_type = model_type
        # self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device("cpu")

        if model_type == "gcn":
            self.model = GraphCNN(input_dim).to(self.device)
        elif model_type == "gat":
            self.model = GraphAttentionCNN(input_dim).to(self.device)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01, weight_decay=5e-4)

        pos_weight = torch.tensor([542661 / 137966]).to(self.device)

        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def train(self, data, data_val, epochs=100):
        """
        Train the model on a single Data object (PyG)

        Args:
            data (torch_geometric.data.Data): Graph data with train/val/test masks

        Returns:
            dict: Training history
        """
        data = data.to(self.device)
        data_val = data_val.to(self.device)
        self.model.train()
        vals_unique, counts = torch.unique(data_val.y[data_val.val_mask], return_counts=True)

        label_count = {int(v.item()): c.item() for v, c in zip(vals_unique, counts)}
        pos_count = label_count.get(1, 0)
        neg_count = label_count.get(0, 0)

        if pos_count > 0 and neg_count > 0:
            pos_weight = torch.tensor([neg_count / pos_count], device=self.device)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            # Avoid training if no positive or negative examples exist
            print("⚠️ Skipping weight calculation: Validation labels are imbalanced.")
            self.criterion = nn.BCEWithLogitsLoss()

        history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

        for epoch in range(epochs):
            self.optimizer.zero_grad()
            out = self.model(data.x, data.edge_index, data.edge_attr)
            loss = self.criterion(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            self.optimizer.step()

            train_acc = self.compute_accuracy(out[data.train_mask], data.y[data.train_mask])

            self.model.eval()
            with torch.no_grad():
                out = self.model(data_val.x, data_val.edge_index, data_val.edge_attr)
                val_loss = self.criterion(out[data_val.val_mask], data_val.y[data_val.val_mask])
                val_acc = self.compute_accuracy(out[data_val.val_mask], data_val.y[data_val.val_mask])
            self.model.train()

            history['train_loss'].append(loss.item())
            history['val_loss'].append(val_loss.item())
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        return history

    def compute_accuracy(self, output, target):
        if target.size(0) == 0:
            return 0.0  # Avoid division by zero
        pred = (output > 0).float()
        correct = (pred == target).sum().item()
        return correct / target.size(0)

    def score_nodes(self, data):
        self.model.eval()
        data = data.to(self.device)
        with torch.no_grad():
            logits = self.model(data.x, data.edge_index, data.edge_attr)
            probs = torch.sigmoid(logits)
        return probs.squeeze()

    def predict(self, data):
        return self.score_nodes(data)

    def evaluate(self, data):
        """
        Evaluate the model on test nodes
        """
        self.model.eval()
        data = data.to(self.device)

        with torch.no_grad():
            out = self.model(data.x, data.edge_index, data.edge_attr)
            test_loss = self.criterion(out[data.test_mask], data.y[data.test_mask])
            test_acc = self.compute_accuracy(out[data.test_mask], data.y[data.test_mask])

            pred = (out[data.test_mask] > 0).float()
            target = data.y[data.test_mask]

            tp = ((pred == 1) & (target == 1)).sum().item()
            fp = ((pred == 1) & (target == 0)).sum().item()
            fn = ((pred == 0) & (target == 1)).sum().item()

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            'test_loss': test_loss.item(),
            'test_acc': test_acc,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def get_summary_nodes(self, batch_data, top_k=5):
        scores = self.score_nodes(batch_data)
        topk = torch.topk(scores, k=min(top_k, scores.size(0)))
        return topk.indices.cpu().tolist()

    def generate_summary(self, processor, summary_nodes, max_sentences=5):
        """
        Generate textual summary from predicted nodes using sentence mapping
        """
        # Get node IDs from graph
        node_ids = list(processor.graph.nodes())

        summary_sentences = set()
        for node_idx in summary_nodes:
            node_id = node_ids[node_idx]
            sentences = processor.node_sentence_map.get(node_id, [])
            if not isinstance(sentences, list):
                sentences = [sentences]
            summary_sentences.update(sentences)

        # Keep sentences in original document order
        sorted_sents = [s for s in processor.sentences if s in summary_sentences]
        return sorted_sents[:max_sentences]