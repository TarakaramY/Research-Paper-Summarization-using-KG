import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool, GATv2Conv
from torch_geometric.data import Batch

from utils.pubmedprocesser import PubMedProcessor, convert_to_data
import os
import pickle

class GraphCNN(nn.Module):
    """
    Graph Convolutional Network for node classification.
    Input: Node features, edge index, edge weights.
    Output: Node-level predictions.
    """
    def __init__(self, input_dim, hidden_dim=64, output_dim=1, num_layers=3, dropout=0.5):
        super(GraphCNN, self).__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x, edge_index, edge_attr=None):
        """
        Forward pass of the GCN.
        Input: Features, edge indices, optional edge attributes.
        Output: Node predictions.
        """
        for conv, norm in zip(self.convs, self.norms):
            residual = x
            edge_weight = edge_attr.squeeze() if edge_attr is not None and edge_attr.ndim == 2 else None
            x = conv(x, edge_index, edge_weight=edge_weight)
            x = norm(x)
            x = F.gelu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if x.shape == residual.shape:
                x += residual
        return self.mlp(x)

class GraphAttentionCNN(nn.Module):
    """
    Graph Attention Network using GATv2Conv layers.
    Input: Node features, edge index, optional batch.
    Output: Node-level predictions.
    """
    def __init__(self, input_dim, hidden_dim=64, output_dim=1, num_layers=3, heads=4, dropout=0.5, use_pool=False):
        super(GraphAttentionCNN, self).__init__()
        self.use_pool = use_pool
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.layers.append(GATv2Conv(input_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        self.norms.append(nn.LayerNorm(hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.layers.append(GATv2Conv(hidden_dim, hidden_dim, heads=1, concat=True))
        self.norms.append(nn.LayerNorm(hidden_dim))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        """
        Forward pass of the GAT.
        Input: Features, edge indices, optional edge_attr and batch.
        Output: Node predictions.
        """
        for conv, norm in zip(self.layers, self.norms):
            residual = x
            x = conv(x, edge_index)
            x = norm(x)
            x = F.leaky_relu(x, negative_slope=0.2)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if x.shape == residual.shape:
                x += residual
        if self.use_pool:
            x = global_mean_pool(x, batch)
        return self.mlp(x)

class SummarizationModel:
    """
    Wrapper for training, evaluation, and prediction using GCN or GAT.
    Input: Model config and PyG data.
    Output: Trained model or node predictions.
    """
    def __init__(self, input_dim, model_type="gcn", device=None):
        self.input_dim = input_dim
        self.model_type = model_type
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
        Trains the model.
        Input: Training and validation PyG data.
        Output: Training history (loss and accuracy).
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
                print(f"Epoch {epoch + 1}/{epochs} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        return history

    def compute_accuracy(self, output, target):
        """
        Computes binary classification accuracy.
        Input: Predictions and targets.
        Output: Accuracy score.
        """
        if target.size(0) == 0:
            return 0.0
        pred = (output > 0).float()
        correct = (pred == target).sum().item()
        return correct / target.size(0)

    def score_nodes(self, data):
        """
        Scores nodes using the trained model.
        Input: Graph data.
        Output: Node scores.
        """
        self.model.eval()
        data = data.to(self.device)
        with torch.no_grad():
            logits = self.model(data.x, data.edge_index, data.edge_attr)
            probs = torch.sigmoid(logits)
        return probs.squeeze()

    def predict(self, data):
        """
        Predicts scores for given graph nodes.
        Input: Graph data.
        Output: Node-level predictions.
        """
        return self.score_nodes(data)

    def evaluate(self, data):
        """
        Evaluates model on test nodes.
        Input: Graph data.
        Output: Metrics dict.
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
        return {'test_loss': test_loss.item(), 'test_acc': test_acc, 'precision': precision, 'recall': recall, 'f1': f1}

    def get_summary_nodes(self, batch_data, top_k=5):
        """
        Returns top-k scored nodes.
        Input: Graph batch data.
        Output: Top-k node indices.
        """
        scores = self.score_nodes(batch_data)
        topk = torch.topk(scores, k=min(top_k, scores.size(0)))
        return topk.indices.cpu().tolist()

def generate_summary(model_path, json_data):
    """
    Generates summary from JSON using a saved model.
    Input: Model path, JSON article data.
    Output: List of summary-worthy sentences.
    """
    processor = PubMedProcessor()
    processor.parse_article(json_data)
    processor.process_all_sections()
    processor.extract_entities()
    processor.extract_biomedical_terms()
    processor.extract_relations()
    processor.build_knowledge_graph()
    graph_cnn_data = processor.prepare_graph_cnn_data()
    model_core = torch.load(model_path, weights_only=False)
    device = next(model_core.parameters()).device
    graph_data = convert_to_data(graph_cnn_data).to(device)
    model_core.eval()
    with torch.no_grad():
        output = model_core(graph_data.x, graph_data.edge_index, graph_data.edge_attr)
        scores = output.squeeze()
        topk = torch.topk(scores, k=min(10, scores.size(0)))
        top_indices = topk.indices.cpu().tolist()
    reverse_mapping = {v: k for k, v in graph_cnn_data['node_mapping'].items()}
    node_ids = [reverse_mapping[idx] for idx in top_indices]
    summary_sentences = []
    for node_id in node_ids:
        entity_text, label = node_id.rsplit("_", 1)
        for ent in processor.entities:
            if ent['text'] == entity_text and ent['label'] == label:
                summary_sentences.append(ent['sentence'])
                break
    seen = set()
    final_summary = []
    for s in summary_sentences:
        if s not in seen:
            final_summary.append(s)
            seen.add(s)
    return final_summary

def train_summarization_model(graph_cnn_data_train, graph_cnn_data_val, graph_cnn_data_test, model_type):
    """
    Trains and evaluates a GCN or GAT summarization model.
    Input: Training, validation, test graph data.
    Output: Trained model.
    """
    input_dim = graph_cnn_data_train[0].x.shape[1]
    model = SummarizationModel(input_dim, model_type=model_type)
    train_batch = Batch.from_data_list(graph_cnn_data_train)
    val_batch = Batch.from_data_list(graph_cnn_data_val)
    test_batch = Batch.from_data_list(graph_cnn_data_test)
    history = model.train(train_batch, val_batch, epochs=100)
    metrics = model.evaluate(test_batch)
    print(f"\nTest metrics: {metrics}")
    return model

def load_dataset(output_dir):
    """
    Loads dataset from pickle file.
    Input: Output directory path.
    Output: Loaded dataset.
    """
    dataset_path = os.path.join(output_dir, 'graph_dataset.pkl')
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"No dataset found at {dataset_path}")
    with open(dataset_path, 'rb') as f:
        dataset = pickle.load(f)
    return dataset

def save_model(model, model_path):
    """
    Saves model weights to disk.
    Input: Model and file path.
    Output: None.
    """
    torch.save(model.model, model_path)

def main():
    """
    Runs full training workflow for GCN and GAT models.
    Input: None.
    Output: Saved models.
    """
    dataset = load_dataset("data")
    gcn_model = train_summarization_model(dataset['train'][:7000], dataset['val'][:700], dataset['test'][:700], model_type="gcn")
    save_model(gcn_model, 'models/saved_models/model_full_gcn.pt')
    gat_model = train_summarization_model(dataset['train'][:7000], dataset['val'][:700], dataset['test'][:700], model_type="gat")
    save_model(gat_model, 'models/saved_models/model_full_gat.pt')
