import unittest
from unittest.mock import patch

import torch
from torch_geometric.data import Data
from models.graph_model import GraphCNN, GraphAttentionCNN, SummarizationModel, generate_summary
import os

class TestGraphModels(unittest.TestCase):

    def setUp(self):
        # Minimal graph with 3 nodes and 2 edges
        self.x = torch.rand((3, 6))  # 6 input features
        self.edge_index = torch.tensor([[0, 1, 1], [1, 0, 2]])  # shape [2, num_edges]
        self.edge_attr = torch.tensor([[1.0], [1.0], [1.0]])
        self.y = torch.tensor([[0.], [1.], [0.]])
        self.train_mask = torch.tensor([1, 1, 0], dtype=torch.bool)
        self.val_mask = torch.tensor([0, 0, 1], dtype=torch.bool)
        self.test_mask = torch.tensor([0, 0, 1], dtype=torch.bool)

        self.data = Data(x=self.x, edge_index=self.edge_index, edge_attr=self.edge_attr,
                         y=self.y, train_mask=self.train_mask, val_mask=self.val_mask, test_mask=self.test_mask)

    def test_graphcnn_forward(self):
        model = GraphCNN(input_dim=6)
        out = model(self.x, self.edge_index, self.edge_attr)
        self.assertEqual(out.shape, (3, 1))

    def test_graphattentioncnn_forward(self):
        model = GraphAttentionCNN(input_dim=6)
        out = model(self.x, self.edge_index)
        self.assertEqual(out.shape, (3, 1))

    def test_summarization_model_training(self):
        model = SummarizationModel(input_dim=6, model_type="gcn", device=torch.device("cpu"))
        history = model.train(self.data, self.data, epochs=2)
        self.assertIn("train_loss", history)
        self.assertEqual(len(history["train_loss"]), 2)

    def test_summarization_model_evaluation(self):
        model = SummarizationModel(input_dim=6, model_type="gat", device=torch.device("cpu"))
        model.train(self.data, self.data, epochs=2)
        metrics = model.evaluate(self.data)
        self.assertIn("f1", metrics)

    @patch("models.graph_model.convert_to_data", side_effect=lambda d: Data(
        x=torch.rand((2, 6)),  # 2 nodes
        edge_index=torch.tensor([[0, 1], [1, 0]]),  # bidirectional edge
        edge_attr=torch.tensor([[1.0], [1.0]]),  # 2 edges, 1 feature each
        y=torch.tensor([[1.0], [0.0]])
    ))
    def test_generate_summary_mocked(self, mock_convert):
        from utils.pubmedprocesser import PubMedProcessor
        PubMedProcessor.parse_article = lambda self, x: {}
        PubMedProcessor.process_all_sections = lambda self: None
        PubMedProcessor.extract_entities = lambda self: [{"text": "test", "label": "X", "sentence": "summary sentence"}]
        PubMedProcessor.extract_biomedical_terms = lambda self: []
        PubMedProcessor.extract_relations = lambda self: []
        PubMedProcessor.build_knowledge_graph = lambda self: None
        PubMedProcessor.prepare_graph_cnn_data = lambda self: {
            'node_features': torch.rand((12, 6)).numpy(),
            'adj_matrix': torch.zeros((12, 12)).numpy(),
            'node_labels': torch.tensor([1] * 12).numpy(),
            'node_mapping': {f"test{i}_X": i for i in range(12)}
        }

        model = GraphCNN(input_dim=6)
        model_path = "temp_model.pt"
        torch.save(model, model_path)

        dummy_json = {"complete_text": {"Sec": "Text"}, "abstract_text": "abstract"}
        result = generate_summary(model_path, dummy_json)
        assert isinstance(result, list)

        os.remove(model_path)


if __name__ == "__main__":
    unittest.main()
