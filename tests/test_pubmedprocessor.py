import unittest
import tempfile
import os
import json
from utils.pubmedprocesser import PubMedProcessor, PubMedDatasetBuilder, load_json_data, convert_to_data
import networkx as nx
import numpy as np

class TestPubMedProcessor(unittest.TestCase):

    def setUp(self):
        self.processor = PubMedProcessor()
        self.text = "Parkinson's disease affects dopamine levels. It is a neuropsychiatric condition."

    def test_preprocess_text(self):
        clean_text = self.processor.preprocess_text("This is a test [1, 2] text.")
        self.assertNotIn("[1, 2]", clean_text)

    def test_split_into_sentences(self):
        sentences = self.processor.split_into_sentences(self.text)
        self.assertGreater(len(sentences), 0)
        self.assertTrue(any("Parkinson" in s for s in sentences))

    def test_extract_entities(self):
        self.processor.split_into_sentences(self.text)
        entities = self.processor.extract_entities()
        self.assertIsInstance(entities, list)

    def test_build_knowledge_graph(self):
        self.processor.split_into_sentences(self.text)
        self.processor.extract_entities()
        self.processor.extract_biomedical_terms()
        self.processor.extract_relations()
        graph = self.processor.build_knowledge_graph()
        self.assertIsInstance(graph, nx.Graph)
        self.assertGreater(len(graph.nodes), 0)


class TestUtilityFunctions(unittest.TestCase):

    def test_load_json_data(self):
        sample = {'article_id': '001'}
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as f:
            json.dump(sample, f)
            temp_path = f.name

        loaded = load_json_data(temp_path)
        os.remove(temp_path)
        self.assertEqual(loaded['article_id'], '001')

    def test_convert_to_data(self):
        graph_data = {
            'node_features': np.array([[0, 1, 0, 0, 0, 2]]),
            'adj_matrix': np.array([[0]]),
            'node_labels': np.array([1])
        }
        data = convert_to_data(graph_data)
        self.assertIsNotNone(data)
        self.assertEqual(data.x.shape[0], 1)


class TestPubMedDatasetBuilder(unittest.TestCase):

    def test_get_all_json_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dummy_file = os.path.join(temp_dir, "dummy.json")
            with open(dummy_file, 'w') as f:
                f.write('{}')

            builder = PubMedDatasetBuilder(temp_dir, temp_dir)
            files = builder.get_all_json_files()
            self.assertIn(dummy_file, files)


if __name__ == "__main__":
    unittest.main()
