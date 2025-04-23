import unittest
from unittest.mock import MagicMock, patch
import tempfile
import os
import json
import torch

from models.fine_tune_t5_model import (
    flatten_complete_text,
    process_single_file_without_graphs,
    generate_summary_t5,
)

class TestT5SummarizerPipeline(unittest.TestCase):

    def test_flatten_complete_text(self):
        input_dict = {
            "Intro": "This is the intro.",
            "Conclusion": "This is the end."
        }
        flat_text = flatten_complete_text(input_dict)
        self.assertIn("intro", flat_text.lower())
        self.assertIn("end", flat_text.lower())

    def test_process_single_file_without_graphs(self):
        data = {
            "abstract_text": "This is the abstract.",
            "complete_text": {
                "Intro": "Some intro text.",
                "Body": "Some body content."
            }
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(data, f)
            file_path = f.name

        result = process_single_file_without_graphs(file_path)
        os.remove(file_path)
        self.assertIsNotNone(result)
        self.assertIn("input_text", result)
        self.assertIn("target_text", result)

    def test_generate_summary_t5(self):
        tokenizer = MagicMock()
        model = MagicMock()
        tokenizer.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
        model.generate.return_value = torch.tensor([[0, 1, 2]])
        tokenizer.decode.return_value = "This is a generated summary."

        summary = generate_summary_t5(tokenizer, model, "This is input", torch.device("cpu"))
        self.assertEqual(summary, "This is a generated summary.")

if __name__ == "__main__":
    unittest.main()
