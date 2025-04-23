import unittest
import tempfile
import os
import json
from data.convert_txt_to_json import get_json_objects, save_json_objects

class TestArticleJsonConverter(unittest.TestCase):

    def setUp(self):
        self.sample_data = [
            {
                "article_id": "001",
                "abstract_text": ["This", "is", "an", "abstract."],
                "section_names": ["Introduction", "Conclusion"],
                "sections": [
                    ["This", "is", "the", "intro."],
                    ["This", "is", "the", "end."]
                ]
            }
        ]

        self.valid_line = json.dumps(self.sample_data[0])
        self.invalid_line = '{"article_id": "002", "abstract_text": "Missing closing brace"'

    def test_get_json_objects_valid_and_invalid(self):
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as temp_file:
            temp_file.write(self.valid_line + '\n')
            temp_file.write(self.invalid_line + '\n')
            temp_file_path = temp_file.name

        result = get_json_objects(temp_file_path)
        os.remove(temp_file_path)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["article_id"], "001")

    def test_save_json_objects(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            save_json_objects(self.sample_data, temp_dir)
            output_file = os.path.join(temp_dir, "001.json")
            self.assertTrue(os.path.exists(output_file))

            with open(output_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.assertEqual(data["article_id"], "001")
                self.assertIn("Introduction", data["complete_text"])
                self.assertIn("Conclusion", data["complete_text"])

if __name__ == "__main__":
    unittest.main()

