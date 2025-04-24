import os
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from models.graph_model import generate_summary
from models.test.test_utils.test_utils import evaluate_summary_model

def test_gcn_model(model_path, json_folder, json_files):
    """
    Runs evaluation on a GCN or GAT model.
    Input:
        model_path (str): Path to the trained model.
        json_folder (str): Directory containing test JSON files.
        json_files (list): List of JSON filenames to evaluate.
    Output:
        None (prints evaluation metrics).
    """
    def gcn_summary_generator(json_data):
        return generate_summary(model_path, json_data)

    tokenizer_ppl = GPT2Tokenizer.from_pretrained("gpt2")
    model_ppl = GPT2LMHeadModel.from_pretrained("gpt2")
    model_ppl.eval()

    evaluate_summary_model(
        json_folder,
        json_files,
        summary_generator=gcn_summary_generator,
        tokenizer_ppl=tokenizer_ppl,
        model_ppl=model_ppl
    )

def main():
    """
    Entry point to evaluate both GCN and GAT models.
    Input: None
    Output: Evaluation results printed to console.
    """
    json_folder = "/output/test_article_json_files"
    json_files = sorted(os.listdir(json_folder))[:700]

    gcn_model = "models/saved_models/model_full_gcn.pt"
    gat_model = "models/saved_models/model_full_gat.pt"

    test_gcn_model(gcn_model, json_folder, json_files)
    test_gcn_model(gat_model, json_folder, json_files)

if __name__ == "__main__":
    main()
