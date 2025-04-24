import os
from transformers import GPT2Tokenizer, GPT2LMHeadModel, T5ForConditionalGeneration, T5Tokenizer
from test_utils.test_utils import evaluate_summary_model
from models.fine_tune_t5_model import generate_summary_t5_without_graphs, generate_summary_t5_with_graphs

def test_t5_model(model, tokenizer, json_folder, json_files, test_without_graphs=True):
    """
    Evaluates a T5 summarization model with or without graph input.
    Input:
        model (T5ForConditionalGeneration): Trained T5 model.
        tokenizer (T5Tokenizer): Tokenizer for the T5 model.
        json_folder (str): Folder containing article JSONs.
        json_files (list): List of filenames to evaluate.
        test_without_graphs (bool): Whether to use graph-free version.
    Output:
        None (prints evaluation metrics).
    """
    def t5_summary_generator(json_data):
        if test_without_graphs:
            return generate_summary_t5_without_graphs(json_data, model, tokenizer)
        else:
            return generate_summary_t5_with_graphs(json_data, model, tokenizer)

    tokenizer_ppl = GPT2Tokenizer.from_pretrained("gpt2")
    model_ppl = GPT2LMHeadModel.from_pretrained("gpt2")
    model_ppl.eval()

    evaluate_summary_model(
        json_folder,
        json_files,
        summary_generator=t5_summary_generator,
        tokenizer_ppl=tokenizer_ppl,
        model_ppl=model_ppl
    )

def main():
    """
    Entry point to evaluate both graph-based and non-graph T5 models.
    Input: None
    Output: Evaluation results printed to console.
    """
    json_folder = "/output/val_article_json_files"
    json_files = sorted(os.listdir(json_folder))[:700]

    t5_without_graphs_model = "models/saved_models/t5-summarizer-finetuned-without-graphs"
    model_without_graphs = T5ForConditionalGeneration.from_pretrained(t5_without_graphs_model)
    tokenizer_without_graphs = T5Tokenizer.from_pretrained(t5_without_graphs_model)
    test_t5_model(model_without_graphs, tokenizer_without_graphs, json_folder, json_files, test_without_graphs=True)

    t5_with_graphs_model = "models/saved_models/t5-summarizer-with_graphs"
    model_with_graphs = T5ForConditionalGeneration.from_pretrained(t5_with_graphs_model)
    tokenizer_with_graphs = T5Tokenizer.from_pretrained(t5_with_graphs_model)
    test_t5_model(model_with_graphs, tokenizer_with_graphs, json_folder, json_files, test_without_graphs=False)

if __name__ == "__main__":
    main()
