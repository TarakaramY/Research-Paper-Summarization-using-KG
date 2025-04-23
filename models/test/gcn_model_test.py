import os
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from utils.pubmedprocesser import convert_to_data
from utils.pubmedprocesser import PubMedProcessor, load_json_data, generate_summary

# Initialize once
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model_ppl = GPT2LMHeadModel.from_pretrained("gpt2")
model_ppl.eval()

smoothie = SmoothingFunction().method4
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

# Folder path
json_folder = "/Users/tarakaram/Documents/CS6120-Spring/pubmed-dataset/test_article_json_files"
json_files = sorted(os.listdir(json_folder))[:700]


def calculate_perplexity(text):
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        outputs = model_ppl(**encodings, labels=encodings["input_ids"])
        loss = outputs.loss
    return torch.exp(loss).item()


def test_gcn_model(model_path,json_files):
    total_bleu = 0
    total_ppl = 0
    rouge_agg = {k: {"precision": 0, "recall": 0, "f1": 0} for k in ["rouge1", "rouge2", "rougeL"]}
    for idx, file in enumerate(json_files):
        print(f"🔄 Processing [{idx + 1}/{len(json_files)}]: {file}")


        json_path = os.path.join(json_folder, file)
        json_data = load_json_data(json_path)

        if "abstract_text" not in json_data or not json_data["abstract_text"]:
            print("⛔ No abstract found, skipping.")
            continue

        final_summary = generate_summary(model_path,json_data)

        summary_text = " ".join(final_summary)
        reference_text = json_data["abstract_text"].replace("<S>", "").replace("</S>", "").strip()

        # BLEU
        bleu_scores = [sentence_bleu([reference_text.split()], sent.split(), smoothing_function=smoothie) for sent in
                       final_summary]
        avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0
        total_bleu += avg_bleu

        # ROUGE
        rouge_scores = scorer.score(reference_text, summary_text)
        for k in rouge_agg:
            total = rouge_scores[k]
            rouge_agg[k]["precision"] += total.precision
            rouge_agg[k]["recall"] += total.recall
            rouge_agg[k]["f1"] += total.fmeasure

        # Perplexity
        total_ppl += calculate_perplexity(summary_text)

    # Averages
    N = len(json_files)
    print("\n📊 Final Averaged Evaluation (Over all test Documents):")
    print(f"🔹 Average BLEU: {total_bleu / N:.4f}")
    print(f"🔻 Average Perplexity: {total_ppl / N:.4f}")
    print("\n🔸 ROUGE (Avg over 100):")
    for k, v in rouge_agg.items():
        print(f"{k.upper()} - Precision: {v['precision'] / N:.4f}, Recall: {v['recall'] / N:.4f}, F1: {v['f1'] / N:.4f}")

