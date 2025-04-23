import torch
from utils.pubmedprocesser import load_json_data
import os
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

smoothie = SmoothingFunction().method4
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

def calculate_perplexity(tokenizer,text,model_ppl):
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        outputs = model_ppl(**encodings, labels=encodings["input_ids"])
        loss = outputs.loss
    return torch.exp(loss).item()

def evaluate_summary_model(json_folder,json_files, summary_generator,tokenizer_ppl,model_ppl):
    total_bleu = 0
    total_ppl = 0
    rouge_agg = {k: {"precision": 0, "recall": 0, "f1": 0} for k in ["rouge1", "rouge2", "rougeL"]}

    for idx, file in enumerate(json_files):
        print(f"🔄 Processing [{idx+1}/{len(json_files)}]: {file}")
        json_path = os.path.join(json_folder, file)
        json_data = load_json_data(json_path)

        if "abstract_text" not in json_data or not json_data["abstract_text"]:
            print("⛔ No abstract found, skipping.")
            continue

        # Generate summary using the passed-in generator
        summary = summary_generator(json_data)

        if isinstance(summary, list):
            summary_text = " ".join(summary)
        else:
            summary_text = summary.strip()

        reference_text = json_data["abstract_text"].replace("<S>", "").replace("</S>", "").strip()

        # BLEU
        bleu_scores = [sentence_bleu([reference_text.split()], sent.split(), smoothing_function=smoothie) for sent in summary_text.split("\n") if sent.strip()]
        avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0
        total_bleu += avg_bleu

        # ROUGE
        rouge_scores = scorer.score(reference_text, summary_text)
        for k in rouge_agg:
            total = rouge_scores[k]
            rouge_agg[k]["precision"] += total.precision
            rouge_agg[k]["recall"] += total.recall
            rouge_agg[k]["f1"] += total.fmeasure

        total_ppl += calculate_perplexity(tokenizer_ppl, summary_text, model_ppl)

    # Averages
    N = len(json_files)
    print("\n📊 Final Averaged Evaluation (Over all test Documents):")
    print(f"🔹 Average BLEU: {total_bleu / N:.4f}")
    print(f"🔻 Average Perplexity: {total_ppl / N:.4f}")
    print("\n🔸 ROUGE (Avg over 100):")
    for k, v in rouge_agg.items():
        print(f"{k.upper()} - Precision: {v['precision'] / N:.4f}, Recall: {v['recall'] / N:.4f}, F1: {v['f1'] / N:.4f}")


