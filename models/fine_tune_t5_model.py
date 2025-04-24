import json
import os
from concurrent.futures import ThreadPoolExecutor
from datasets import Dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Seq2SeqTrainer
from transformers import Seq2SeqTrainingArguments
from tqdm import tqdm
from utils.pubmedprocesser import load_json_data, PubMedProcessor
import torch

def graph_to_text_triples(processor):
    # Converts knowledge graph edges into readable triple strings.
    # Input: PubMedProcessor with populated graph
    # Output: string of triples formatted as "Entity → Relation → Entity"
    triples = []
    for source, target, data in processor.graph.edges(data=True):
        source_name = processor.graph.nodes[source]['name']
        target_name = processor.graph.nodes[target]['name']
        relation = data['type']
        triple = f"{source_name} → {relation} → {target_name}"
        triples.append(triple)
    return "\n".join(triples)

def get_all_json_files(folder):
    # Retrieves all JSON files in a given directory.
    # Input: folder path (str)
    # Output: list of JSON file paths
    all_files = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.endswith('.json'):
                all_files.append(os.path.join(root, file))
    return all_files

def flatten_complete_text(complete_text_dict):
    # Flattens section-wise complete text into a single string.
    # Input: dict or string
    # Output: combined text string
    if isinstance(complete_text_dict, dict):
        return " ".join(complete_text_dict.values()).strip()
    return complete_text_dict.strip() if isinstance(complete_text_dict, str) else ""

def process_single_file_without_graphs(file):
    # Processes a JSON file and returns text-summary pair without graph use.
    # Input: file path (str)
    # Output: dict with input_text and target_text or None
    try:
        json_data = load_json_data(file)
        complete_text = flatten_complete_text(json_data.get("complete_text", ""))
        abstract = json_data.get("abstract_text", "").strip()
        if complete_text and abstract:
            return {"input_text": complete_text, "target_text": abstract}
    except Exception as e:
        print(f"Error in file {file}: {e}")
    return None

def process_single_file_graph(file):
    # Processes a JSON file using graph-based input.
    # Input: file path (str)
    # Output: dict with input_text (triples) and target_text or None
    try:
        processor = PubMedProcessor()
        json_data = load_json_data(file)
        processor.parse_article(json_data)
        processor.process_all_sections()
        processor.extract_entities()
        processor.extract_biomedical_terms()
        processor.extract_relations()
        processor.build_knowledge_graph()

        triples = graph_to_text_triples(processor)
        abstract = json_data.get("abstract_text", "").strip()

        if triples and abstract:
            return {"input_text": triples, "target_text": abstract}
    except Exception as e:
        print(f"Error in file {file}: {e}")
    return None

def process_multiple_files(folder):
    # Processes all files in folder using graphs for input.
    # Input: folder path (str)
    # Output: list of processed examples
    json_files = get_all_json_files(folder)
    print(f"Found {len(json_files)} files. Processing...")

    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for result in tqdm(executor.map(process_single_file_graph, json_files), total=len(json_files)):
            if result:
                results.append(result)

    print(f"Processed {len(results)} successful examples")
    return results

def process_multiple_files_without_graphs(folder):
    # Processes all files using raw text instead of graphs.
    # Input: folder path (str)
    # Output: list of processed examples
    json_files = get_all_json_files(folder)
    print(f"Found {len(json_files)} files. Processing...")

    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for result in tqdm(executor.map(process_single_file_without_graphs, json_files), total=len(json_files)):
            if result:
                results.append(result)

    print(f"Processed {len(results)} successful examples")
    return results

def save_as_dataset(output_path, results):
    # Saves processed examples as a JSON file.
    # Input: output path (str), list of examples
    # Output: None (writes to file)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Dataset saved to {output_path}")

def train_model(path, tokenizer, model):
    # Trains a T5 model on a given dataset path.
    # Input: dataset path (str), tokenizer, model
    # Output: trained model and tokenizer
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    hf_dataset = Dataset.from_list(data)

    def tokenize(batch):
        model_inputs = tokenizer(batch['input_text'], padding="max_length", truncation=True, max_length=512)
        labels = tokenizer(batch['target_text'], padding="max_length", truncation=True, max_length=128)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    hf_dataset = hf_dataset.map(tokenize, batched=True)
    train_test = hf_dataset.train_test_split(test_size=0.1)
    train_dataset = train_test['train']
    eval_dataset = train_test['test']

    args = Seq2SeqTrainingArguments(
        output_dir="./t5-summarizer",
        learning_rate=3e-4,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=8,
        weight_decay=0.01,
        logging_dir="./logs",
        save_total_limit=1,
        save_strategy="epoch",
        predict_with_generate=True
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer
    )

    trainer.train()
    return model, tokenizer

def generate_summary_t5_with_graphs(json_data, model, tokenizer):
    # Generates summary using graph-based triples.
    # Input: json_data (dict), model, tokenizer
    # Output: summary text (str)
    processor = PubMedProcessor()
    processor.parse_article(json_data)
    processor.process_all_sections()
    processor.extract_entities()
    processor.extract_biomedical_terms()
    processor.extract_relations()
    processor.build_knowledge_graph()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    input_text = graph_to_text_triples(processor)
    return generate_summary_t5(tokenizer, model, input_text, device)

def generate_summary_t5(tokenizer, model, text, device):
    # Generates summary from input using T5 model.
    # Input: tokenizer, model, text (str), device
    # Output: generated summary (str)
    inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
    inputs = {key: val.to(device) for key, val in inputs.items()}
    output_ids = model.generate(**inputs, max_length=128)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

def generate_summary_t5_without_graphs(json_data, model, tokenizer):
    # Generates summary from full article text (no graphs).
    # Input: json_data (dict), model, tokenizer
    # Output: summary text (str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    complete_text = flatten_complete_text(json_data.get("complete_text", ""))
    return generate_summary_t5(tokenizer, model, complete_text, device)

def main():
    # Orchestrates dataset creation, training, and evaluation
    # Input: None
    # Output: None (prints generated summaries)
    folder = "data/output/train_article_json_files"
    results_graphs = process_multiple_files(folder)
    save_as_dataset("./graph_summary_dataset_all.json", results_graphs)

    results_without_graphs = process_multiple_files_without_graphs(folder)
    save_as_dataset("./graph_summary_dataset_all_without_graphs.json", results_without_graphs)

    tokenizer_without_graph = T5Tokenizer.from_pretrained("t5-base")
    model_without_graph = T5ForConditionalGeneration.from_pretrained("t5-base")
    model_without_graph, tokenizer_without_graph = train_model(
        "./graph_summary_dataset_all_without_graphs.json",
        model_without_graph, tokenizer_without_graph
    )

    tokenizer = T5Tokenizer.from_pretrained("t5-base")
    model = T5ForConditionalGeneration.from_pretrained("t5-base")
    model, tokenizer = train_model("./graph_summary_dataset_all.json", model, tokenizer)

    json_data = load_json_data("/uploads/PMC56898.json")
    summary_from_t5_graph = generate_summary_t5_with_graphs(json_data, tokenizer, model)
    print(summary_from_t5_graph)

    summary_from_t5_without_graph = generate_summary_t5_without_graphs(json_data, model_without_graph, tokenizer_without_graph)
    print(summary_from_t5_without_graph)
