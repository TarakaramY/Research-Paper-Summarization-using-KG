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
    triples = []
    for source, target, data in processor.graph.edges(data=True):
        source_name = processor.graph.nodes[source]['name']
        target_name = processor.graph.nodes[target]['name']
        relation = data['type']
        triple = f"{source_name} → {relation} → {target_name}"
        triples.append(triple)
    return "\n".join(triples)

def get_all_json_files(folder):
    all_files = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.endswith('.json'):
                all_files.append(os.path.join(root, file))
    return all_files


def flatten_complete_text(complete_text_dict):
    if isinstance(complete_text_dict, dict):
        return " ".join(complete_text_dict.values()).strip()
    return complete_text_dict.strip() if isinstance(complete_text_dict, str) else ""

def process_single_file_without_graphs(file):
    try:
        json_data = load_json_data(file)
        complete_text_dict = json_data.get("complete_text","")  # Assuming you loaded the JSON
        complete_text = flatten_complete_text(complete_text_dict)
        abstract = json_data.get("abstract_text", "").strip()

        if complete_text and abstract:
            return {
                "input_text": complete_text,
                "target_text": abstract
            }
    except Exception as e:
        print(f"⚠️ Error in file {file}: {e}")
    return None

def process_single_file_graph(file):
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
            return {
                "input_text": triples,
                "target_text": abstract
            }
    except Exception as e:
        print(f"⚠️ Error in file {file}: {e}")
    return None

def process_multiple_files(folder):
    json_files = get_all_json_files(folder)

    print(f"🗂️ Found {len(json_files)} files. Processing...")

    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:  # Adjust workers to your CPU
        for result in tqdm(executor.map(process_single_file_graph, json_files), total=len(json_files)):
            if result:
                results.append(result)

    print(f"✅ Processed {len(results)} successful examples")

    return results

def process_multiple_files_without_graphs(folder):
    json_files = get_all_json_files(folder)

    print(f"🗂️ Found {len(json_files)} files. Processing...")

    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:  # Adjust workers to your CPU
        for result in tqdm(executor.map(process_single_file_without_graphs, json_files), total=len(json_files)):
            if result:
                results.append(result)

    print(f"✅ Processed {len(results)} successful examples")

    return results

def save_as_dataset(output_path,results):
    # === Save as JSON ===
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"📁 Dataset saved to {output_path}")


def train_model(path,tokenizer,model):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # === Step 2: Convert to HuggingFace Dataset ===
    hf_dataset = Dataset.from_list(data)

    def tokenize(batch):
        model_inputs = tokenizer(batch['input_text'], padding="max_length", truncation=True, max_length=512)
        labels = tokenizer(batch['target_text'], padding="max_length", truncation=True, max_length=128)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    hf_dataset = hf_dataset.map(tokenize, batched=True)

    # === Step 4: Train/Test Split ===
    train_test = hf_dataset.train_test_split(test_size=0.1)
    train_dataset = train_test['train']
    eval_dataset = train_test['test']


    # === Step 6: Training Args ===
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

    # === Step 7: Trainer ===
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer
    )

    # === Step 8: Train! ===
    trainer.train()

    return model,tokenizer

def generate_summary_t5_with_graphs(json_data, model,tokenizer):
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
    return generate_summary_t5(tokenizer, model, input_text,device)

def generate_summary_t5(tokenizer,model,text,device):
    inputs = tokenizer(text, return_tensors="pt", max_length=512, truncation=True)

    inputs = {key: val.to(device) for key, val in inputs.items()}

    output_ids = model.generate(**inputs, max_length=128)
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    return summary


def generate_summary_t5_without_graphs(json_data, model, tokenizer):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    complete_text_dict = json_data.get("complete_text", "")
    complete_text = flatten_complete_text(complete_text_dict)

    return generate_summary_t5(tokenizer, model, complete_text, device)


def main():
    folder = "output/train_article_json_files"
    results_graphs = process_multiple_files(folder)
    save_as_dataset("./graph_summary_dataset_all.json", results_graphs)

    results_without_graphs = process_multiple_files_without_graphs(folder)
    save_as_dataset("./graph_summary_dataset_all_without_graphs.json", results_without_graphs)

    tokenizer_without_graph = T5Tokenizer.from_pretrained("t5-base")
    model_without_graph = T5ForConditionalGeneration.from_pretrained("t5-base")
    model_without_graph, tokenizer_without_graph = train_model("./graph_summary_dataset_all_without_graphs.json",
                                                               model_without_graph,tokenizer_without_graph)

    tokenizer = T5Tokenizer.from_pretrained("t5-base")
    model = T5ForConditionalGeneration.from_pretrained("t5-base")
    model,tokenizer = train_model("./graph_summary_dataset_all.json",model,tokenizer)

    #Sample summary generator
    json_data = load_json_data("/uploads/PMC56898.json")

    summary_from_t5_graph = generate_summary_t5_with_graphs(json_data,tokenizer,model)
    print(summary_from_t5_graph)

    summary_from_t5_without_graph = generate_summary_t5_without_graphs(json_data,model_without_graph,
                                                                       tokenizer_without_graph)
    print(summary_from_t5_without_graph)





