import torch
from models.graph_model import GraphCNN, GraphAttentionCNN
from models.graph_model import generate_summary
import re

torch.serialization.add_safe_globals([GraphCNN])
torch.serialization.add_safe_globals([GraphAttentionCNN])


def generate_summary_from_best_model(json_data):
    final_summary = generate_summary("models/saved_models/model_full_gcn.pt",json_data)

    joined_text = " ".join(dict.fromkeys(final_summary))  # remove duplicates, preserve order

    sentences = re.split(r'(?<=[.!?]) +', joined_text)
    cleaned_sentences = [s.strip().capitalize() for s in sentences if s.strip()]

    paragraph = " ".join(cleaned_sentences)

    return paragraph
