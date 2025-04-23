import torch
from models.graph_model import GraphCNN, GraphAttentionCNN
from models.graph_model import generate_summary

torch.serialization.add_safe_globals([GraphCNN])
torch.serialization.add_safe_globals([GraphAttentionCNN])


def generate_summary_from_best_model(json_data):
    final_summary = generate_summary("model_full_gcn.pt",json_data)
    return final_summary
