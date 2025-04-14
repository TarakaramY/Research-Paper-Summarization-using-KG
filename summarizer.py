from utils.pubmedprocesser import PubMedProcessor
import torch
from torch_geometric.data import Data
from models.model import GraphCNN, GraphAttentionCNN

torch.serialization.add_safe_globals([GraphCNN])
torch.serialization.add_safe_globals([GraphAttentionCNN])



def convert_to_data(graph_data):
    features = graph_data['node_features']
    labels = graph_data['node_labels']
    adj_matrix = graph_data['adj_matrix']

    edge_index = []
    edge_attr = []

    for i in range(adj_matrix.shape[0]):
        for j in range(adj_matrix.shape[1]):
            if adj_matrix[i, j] > 0:
                edge_index.append([i, j])
                edge_attr.append([adj_matrix[i, j]])

    if len(edge_index) == 0:
        return None

    data = Data(
        x=torch.FloatTensor(features),
        edge_index=torch.LongTensor(edge_index).t(),
        edge_attr=torch.FloatTensor(edge_attr),
        y=torch.FloatTensor(labels).unsqueeze(1)
    )
    return data


def generate_summary(json_data):
    abstract = json_data.get("abstract_text", "")
    print(json_data)
    processor = PubMedProcessor()
    processor.parse_article(json_data)
    processor.process_all_sections()
    processor.extract_entities()
    processor.extract_biomedical_terms()
    processor.extract_relations()
    processor.build_knowledge_graph()

    graph_cnn_data = processor.prepare_graph_cnn_data()

    model_core = torch.load("model_full.pt", weights_only=False)
    device = next(model_core.parameters()).device
    graph_data = convert_to_data(graph_cnn_data).to(device)
    model_core.eval()

    with torch.no_grad():
        output = model_core(graph_data.x, graph_data.edge_index, graph_data.edge_attr)
        scores = output.squeeze()  # Assuming binary classification
        topk = torch.topk(scores, k=20)  # You can adjust k
        top_indices = topk.indices.cpu().tolist()

    reverse_mapping = {v: k for k, v in graph_cnn_data['node_mapping'].items()}
    node_ids = [reverse_mapping[idx] for idx in top_indices]

    summary_sentences = []

    for node_id in node_ids:
        entity_text, label = node_id.rsplit("_", 1)
        for ent in processor.entities:
            if ent['text'] == entity_text and ent['label'] == label:
                summary_sentences.append(ent['sentence'])
                break

    seen = set()
    final_summary = []
    for s in summary_sentences:
        if s not in seen:
            final_summary.append(s)
            seen.add(s)

    sentence = "\n".join(final_summary)

    if sentence:
        return f"Summary (from abstract): {sentence}"
    return "No abstract found, cannot generate summary."
