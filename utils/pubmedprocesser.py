import re
import spacy
from functools import partial
import json
import pickle
import os
import torch
import numpy as np
import networkx as nx

from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data, Batch
from collections import defaultdict

nlp = spacy.load("en_core_sci_md")
tokenizer = AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased')
model = AutoModel.from_pretrained('allenai/scibert_scivocab_uncased')
sentence_model = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')


class PubMedProcessor:
    def __init__(self):
        # Initializes processor state for one article
        self.sections = {}
        self.sentences = []
        self.entities = []
        self.relations = []
        self.graph = nx.DiGraph()
        self.node_sentence_map = defaultdict(list)

    def parse_article(self, json_article):
        # Parses sections from loaded JSON article
        # Input: json_article (dict)
        # Output: dict of sections
        self.sections = json_article.get("complete_text", {})
        return self.sections

    def preprocess_text(self, text):
        # Cleans and normalizes text
        # Input: raw text (str)
        # Output: preprocessed text (str)
        text = re.sub(r'\[\s*\d+(?:\s*,\s*\d+)*\s*\]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = text.replace(' - ', '-').replace('e.g. ,', 'e.g.,')
        text = text.replace('e.g.', 'for example').replace('i.e.', 'that is')
        return text.strip()

    def split_into_sentences(self, text):
        # Splits text into sentences using SpaCy
        # Input: text (str)
        # Output: list of sentences (list[str])
        text = self.preprocess_text(text)
        doc = nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents]
        self.sentences.extend(sentences)
        return sentences

    def process_all_sections(self):
        # Processes all sections into labeled sentences
        # Input: None
        # Output: list of (section, sentence) tuples
        all_sentences = []
        for section_title, section_content in self.sections.items():
            sentences = self.split_into_sentences(section_content)
            all_sentences.extend([(section_title, sent) for sent in sentences])
        return all_sentences

    def extract_entities(self, sentences=None):
        # Extracts named entities using SpaCy
        # Input: list of sentences (optional)
        # Output: list of entity dicts
        if sentences is None:
            sentences = self.sentences

        entities = []
        for sentence in sentences:
            doc = nlp(sentence)
            for ent in doc.ents:
                entities.append({
                    'text': ent.text,
                    'label': ent.label_,
                    'sentence': sentence,
                    'start': ent.start_char,
                    'end': ent.end_char
                })
        self.entities.extend(entities)
        return entities

    def extract_biomedical_terms(self, sentences=None):
        # Extracts biomedical terms using pattern matching
        # Input: list of sentences (optional)
        # Output: list of term dicts
        if sentences is None:
            sentences = self.sentences

        neuro_terms = [
            'parkinson', 'anxiety', 'depression', 'cognitive', 'memory', 'attention',
            'executive function', 'working memory', 'visuospatial', 'dementia',
            'neuropsychiatric', 'dopamine', 'serotonin', 'noradrenaline'
        ]

        bio_entities = []
        for sentence in sentences:
            for term in neuro_terms:
                matches = re.finditer(r'\b' + term + r'\w*\b', sentence.lower())
                for match in matches:
                    bio_entities.append({
                        'text': match.group(),
                        'label': 'BIOMEDICAL_TERM',
                        'sentence': sentence,
                        'start': match.start(),
                        'end': match.end()
                    })

        self.entities.extend(bio_entities)
        return bio_entities

    def extract_relations(self):
        # Extracts relations between entities using SpaCy dependency parsing
        # Input: None
        # Output: list of relation dicts
        relations = []
        for sentence in self.sentences:
            doc = nlp(sentence)
            entities = [(ent.text, ent.label_, ent.start_char, ent.end_char) for ent in doc.ents]
            if len(entities) >= 2:
                for i, (e1, l1, s1, e1_end) in enumerate(entities):
                    for e2, l2, s2, e2_end in entities[i + 1:]:
                        for token in doc:
                            if token.pos_ == "VERB" and s1 < token.idx < e2_end:
                                relations.append({
                                    'source': e1,
                                    'source_type': l1,
                                    'target': e2,
                                    'target_type': l2,
                                    'relation': token.lemma_,
                                    'sentence': sentence
                                })
                                break
        self.relations.extend(relations)
        return relations

    def build_knowledge_graph(self):
        # Builds a directed graph from entities and relations
        # Input: None
        # Output: NetworkX DiGraph
        for entity in self.entities:
            node_id = f"{entity['text']}_{entity['label']}"
            if node_id not in self.graph:
                self.graph.add_node(node_id, name=entity['text'], type=entity['label'], weight=1)
            else:
                self.graph.nodes[node_id]['weight'] += 1
            self.node_sentence_map[node_id].append(entity['sentence'])

        for relation in self.relations:
            source_id = f"{relation['source']}_{relation['source_type']}"
            target_id = f"{relation['target']}_{relation['target_type']}"
            if source_id in self.graph and target_id in self.graph:
                if self.graph.has_edge(source_id, target_id):
                    self.graph[source_id][target_id]['weight'] += 1
                else:
                    self.graph.add_edge(source_id, target_id, type=relation['relation'], sentence=relation['sentence'], weight=1)
        return self.graph

    def compute_entity_embeddings(self):
        # Computes embeddings for each entity using SciBERT
        # Input: None
        # Output: dict of entity_id to embedding
        embeddings = {}
        for entity in self.entities:
            text = entity['text']
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            with torch.no_grad():
                outputs = model(**inputs)
            embedding = outputs.last_hidden_state[:, 0, :].numpy()
            embeddings[f"{text}_{entity['label']}"] = embedding
        return embeddings

    def compute_sentence_embeddings(self):
        # Computes sentence embeddings using SentenceTransformer
        # Input: None
        # Output: dict of sentence to embedding
        embeddings = {}
        for sentence in self.sentences:
            embeddings[sentence] = sentence_model.encode(sentence, show_progress_bar=False)
        return embeddings

    def label_sentences_from_abstract(self, abstract_text, top_k=15):
        # Labels top-k sentences most similar to abstract
        # Input: abstract_text (str), top_k (int)
        # Output: set of summary-worthy sentences
        abstract_embedding = sentence_model.encode(abstract_text, show_progress_bar=False)
        sentence_embeddings = self.compute_sentence_embeddings()
        scored = [(s, cosine_similarity([abstract_embedding], [e])[0][0]) for s, e in sentence_embeddings.items()]
        scored.sort(key=lambda x: x[1], reverse=True)
        return set([s for s, _ in scored[:top_k]])

    def find_key_sentences(self, top_n=5):
        # Finds top-n sentences with highest centrality
        # Input: top_n (int)
        # Output: list of top-ranked sentences
        if not self.graph:
            self.build_knowledge_graph()
        centrality = nx.pagerank(self.graph)
        sentence_scores = {}
        for sentence in self.sentences:
            score = sum(centrality.get(f"{e['text']}_{e['label']}", 0) for e in self.entities if e['sentence'] == sentence)
            sentence_scores[sentence] = score
        top_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [s for s, _ in top_sentences]

    def prepare_graph_cnn_data(self, summary_sentences=None):
        # Prepares graph data format for GCN training
        # Input: summary_sentences (optional set of str)
        # Output: dict with features, adj matrix, labels, mapping
        node_features, node_mapping = [], {}
        for i, node in enumerate(self.graph.nodes()):
            node_mapping[node] = i
            node_type = self.graph.nodes[node]['type']
            node_weight = self.graph.nodes[node]['weight']
            type_encoding = [0] * 5
            type_encoding[hash(node_type) % 5] = 1
            node_features.append(type_encoding + [node_weight])

        num_nodes = len(node_mapping)
        adj_matrix = np.zeros((num_nodes, num_nodes))
        for s, t, d in self.graph.edges(data=True):
            adj_matrix[node_mapping[s], node_mapping[t]] = d.get('weight', 1)

        node_labels = np.zeros(num_nodes)
        for node, idx in node_mapping.items():
            sentences = self.node_sentence_map.get(node, [])
            if not isinstance(sentences, list):
                sentences = [sentences]
            node_labels[idx] = 1 if summary_sentences and any(s in summary_sentences for s in sentences) else 0

        return {
            'node_features': np.array(node_features),
            'adj_matrix': adj_matrix,
            'node_labels': node_labels,
            'node_mapping': node_mapping
        }


def process_file_worker(file_path, class_instance):
    # Helper to process one file in parallel
    # Input: file_path (str), class_instance (PubMedDatasetBuilder)
    # Output: graph data dict or None
    return class_instance.process_single_file(file_path)


class PubMedDatasetBuilder:
    def __init__(self, input_dir, output_dir, n_workers=4, batch_size=10):
        # Initializes dataset builder with directory paths and batch settings
        # Input: input_dir (str), output_dir (str), n_workers (int), batch_size (int)
        # Output: None
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.n_workers = n_workers
        self.batch_size = batch_size
        os.makedirs(self.output_dir, exist_ok=True)
        self.all_graphs = []

    def get_all_json_files(self):
        # Retrieves all .json files from input directory
        # Input: None
        # Output: list of file paths
        all_files = []
        for root, _, files in os.walk(self.input_dir):
            for file in files:
                if file.endswith('.json'):
                    all_files.append(os.path.join(root, file))
        return all_files

    def process_single_file(self, file_path):
        # Processes one JSON article and returns graph data
        # Input: file_path (str)
        # Output: graph data dict or None
        try:
            processor = PubMedProcessor()
            json_article = load_json_data(file_path)
            processor.parse_article(json_article)
            abstract_text = json_article.get("abstract_text", "")
            if not abstract_text.strip():
                return None

            processor.process_all_sections()
            processor.extract_entities()
            processor.extract_biomedical_terms()
            if len(processor.entities) == 0:
                return None

            processor.extract_relations()
            graph = processor.build_knowledge_graph()
            if len(graph.nodes()) == 0:
                return None

            summary_sentences = processor.label_sentences_from_abstract(abstract_text)
            return processor.prepare_graph_cnn_data(summary_sentences)

        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            return None

    def process_files_sequential(self):
        # Processes files one-by-one (non-parallel)
        # Input: None
        # Output: list of processed graph data
        all_files = self.get_all_json_files()
        files_to_process = all_files[:min(len(all_files), self.batch_size * self.n_workers)]
        graph_data_list = []
        for file_path in tqdm(files_to_process):
            graph_data = self.process_single_file(file_path)
            if graph_data is not None:
                graph_data_list.append(graph_data)
        return graph_data_list

    def process_files_parallel(self):
        # Processes files in parallel using threads
        # Input: None
        # Output: list of processed graph data
        all_files = self.get_all_json_files()
        graph_data_list = []
        worker_func = partial(process_file_worker, class_instance=self)

        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            results = list(tqdm(executor.map(worker_func, all_files[0:10000]), total=10000))

        for result in results:
            if result is not None:
                graph_data_list.append(result)

        return graph_data_list

    def combine_graph_data(self, graph_data_list):
        # Combines individual graph dicts into PyG Data objects
        # Input: list of graph dicts
        # Output: list of torch_geometric Data objects
        combined_graphs = []
        for graph_data in graph_data_list:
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

            if len(edge_index) > 0:
                edges = torch.LongTensor(edge_index).t()
                attrs = torch.FloatTensor(edge_attr)
                graph = Data(
                    x=torch.FloatTensor(features),
                    edge_index=edges,
                    edge_attr=attrs,
                    y=torch.FloatTensor(labels).unsqueeze(1)
                )
                combined_graphs.append(graph)
        return combined_graphs

    def add_graph_mask(self, graph, mask_type):
        # Adds train/val/test masks to a graph
        # Input: graph (Data), mask_type (str)
        # Output: Data with mask
        num_nodes = graph.num_nodes
        graph.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        graph.val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        graph.test_mask = torch.zeros(num_nodes, dtype=torch.bool)

        if mask_type == 'train':
            graph.train_mask[:] = True
        elif mask_type == 'val':
            graph.val_mask[:] = True
        elif mask_type == 'test':
            graph.test_mask[:] = True

        return graph

    def split_dataset(self, combined_graphs, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
        # Splits graphs into train/val/test sets
        # Input: list of graphs, ratios (float)
        # Output: (train, val, test) lists of Data objects
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-10
        train_temp, test = train_test_split(combined_graphs, test_size=test_ratio, random_state=42)
        relative_val_ratio = val_ratio / (train_ratio + val_ratio)
        train, val = train_test_split(train_temp, test_size=relative_val_ratio, random_state=42)
        train = [self.add_graph_mask(g, 'train') for g in train]
        val = [self.add_graph_mask(g, 'val') for g in val]
        test = [self.add_graph_mask(g, 'test') for g in test]
        return train, val, test

    def build_dataset(self, use_parallel=True):
        # Processes all files and builds final dataset split
        # Input: use_parallel (bool)
        # Output: dict with train/val/test splits
        if use_parallel and self.n_workers > 1:
            graph_data_list = self.process_files_parallel()
        else:
            graph_data_list = self.process_files_sequential()

        combined_graphs = self.combine_graph_data(graph_data_list)
        train_data, val_data, test_data = self.split_dataset(combined_graphs)

        dataset = {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }

        with open(os.path.join(self.output_dir, 'graph_dataset.pkl'), 'wb') as f:
            pickle.dump(dataset, f)

        return dataset


def convert_to_data(graph_data):
    # Converts raw graph dict into torch_geometric Data object
    # Input: graph_data (dict)
    # Output: Data or None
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

def load_json_data(json_file_name):
    # Loads a JSON file from disk
    # Input: json_file_name (str)
    # Output: dict of JSON content
    with open(json_file_name, 'r', encoding='utf-8') as f:
        article_json = json.load(f)
    return article_json

def main():
    # Main entry to build the dataset
    # Input: None
    # Output: None (saves dataset to file)
    input_dir = "data/output/train_article_json_files"
    output_dir = "data"
    builder = PubMedDatasetBuilder(input_dir, output_dir, n_workers=16)
    builder.build_dataset(use_parallel=True)
