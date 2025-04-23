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
        self.sections = {}
        self.sentences = []
        self.entities = []
        self.relations = []
        self.graph = nx.DiGraph()
        self.node_sentence_map = defaultdict(list)

    def parse_article(self, json_article):
        """Parse the article into sections"""
        # Extract sections based on the section headers
        self.sections = json_article.get("complete_text", {})
        return self.sections

    def preprocess_text(self, text):
        """Clean and preprocess the text"""
        # Remove reference markers like [13], [5, 6]
        text = re.sub(r'\[\s*\d+(?:\s*,\s*\d+)*\s*\]', ' ', text)

        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)

        # Handle special characters and abbreviations
        text = text.replace(' - ', '-')
        text = text.replace('e.g. ,', 'e.g.,')
        text = text.replace('e.g.', 'for example')
        text = text.replace('i.e.', 'that is')

        return text.strip()

    def split_into_sentences(self, text):
        """Split text into sentences using SpaCy"""
        text = self.preprocess_text(text)
        doc = nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents]
        self.sentences.extend(sentences)
        return sentences

    def process_all_sections(self):
        """Process all sections of the article"""
        all_sentences = []
        for section_title, section_content in self.sections.items():
            sentences = self.split_into_sentences(section_content)
            all_sentences.extend([(section_title, sent) for sent in sentences])

        return all_sentences

    def extract_entities(self, sentences=None):
        """Extract named entities from the text"""
        if sentences is None:
            sentences = self.sentences

        entities = []
        for sentence in sentences:
            doc = nlp(sentence)
            for ent in doc.ents:
                entity = {
                    'text': ent.text,
                    'label': ent.label_,
                    'sentence': sentence,
                    'start': ent.start_char,
                    'end': ent.end_char
                }
                entities.append(entity)

        self.entities.extend(entities)
        return entities

    def extract_biomedical_terms(self, sentences=None):
        """Extract biomedical terms using regex patterns and domain knowledge"""
        if sentences is None:
            sentences = self.sentences

        # Common biomedical terms in neurology and psychology
        neuro_terms = [
            'parkinson', 'anxiety', 'depression', 'cognitive', 'memory', 'attention',
            'executive function', 'working memory', 'visuospatial', 'dementia',
            'neuropsychiatric', 'dopamine', 'serotonin', 'noradrenaline'
        ]

        bio_entities = []
        for sentence in sentences:
            # Check for matches with our term list
            for term in neuro_terms:
                matches = re.finditer(r'\b' + term + r'\w*\b', sentence.lower())
                for match in matches:
                    entity = {
                        'text': match.group(),
                        'label': 'BIOMEDICAL_TERM',
                        'sentence': sentence,
                        'start': match.start(),
                        'end': match.end()
                    }
                    bio_entities.append(entity)

        self.entities.extend(bio_entities)
        return bio_entities

    def extract_relations(self):
        """Extract relations between entities using dependency parsing"""
        relations = []
        for sentence in self.sentences:
            doc = nlp(sentence)
            entities = [(ent.text, ent.label_, ent.start_char, ent.end_char) for ent in doc.ents]

            # If we have at least 2 entities in the sentence
            if len(entities) >= 2:
                for i, (entity1, label1, start1, end1) in enumerate(entities):
                    for entity2, label2, start2, end2 in entities[i + 1:]:
                        for token in doc:
                            if token.pos_ == "VERB" and start1 < token.idx < end2:
                                relation = {
                                    'source': entity1,
                                    'source_type': label1,
                                    'target': entity2,
                                    'target_type': label2,
                                    'relation': token.lemma_,
                                    'sentence': sentence
                                }
                                relations.append(relation)
                                break

        self.relations.extend(relations)
        return relations

    def build_knowledge_graph(self):
        """Build a knowledge graph from extracted entities and relations"""

        # Add entities as nodes
        for entity in self.entities:
            node_id = f"{entity['text']}_{entity['label']}"

            if node_id not in self.graph:
                self.graph.add_node(
                    node_id,
                    name=entity['text'],
                    type=entity['label'],
                    weight=1
                )
            else:
                # Increment weight if the entity already exists
                self.graph.nodes[node_id]['weight'] += 1

            # Map node to sentence(s)
            self.node_sentence_map[node_id].append(entity['sentence'])

        # Add relations as edges
        for relation in self.relations:
            source_id = f"{relation['source']}_{relation['source_type']}"
            target_id = f"{relation['target']}_{relation['target_type']}"

            if source_id in self.graph and target_id in self.graph:
                if self.graph.has_edge(source_id, target_id):
                    # Increment edge weight for repeated relations
                    self.graph[source_id][target_id]['weight'] += 1
                else:
                    self.graph.add_edge(
                        source_id,
                        target_id,
                        type=relation['relation'],
                        sentence=relation['sentence'],
                        weight=1
                    )

        return self.graph

    def compute_entity_embeddings(self):
        """Compute embeddings for entities using SciBERT"""
        embeddings = {}

        for entity in self.entities:
            # Get the entity text
            text = entity['text']

            # Tokenize and get embedding
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            with torch.no_grad():
                outputs = model(**inputs)

            # Use the [CLS] token embedding (first token) as the entity embedding
            embedding = outputs.last_hidden_state[:, 0, :].numpy()
            embeddings[f"{text}_{entity['label']}"] = embedding

        return embeddings

    def compute_sentence_embeddings(self):
        """Compute embeddings for sentences"""
        embeddings = {}

        for sentence in self.sentences:
            embedding = sentence_model.encode(sentence, show_progress_bar=False)
            embeddings[sentence] = embedding

        return embeddings

    def label_sentences_from_abstract(self, abstract_text, top_k=15):
        abstract_embedding = sentence_model.encode(abstract_text, show_progress_bar=False)
        sentence_embeddings = self.compute_sentence_embeddings()

        # Compute similarity scores
        scored = []
        for sentence, embedding in sentence_embeddings.items():
            sim = cosine_similarity([abstract_embedding], [embedding])[0][0]
            scored.append((sentence, sim))

        # Sort and select top-k
        scored.sort(key=lambda x: x[1], reverse=True)
        summary_sentences = set([sent for sent, _ in scored[:top_k]])

        return summary_sentences

    def find_key_sentences(self, top_n=5):
        """Find key sentences based on entity centrality"""
        if not self.graph:
            self.build_knowledge_graph()

        # Calculate node centrality
        centrality = nx.pagerank(self.graph)

        # Score sentences based on the centrality of entities they contain
        sentence_scores = {}
        for sentence in self.sentences:
            score = 0
            # Find entities in this sentence
            for entity in self.entities:
                if entity['sentence'] == sentence:
                    node_id = f"{entity['text']}_{entity['label']}"
                    if node_id in centrality:
                        score += centrality[node_id]

            sentence_scores[sentence] = score

        # Sort sentences by score and return top N
        top_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
        return [sent for sent, score in top_sentences]

    def prepare_graph_cnn_data(self, summary_sentences=None):
        """Prepare data for Graph CNN"""
        # 1. Create node features
        node_features = []
        node_mapping = {}  # Map node IDs to indices

        for i, node in enumerate(self.graph.nodes()):
            node_mapping[node] = i
            # Node features include type encoding and weight
            node_type = self.graph.nodes[node]['type']
            node_weight = self.graph.nodes[node]['weight']

            # One-hot encode the node type (simplified version)
            type_encoding = [0] * 5  # Assuming 5 possible entity types
            type_idx = hash(node_type) % 5  # Simple hash function to map type to index
            type_encoding[type_idx] = 1

            # Combine features
            features = type_encoding + [node_weight]
            node_features.append(features)

        # 2. Create adjacency matrix
        num_nodes = len(node_mapping)
        adj_matrix = np.zeros((num_nodes, num_nodes))

        for edge in self.graph.edges(data=True):
            source, target, data = edge
            source_idx = node_mapping[source]
            target_idx = node_mapping[target]
            adj_matrix[source_idx, target_idx] = data.get('weight', 1)

        # 3. Create node-level labels based on summary sentences
        node_labels = np.zeros(num_nodes)

        for node, idx in node_mapping.items():
            sentences = self.node_sentence_map.get(node, [])
            if not isinstance(sentences, list):
                sentences = [sentences]  # Fallback if it's a single string

            if summary_sentences and any(sent in summary_sentences for sent in sentences):
                node_labels[idx] = 1  # Summary-worthy
            else:
                node_labels[idx] = 0

        return {
            'node_features': np.array(node_features),
            'adj_matrix': adj_matrix,
            'node_labels': node_labels,
            'node_mapping': node_mapping
        }


def process_file_worker(file_path, class_instance):
    """Worker function for parallel processing"""
    return class_instance.process_single_file(file_path)


class PubMedDatasetBuilder:
    def __init__(self, input_dir, output_dir, n_workers=4, batch_size=10):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.n_workers = n_workers
        self.batch_size = batch_size

        # Create output directories
        os.makedirs(self.output_dir, exist_ok=True)

        # Store combined data
        self.all_graphs = []

    def get_all_json_files(self):
        all_files = []
        for root, _, files in os.walk(self.input_dir):
            for file in files:
                if file.endswith('.json'):
                    all_files.append(os.path.join(root, file))
        return all_files

    def process_single_file(self, file_path):
        """Process a single file and extract graph data"""
        try:
            processor = PubMedProcessor()

            # Load and parse the article
            json_article = load_json_data(file_path)
            sections = processor.parse_article(json_article)

            # Extract abstract
            abstract_text = json_article.get("abstract_text", "")
            if not abstract_text.strip():
                return None

            # Process all sections
            sentences = processor.process_all_sections()
            if len(processor.sentences) == 0:
                return None

            # Extract entities
            entities = processor.extract_entities()
            biomedical_entities = processor.extract_biomedical_terms()
            if len(processor.entities) == 0:
                return None

            # Extract relations
            relations = processor.extract_relations()

            # Build knowledge graph
            graph = processor.build_knowledge_graph()
            if len(graph.nodes()) == 0:
                return None

            # Label summary-worthy sentences using abstract similarity
            summary_sentences = processor.label_sentences_from_abstract(abstract_text)

            # Prepare data for Graph CNN
            graph_cnn_data = processor.prepare_graph_cnn_data(summary_sentences=summary_sentences)

            return graph_cnn_data

        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            return None

    def process_files_sequential(self):
        all_files = self.get_all_json_files()
        print(f"Found {len(all_files)} JSON files")

        # Limit to batch_size for demonstration
        files_to_process = all_files[:min(len(all_files), self.batch_size * self.n_workers)]
        print(f"Processing {len(files_to_process)} files")

        graph_data_list = []

        for file_path in tqdm(files_to_process):
            graph_data = self.process_single_file(file_path)
            if graph_data is not None:
                graph_data_list.append(graph_data)

        print(f"Successfully processed {len(graph_data_list)} files")
        return graph_data_list

    def process_files_parallel(self):
        all_files = self.get_all_json_files()
        print(f"Found {len(all_files)} JSON files")

        graph_data_list = []

        # Bind self to the worker using partial
        worker_func = partial(process_file_worker, class_instance=self)

        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            results = list(tqdm(
                executor.map(worker_func, all_files[0:10000]),
                total=10000
            ))

        for result in results:
            if result is not None:
                graph_data_list.append(result)

        print(f"Successfully processed {len(graph_data_list)} files")
        return graph_data_list

    def combine_graph_data(self, graph_data_list):
        """Combine multiple graph data into a single dataset"""
        combined_graphs = []

        for graph_data in graph_data_list:
            features = graph_data['node_features']
            labels = graph_data['node_labels']
            adj_matrix = graph_data['adj_matrix']

            # Convert adjacency matrix to edge_index for PyTorch Geometric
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

                # Create a PyTorch Geometric Data object
                graph = Data(
                    x=torch.FloatTensor(features),
                    edge_index=edges,
                    edge_attr=attrs,
                    y=torch.FloatTensor(labels).unsqueeze(1)
                )

                combined_graphs.append(graph)

        print(f"Combined dataset: {len(combined_graphs)} graphs")
        return combined_graphs

    def add_graph_mask(self, graph, mask_type):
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
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-10

        train_temp, test = train_test_split(combined_graphs, test_size=test_ratio, random_state=42)
        relative_val_ratio = val_ratio / (train_ratio + val_ratio)
        train, val = train_test_split(train_temp, test_size=relative_val_ratio, random_state=42)

        # Add appropriate masks to each graph
        train = [self.add_graph_mask(g, 'train') for g in train]
        val = [self.add_graph_mask(g, 'val') for g in val]
        test = [self.add_graph_mask(g, 'test') for g in test]

        print(f"Dataset split: {len(train)} train, {len(val)} validation, {len(test)} test")
        return train, val, test

    def build_dataset(self, use_parallel=True):
        """Build and split the dataset"""
        if use_parallel and self.n_workers > 1:
            graph_data_list = self.process_files_parallel()
        else:
            graph_data_list = self.process_files_sequential()

        combined_graphs = self.combine_graph_data(graph_data_list)
        train_data, val_data, test_data = self.split_dataset(combined_graphs)

        # Save the dataset splits
        dataset = {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }

        with open(os.path.join(self.output_dir, 'graph_dataset.pkl'), 'wb') as f:
            pickle.dump(dataset, f)

        return dataset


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

def load_json_data(json_file_name):
    with open(json_file_name, 'r', encoding='utf-8') as f:
        article_json = json.load(f)

    return article_json

def main():
    input_dir = "/output/train_article_json_files"
    output_dir = "datasets"
    builder = PubMedDatasetBuilder(input_dir, output_dir, n_workers=16)

    builder.build_dataset(use_parallel=True)