
# 🔬 Knowledge Graph-Based Research Paper Summarization using PubMed Data

This project presents a hybrid approach for summarizing biomedical research papers using structured knowledge representations (Knowledge Graphs) and neural models (GCNs, GATs, and T5).

---

## 📁 Project Structure

```
├── data/                             # Data folder
├── demo.py                          # Flask web demo app
├── models/                          # Model training scripts
│   ├── fine_tune_t5_model.py
│   ├── graph_model.py
│   ├── saved_models/                # Saved trained models
│   └── test/                        # Model evaluation scripts
│       ├── gcn_model_test.py
│       ├── t5_model_test.py
│       └── test_utils.py
├── References.bib                   # Citations
├── requirements.txt                 # Python dependencies
├── static/                          # Web app static files
│   └── style.css
├── summarizer.py                    # Summarization logic
├── templates/                       # Flask HTML templates
│   └── index.html
├── tests/                           # Unit test scripts
├── uploads/                         # Uploaded JSON files
├── utils/                           # Utility scripts
│   ├── pdf_to_json.py
│   └── pubmedprocesser.py
```

---

## 🚀 Features

- **Biomedical NER** using SciSpacy to extract entities (drugs, diseases, genes).
- **Knowledge Graph Construction** for entity relationships.
- **Summarization Models:**
  - Fine-tuned **T5** transformer (with/without knowledge graph input).
  - **Graph Convolutional Network (GCN)** and **Graph Attention Network (GAT)**.
- **Web App Demo** using Flask for generating summaries.

---

## 🧠 Models Used

- [T5-base](https://huggingface.co/t5-base)
- Graph Convolutional Network (GCN)
- Graph Attention Network (GAT)
- SciSpacy for biomedical entity extraction

---

## 📦 Installation

```bash
git clone https://github.com/TarakaramY/Research-Paper-Summarization-using-KG.git
cd Research-Paper-Summarization-using-KG
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## ⚙️ Dataset Preparation and Model Training

### Step 1: Download Dataset

Download the dataset from:
[Dataset Download Link](https://drive.google.com/file/d/1lvsqvsFi3W-pE1SqNZI0s8NR9rC1tsja/view?usp=sharing)

### Step 2: Convert Text Files to JSON

```bash
python utils/convert_txt_to_json.py
```

### Step 3: Generate Knowledge Graph Dataset

```bash
python utils/pubmedprocesser.py
```

### Step 4: Train Graph Models (GCN/GAT)

```bash
python models/graph_model.py
```

### Step 5: Fine-tune T5 Summarization Models

```bash
python models/fine_tune_t5_model.py
```

### Step 6: Evaluate Models

Graph model evaluation:
```bash
python models/test/gcn_model_test.py
```
T5 model evaluation:
```bash
python models/test/t5_model_test.py
```

---

## 💻 Running the Web Demo

```bash
python demo.py
```
Then visit: `http://127.0.0.1:5000`

Upload a pre-processed JSON file (see example structure in report) to generate the summary.

---

## 📥 Large Files Download

Some pre-trained models and graph datasets need to be downloaded:
[Model & Graph Dataset Folder](https://drive.google.com/drive/folders/10P9UjkXav6XXPY8rNt2BLrHZFjv0xC4l?usp=sharing)

- Place `graph_dataset.pkl` in `data/`
- Place fine-tuned T5 models in `models/saved_models/`

---

## 📊 Evaluation Metrics

- Accuracy, Precision, Recall, F1 Score
- BLEU Score (linguistic quality)
- Perplexity (model fluency)

---

## 👥 Contributors

- **Tarakaram Yadalla** – KG construction, GCN/GAT implementation
- **Hitesh Yarlagadda** – NER pipeline, T5 fine-tuning, summarization interface

---

## 📄 License

This project is for academic/research purposes. Check individual model licenses before production use.

---

## 📎 References

See [`References.bib`](./References.bib) for all citations used.
