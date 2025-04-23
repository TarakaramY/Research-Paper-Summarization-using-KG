
# 🔬 Knowledge Graph-Based Research Paper Summarization using PubMed Data

This project presents a hybrid approach for summarizing biomedical research papers using structured knowledge representations (Knowledge Graphs) and neural models (GCNs, GATs, and T5).

---

## 📁 Project Structure

```
├── app.py                   # Flask web application 
├── summarizer.py            # Summarization logic (T5, GCN, etc.) 
├── model_full.pt            # Trained model weights (PyTorch) 
├── References.bib           # BibTeX citations 
├── README.md                # Project documentation 
├── requirements.txt         # Python dependencies 
├── preprocess.ipynb         # Data preprocessing notebook 
├── PMC31919.json            # Sample processed article 
├── uploads/                 # Uploaded PDFs and extracted JSONs 
│ ├── <paper>.pdf            # Original paper 
│ └── <paper>.json           # Corresponding structured data 
├── models/ 
│ └── model.py               # Core model utilities 
├── static/ 
│ └── style.css              # Styling for the web app 
├── templates/ 
│ └── index.html             # HTML template for the frontend 
├── utils/ 
│ ├── pdf_to_json.py         # PDF parsing to structured JSON 
│ └── pubmedprocesser.py     # PubMed-specific text processing
```

---

## 🚀 Features

- **Biomedical NER** using SpaCy/SciSpacy to extract entities (drugs, diseases, genes).
- **Knowledge Graph Construction** per article using extracted entity relations.
- **Summarization Models:**
  - Fine-tuned **T5** transformer (with/without graph input).
  - **Graph Convolutional Network (GCN)** and **Graph Attention Network (GAT)** for node-level relevance.
- **Flask Web App** for uploading articles and generating summaries.
- **Graph-based Paper Recommendation** using entity-level graph similarity.

---

## 🧠 Models Used

- [T5-base](https://huggingface.co/t5-base)
- Graph Convolutional Network (GCN)
- Graph Attention Network (GAT)
- SpaCy + SciSpacy for entity extraction

---

## 📦 Installation

```bash
git clone https://github.com/TarakaramY/Research-Paper-Summarization-using-KG
cd Research-Paper-Summarization-using-KG
pip install -r requirements.txt
```

---

## ⚙️ Usage

### Run End-to-End Pipeline
```bash
python main.py --input data/sample_article.txt
```

### Launch Web App
```bash
cd app
python app.py
```
Then visit: `http://localhost:5000`

---

## 📊 Evaluation

Metrics used:
- Accuracy, Precision, Recall, F1 Score
- BLEU Score (linguistic quality)
- Perplexity (model fluency)

---

## 📚 Dataset

- Source: [PubMed Central Open Access Subset](https://www.ncbi.nlm.nih.gov/pmc/tools/openftlist/)
- Used: ~7,000 articles (subset of 119,994) due to compute constraints

---

## 👥 Contributors

- **Tarakaram Yadalla** – KG construction, GCN/GAT implementation  
- **Hitesh Yarlagadda** – NER pipeline, T5 fine-tuning, summarization interface

---

## 📄 License

This project is for academic/research purposes. Check individual models' licenses before production use.

---

## 📎 References

See [`References.bib`](./References.bib) for all citations used in this project.
