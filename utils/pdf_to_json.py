import fitz  # PyMuPDF
import re
import os

def parse_pdf_to_json(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()

    # Use filename as article_id
    article_id = os.path.splitext(os.path.basename(pdf_path))[0]

    # Extract abstract
    abstract_match = re.search(r"(?i)(abstract|summary)\s*[:\-]?\s*(.+?)(?=\n[A-Z][a-zA-Z ]{2,}:|\n\n)", full_text, re.DOTALL)
    abstract_text = abstract_match.group(2).strip() if abstract_match else ""

    # Split by sections using heuristics
    sections = re.findall(r"\n([A-Z][A-Za-z\s]{2,40})\n", full_text)
    section_splits = re.split(r"\n[A-Z][A-Za-z\s]{2,40}\n", full_text)[1:]

    complete_text = {}
    for title, content in zip(sections, section_splits):
        clean_title = title.strip()
        clean_content = content.strip().replace('\n', ' ')
        complete_text[clean_title] = clean_content

    json_data = {
        "article_id": article_id,
        "abstract_text": abstract_text,
        "complete_text": complete_text
    }
    return json_data
