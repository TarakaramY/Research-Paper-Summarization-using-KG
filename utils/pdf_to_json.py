import os
import re
import json
import pdfplumber


def parse_pdf_to_json(pdf_path):
    # Parses a PDF file and extracts structured text into JSON format
    # Input: pdf_path (str) - path to the PDF file
    # Output: dict - contains article_id, abstract_text, and complete_text sections

    full_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"

    article_id = os.path.splitext(os.path.basename(pdf_path))[0]
    lines = full_text.splitlines()

    complete_text = {}
    abstract_text = ""
    buffer = []
    current_section = None

    def is_heading(line):
        line = line.strip()
        if not line or len(line.split()) > 12 or len(line) > 100:
            return False
        known = {
            "abstract", "introduction", "background", "related work", "methods", "methodology",
            "materials and methods", "approach", "model", "results", "experiments", "evaluation",
            "analysis", "discussion", "conclusion", "future work", "references", "acknowledgements"
        }
        return (
                re.match(r"^\d+(\.\d+)?\s+[A-Z].*", line)
                or line.strip().lower() in known
        )

    def flush():
        nonlocal buffer, current_section
        if current_section and buffer:
            complete_text[current_section] = ' '.join(buffer).strip()
        buffer = []

    for line in lines:
        line = line.strip()
        if is_heading(line):
            flush()
            current_section = re.sub(r"^\d+(\.\d+)?\s*", "", line).title()
        elif not current_section and len(line) > 40:
            abstract_text += " " + line
        elif current_section:
            buffer.append(line)

    flush()

    return {
        "article_id": article_id,
        "abstract_text": abstract_text.strip(),
        "complete_text": complete_text
    }

def load_json_data(json_file_name):
    # Loads JSON data from a file
    # Input: json_file_name (str) - path to a JSON file
    # Output: dict - parsed JSON content
    with open(json_file_name, 'r', encoding='utf-8') as f:
        article_json = json.load(f)

    return article_json
