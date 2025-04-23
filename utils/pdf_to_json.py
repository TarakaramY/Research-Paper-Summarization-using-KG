import pdfplumber
import os
import re
import json

def parse_pdf_to_json(pdf_path):
    full_text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            full_text += page.extract_text() or ""

    print("Full text: {}".format(full_text))
    # print(full_text)

    article_id = os.path.splitext(os.path.basename(pdf_path))[0]
    lines = full_text.splitlines()

    complete_text = {}
    abstract_text = ""
    buffer = []
    current_section = None

    def is_heading(line):
        line = line.strip()
        if not line or len(line.split()) > 10:
            return False

        known_sections = {
            "introduction", "background", "related work",
            "methods", "methodology", "approach", "model", "experiments",
            "results", "evaluation", "analysis", "discussion",
            "conclusion", "future work", "acknowledgments"
        }

        if re.match(r"^\d+(\.\d+)?\s+[A-Z][a-z].+$", line):
            return True

        if line.lower() in known_sections:
            return True

        return False

    def flush():
        nonlocal buffer, current_section
        if current_section and buffer:
            complete_text[current_section] = ' '.join(buffer).strip()
        buffer = []

    for line in lines:
        line = line.strip()
        if is_heading(line):
            flush()
            current_section = line.title()
        elif not current_section and len(line) > 30:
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
    with open(json_file_name, 'r', encoding='utf-8') as f:
        article_json = json.load(f)

    return article_json
