import fitz
import os
import re

def parse_pdf_to_json(pdf_path):
    doc = fitz.open(pdf_path)
    full_text = ""
    for page in doc:
        full_text += page.get_text()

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
        "abstract", "introduction", "background", "related work",
        "methods", "method", "approach", "model", "experiments",
        "results", "evaluation", "analysis", "discussion",
        "conclusion", "future work", "references", "acknowledgments"
    }
        
        if re.match(r"^\d+(\.\d+)?\s+[A-Z][a-z].+$", line):
            return True

        # Allow only clean known sections (case insensitive match)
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
