def generate_summary(json_data):
    abstract = json_data.get("abstract_text", "")
    if abstract:
        return f"Summary (from abstract): {abstract}"
    return "No abstract found, cannot generate summary."
