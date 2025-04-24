from flask import Flask, render_template, request, jsonify
import os
import json
import time
from utils.pdf_to_json import parse_pdf_to_json, load_json_data
from summarizer import generate_summary_from_best_model

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    # Renders the main HTML page when accessing root URL
    # Input: None (GET request)
    # Output: HTML template (index.html)
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_pdf():
    # Handles PDF upload, converts to JSON, generates a summary, and returns result
    # Input: PDF file via POST request
    # Output: JSON response with summary and filename, or error
    file = request.files['pdf']
    if file and file.filename.endswith('.pdf'):
        path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(path)

        # Parse PDF content into structured JSON
        json_data = parse_pdf_to_json(path)

        # Save the parsed JSON file
        json_name = os.path.splitext(file.filename)[0] + f"_{int(time.time())}.json"
        json_path = os.path.join(UPLOAD_FOLDER, json_name)
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=4)

        # Generate summary from the parsed JSON
        summary = generate_summary_from_best_model(json_data)
        return jsonify({'summary': summary, 'json_file': json_name})

    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    from models.graph_model import GraphCNN, GraphAttentionCNN
    # Starts the Flask app in debug mode
    app.run(debug=True)
