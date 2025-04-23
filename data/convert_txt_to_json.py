import json
import os

def get_json_objects(txt_file):
    json_objects = []
    with open(txt_file, "r", encoding="utf-8") as file:
        for line in file:
            try:
                json_objects.append(json.loads(line.strip()))
            except json.JSONDecodeError as e:
                print(f"Skipping invalid JSON line: {line}\nError: {e}")
    return json_objects


def save_json_objects(json_objects,output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for article in json_objects:
        article_id = article['article_id']
        article_data = {
            'article_id': article_id,
            'abstract_text': ' '.join(article['abstract_text']),
            'complete_text': {}
        }
        for section_name, section_data in zip(article['section_names'], article['sections']):
            article_data['complete_text'][section_name] = ' '.join(section_data)

        filename = f"{output_dir}/{article_id}.json"

        # Write the JSON file
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(article_data, f, indent=4, ensure_ascii=False)

    print(f"{len(json_objects)} JSON files have been created successfully in the '{output_dir}' directory.")

def main():
    json_objects_train = get_json_objects("train.txt")
    save_json_objects(json_objects_train, "data/output/train_article_json_files")

    json_objects_val = get_json_objects("val.txt")
    save_json_objects(json_objects_val, "data/output/val_article_json_files")

    json_objects_test = get_json_objects("test.txt")
    save_json_objects(json_objects_test, "data/output/test_article_json_files")

if __name__ == "__main__":
    main()