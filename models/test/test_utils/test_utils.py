import torch

def calculate_perplexity(tokenizer,text,model_ppl):
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    with torch.no_grad():
        outputs = model_ppl(**encodings, labels=encodings["input_ids"])
        loss = outputs.loss
    return torch.exp(loss).item()

