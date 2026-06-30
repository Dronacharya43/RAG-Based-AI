import requests
import os
import json
import pandas as pd
import joblib

def create_embedding(text_list):
    if not text_list:
        return []

    r = requests.post("http://localhost:11434/api/embed", json={"model": "bge-m3", "input": text_list})
    response_data = r.json()
    
    # If the request was successful
    if "embeddings" in response_data:
        return response_data["embeddings"]
    
    # If the API returned a specific error (e.g., model not found)
    elif "error" in response_data:
        raise ValueError(f"Ollama API Error: {response_data['error']}")
        
    # Fallback for other unexpected responses
    else:
        raise KeyError(f"Unexpected response from Ollama: {response_data}")


jsons = os.listdir("jsons")
my_dicts = []
chunk_id = 0
BATCH_SIZE = 100

for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
    print(f"Creating Embeddings for {json_file}")
    
    texts = [c['text'] for c in content['chunks']]
    all_embeddings = []
    
    # Process texts in smaller batches
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        print(f"  -> Processing batch {i} to {i + len(batch)} of {len(texts)}...")
        batch_embeddings = create_embedding(batch)
        all_embeddings.extend(batch_embeddings)
    
    # Assign the embeddings back to the chunks
    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = all_embeddings[i]
        chunk_id += 1
        my_dicts.append(chunk)

print(f"Successfully processed {len(my_dicts)} total chunks.")
# print(my_dict)

df = pd.DataFrame.from_records(my_dicts)
joblib.dump(df, 'embedding.joblib')


"""
This script generates text embeddings for the transcribed JSON data using the 
Ollama bge-m3 model. To prevent system crashes from high memory load, the text 
is processed in smaller batches (100 chunks at a time) rather than all at once. 
The generated embeddings are then combined with their respective metadata, converted 
into a Pandas DataFrame to act as a database, and saved locally as 'embedding.joblib'.
"""