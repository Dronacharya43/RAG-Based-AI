import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity  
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

df = joblib.load('embedding.joblib')
incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0]

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
top_results = 30
max_indx = similarities.argsort()[::-1][0:top_results]
new_df = df.loc[max_indx] 

for index, item in new_df.iterrows():
    print(index, item["title"], item["id"], item["text"], item["start"], item["end"])