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
    
def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={"model": "qwen3:4b", "prompt": prompt, "stream": False})

    response = r.json()
    print(response)
    return response

df = joblib.load('embedding.joblib')
incoming_query = input("Ask a Question: ")
question_embedding = create_embedding([incoming_query])[0]

similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
top_results = 5
max_indx = similarities.argsort()[::-1][0:top_results]
new_df = df.loc[max_indx] 

prompt = f'''You have access to transcript chunks from the course. Each chunk contains:
- id: id
- title: video title
- start: Start timestamp (in seconds)
- end: End timestamp (in seconds)
- text: Transcript spoken during that time

Course transcript data:
{new_df[["title", "start", "end", "text"]].to_json(orient="records")}

User question:
"{incoming_query}"

Instructions:

1. Answer ONLY using the provided transcript data.
2. If the answer exists in the transcripts:
   - Answer naturally and conversationally.
   - Explain the concept instead of simply quoting the transcript.
   - Mention where the topic is taught.
   - Include:
     - Video number
     - Video title
     - Relevant timestamp(s)
   - If the topic spans multiple videos or timestamps, list them in learning order.
   - If multiple chunks discuss the topic, combine them into a single coherent answer.
   - Briefly guide the learner on which video(s) to watch first.
3. If the transcript only partially answers the question:
   - Answer only the parts supported by the transcript.
   - Clearly state which parts are not covered in the course.
4. If the topic is not covered anywhere in the transcript:
   - Say that this topic is not covered in the Course.
   - Do not invent an answer.
5. If the user asks something unrelated to the course (for example politics, cricket, movies, personal advice, coding outside the course, etc.), politely reply:
   "I can only answer questions related to the Course."
6. Never mention JSON, transcript chunks, embeddings, retrieval, or how the data is stored.
7. Never fabricate video numbers, timestamps, or content.
8. Keep answers concise but helpful. Use bullet points when multiple videos are involved.

Output format:

Answer:
<explanation>

📺 Learn it here:
• Video <number> — <title>
  Timestamp: mm:ss - mm:ss
  Covers: <short description>

(Repeat if needed.)
'''
with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)

response = inference(prompt)["response"]

with open("response.txt", "w", encoding="utf-8") as f:
    f.write(response)


"""
This script executes the final Retrieval-Augmented Generation (RAG) pipeline. 
It loads the previously saved embeddings database and captures a user's question. 
The question is embedded using the Ollama bge-m3 model, and cosine similarity 
is applied to retrieve the top 5 most relevant transcript chunks. These chunks 
are injected into a structured prompt, which is then sent to a local Qwen model 
via Ollama to generate a context-aware answer. Both the constructed prompt and 
the final generated response are saved locally for review.
"""