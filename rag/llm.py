from llama_cpp import Llama
import os
import requests
# Path to your downloaded model
MODEL_URL = "https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/resolve/main/Phi-3.5-mini-instruct-Q4_K_M.gguf?download=true"
MODEL_PATH = "Phi-3.5-mini-instruct-Q4_K_M.gguf"


def download_model(url, path):
    if os.path.exists(path):
        print("Model already exists, skipping download.")
        return

    print("Downloading model...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    print("Download completed.")


download_model(MODEL_URL, MODEL_PATH)

class LLM:
    def __init__(self):
        print("Loading phi-2...")

        self.model = Llama(
            model_path=MODEL_PATH,
            n_ctx=9096,       # context length (how much text it can remember)
            n_threads=6       # use number of threads close to your CPU cores
        )

    def generate(self, context, question):
        prompt = f"""
Your task is to understand the context(case insensitive) and answer objectively only the user question(case insensitive) only from the context given below. If and only if the context does NOT contain any relevant information to answer the user query, return 'I am unable to answer the question'" 

Context: 
{context}

Question:
{question}

Answer:
"""

        answer = self.model.create_chat_completion(
            messages=[{
                "role": "user",
                "content": prompt
            }], temperature = 0)

        return answer['choices'][0]['message']['content']
