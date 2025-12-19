from llama_cpp import Llama

# Path to your downloaded model
MODEL_PATH = "Phi-3.5-mini-instruct-Q4_K_M.gguf"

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
