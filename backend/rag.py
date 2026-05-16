import faiss
import numpy as np
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()
client=OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
VECTOR_PATH="vetorstore"

index=faiss.read_index("vectorstore/faiss.index")
chunks=np.load("vectorstore/chunks.npy",allow_pickle=True)

def embed_query(query):
    response=client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    return np.array(response.data[0].embedding).astype("float32")

def retrieve(query,k=2):
    query_vector=embed_query(query).reshape(1,-1)
    distances,indices=index.search(query_vector,k)
    results=[chunks[i] for i in indices[0]]
    return results

def ask_llm(question,context):
    prompt=f"""
               use the following context to answer the question,
               use only the given context to answer.
               If answer is not present in the context then say "I don't know".

               contex:
               {context}

               Question:
               {question}

               Answer:
            """
    response=client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role":"user","content":prompt}]
    )
    print("LLM Response:",response)
    return response.choices[0].message.content


def ask_question(question):
    docs=retrieve(question)
    context="\n".join(docs)
    answer=ask_llm(question,context)
    return answer