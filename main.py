import chromadb
import numpy as np
from openai import OpenAI
client=OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

embedModel="nomic-embed-text"
chatModel="llama3.1:8b"

def embed(texts):
    response=client.embeddings.create(
        model=embedModel,
        input=texts,
    )
    vectors=np.array([item.embedding for item in response.data])
    return vectors / np.linalg.norm(vectors,axis=1,keepdims=True)

with open("notes.txt", encoding="utf-8") as f:
    chunks=[
        c.strip() for c in f.read().split("\n\n") if c.strip()
    ]

db=chromadb.PersistentClient(path="chroma_db")
collection=db.get_or_create_collection("rag",metadata={"hnsw:space":"cosine"})

old_id=collection.get()["ids"]
if old_id:
    collection.delete(ids=old_id)
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embed([f"search_document: {c}" for c in chunks]).tolist(),
)

def retrieve(query,k=2):
    q=embed([
        f"search_query: {query}"
    ])[0]
    result=collection.query(
        query_embeddings=[q.tolist()],
        n_results=min(k,collection.count()),
    )
    return result["documents"][0]

def answer(query,k=2):
    context="\n\n".join(retrieve(query,k))
    response=client.chat.completions.create(
        model=chatModel,
        messages=[{
            "role":"system",
            "content":(
                "Answer using only the context below."
                "If the answer is not in the context, say you don't know.\n\n"
                f"context:{context}"
            )
        },
            {
                "role":"user",
                "content":query
            }]
    )
    return response.choices[0].message.content
tests=[
    ("In FastAPI, what is used to automatically validate request and response data?", "Pydantic"),
    ("Where should blocking code go in FastAPI to avoid blocking the event loop?", "plain def"),
    ("How are shared utilities like a database session declared in FastAPI routes?", "Depends"),
    ("What is the role of Alembic with SQLAlchemy?", "migration"),
    ("What does a cosine similarity close to 1 indicate?", "similar"),
    ("Why are retrieved chunks placed into the prompt in RAG?", "context"),
    ("What trade-off occurs when chunks are too large or too small?", "too small"),
    ("What happens after the model returns a function name and JSON arguments?", "runs the function"),
]

def evaluate_retrieval(k=2):
    hits=0
    for question,expected in tests:
        retrieved_chunks=retrieve(question,k)
        found=any(
            expected.lower() in chunk.lower()
            for chunk in retrieved_chunks
        )
        if found:
            hits+=1
        else:
            print("MISS:",question)
    hit_rate=hits/len(tests)*100
    print(f"\nk={k}")
    print(f"Hit rate: {hit_rate}%")

print("\n=========Retrieval evaluation==========")
evaluate_retrieval(k=2)
evaluate_retrieval(k=3)
evaluate_retrieval(k=4)
evaluate_retrieval(k=5)

print("\n========Answer Evaluation =========")
for question,expected in tests:
    print("\nQuestion:", question)
    print("Expected:", expected)
    print("Answer:", answer(question,k=2))

unknown_questions=[
    "Who is the president of the united states?",
    "what is the population of japan?",
    "who invented the telephone"
]

print("\n\nRefusal test")
for question in unknown_questions:
    print("\nQuestion:", question)
    print("Answer:", answer(question,k=2))

print("\n========Rag Chat=========")
while True:
    query=input("\nEnter query (or exit):")
    if query.lower()=="exit":
        break
    print("\n\n", answer(query,k=2))
