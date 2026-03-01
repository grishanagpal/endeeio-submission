
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from openai import OpenAI
from pypdf import PdfReader
import faiss
import numpy as np
import uuid
import httpx

# ======================
# CONFIG
# ======================

OPENAI_API_KEY = "yourapikey"

client = OpenAI(api_key=OPENAI_API_KEY)

DIM = 1536

# ======================
# VECTOR STORE
# ======================

index = faiss.IndexFlatL2(DIM)
documents = []

# ======================
# FASTAPI
# ======================

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")


class ChatRequest(BaseModel):
    question: str

class IndexCreateRequest(BaseModel):
    index_name: str
    dim: int
    space_type: str

class VectorInsertRequest(BaseModel):
    id: str
    vector: list[float]
    meta: dict
    filter: dict


# ======================
# EMBEDDING
# ======================

def embed(text):

    res = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return res.data[0].embedding


# ======================
# PDF UPLOAD
# ======================

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    reader = PdfReader(file.file)

    text = ""

    for page in reader.pages:
        t = page.extract_text()
        if t:
            text += t + "\n"

    chunks = [text[i:i+500] for i in range(0, len(text), 500)]

    vectors = []

    for chunk in chunks:

        vec = embed(chunk)

        documents.append(chunk)

        vectors.append(vec)

    if vectors:
        arr = np.array(vectors).astype("float32")
        index.add(arr)
        
        # Create index in Endee
        async with httpx.AsyncClient() as client:
            await client.post(
                "http://localhost:8080/api/v1/index/create",
                json={
                    "index_name": "tutorial_index",
                    "dim": 1536,
                    "space_type": "cosine"
                }
            )
        
        # Insert vectors into Endee
        vector_data = []
        for i, vec in enumerate(vectors):
            vector_data.append({
                "id": f"vec_{i:03d}",
                "vector": vec,
                "meta": {
                    "title": f"Document chunk {i}",
                    "category": "pdf"
                },
                "filter": {
                    "source": "pdf_upload",
                    "chunk_index": i
                }
            })
        
        async with httpx.AsyncClient() as client:
            await client.post(
                "http://localhost:8080/api/v1/index/tutorial_index/vector/insert",
                json=vector_data
            )

    return {
        "chunks_indexed": len(vectors)
    }


# ======================
# SEARCH
# ======================

def search(query, k=5):

    vec = np.array([embed(query)]).astype("float32")

    D, I = index.search(vec, k)

    results = []

    for i in I[0]:
        if i < len(documents):
            results.append(documents[i])

    return results


# ======================
# LLM
# ======================

def ask_llm(question, context):

    prompt = f"""
Use the context below to answer the question.

Context:
{context}

Question:
{question}
"""

    res = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role":"system","content":"Answer using the provided context."},
            {"role":"user","content":prompt}
        ]
    )

    return res.choices[0].message.content


# ======================
# CHAT
# ======================

@app.post("/chat")
def chat(req: ChatRequest):

    context_chunks = search(req.question)

    context = "\n".join(context_chunks)

    if not context:
        context = "No relevant context found."

    answer = ask_llm(req.question, context)

    return {
        "answer": answer,
        "sources": context_chunks
    }


# ======================
# ENDEE API ENDPOINTS
# ======================

@app.post("/api/v1/index/create")
async def create_index(req: IndexCreateRequest):
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8080/api/v1/index/create",
            json={
                "index_name": req.index_name,
                "dim": req.dim,
                "space_type": req.space_type
            }
        )
    return response.json()

@app.post("/api/v1/index/{index_name}/vector/insert")
async def insert_vectors(index_name: str, vectors: list[VectorInsertRequest]):
    vector_data = []
    for vec in vectors:
        vector_data.append({
            "id": vec.id,
            "vector": vec.vector,
            "meta": vec.meta,
            "filter": vec.filter
        })
    
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"http://localhost:8080/api/v1/index/{index_name}/vector/insert",
            json=vector_data
        )
    return response.json()
