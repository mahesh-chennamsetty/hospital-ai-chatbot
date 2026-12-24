"""Hospital AI Chatbot - FastAPI + LangChain + FAISS (RAG).

Answers questions about hospital services, doctors, timings and
appointments using only retrieved context, so answers stay grounded
in the hospital's own documents instead of being hallucinated.

Setup: set OPENAI_API_KEY (embeddings + chat model), then run:
    uvicorn app:app --reload
API docs: http://127.0.0.1:8000/docs
"""

import os
from dotenv import load_dotenv
load_dotenv()
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Sample hospital knowledge base. Replace / extend via POST /ingest with
# real hospital documents (services, doctor profiles, timings, policies).
SAMPLE_DOCS = [
    "General Medicine: Dr. Ananya Rao, MBBS MD. Consultation hours are "
    "Monday to Saturday, 9 AM to 1 PM and 5 PM to 8 PM. Walk-ins are "
    "accepted; appointments are recommended on weekends.",
    "Cardiology: Dr. Vikram Mehta, DM Cardiology. OPD on Tuesday, "
    "Thursday and Saturday, 10 AM to 2 PM. ECG, 2D Echo and TMT are "
    "available on the first floor. Prior appointment is required.",
    "Paediatrics: Dr. Sara Thomas, MD Paediatrics. OPD Monday to Friday, "
    "9 AM to 12 PM. Vaccination clinic runs every Wednesday and Saturday "
    "from 9 AM to 11 AM.",
    "Emergency and ambulance: The emergency department is open 24x7. "
    "For an ambulance, call the hospital emergency desk. The ICU and "
    "operation theatres are on the second floor.",
    "Appointments: Book by phone, at the front desk, or through the "
    "hospital website. Please arrive 15 minutes early and carry previous "
    "reports and prescriptions. Cancellations are free up to 2 hours "
    "before the appointment time.",
    "Diagnostics: The laboratory is open 7 AM to 9 PM daily for blood "
    "tests. X-ray, ultrasound and CT scan are available; MRI requires a "
    "prior booking. Most lab reports are ready within 6 hours.",
    "Pharmacy and billing: The in-house pharmacy is open 24x7. Cash, "
    "cards and UPI are accepted. Cashless treatment is available for "
    "major insurance providers; carry your insurance card and ID proof.",
    "Visiting hours: General ward visiting hours are 4 PM to 7 PM. "
    "ICU visiting is restricted to one attendant at a time, 11 AM to "
    "12 PM and 5 PM to 6 PM.",
]

SYSTEM_PROMPT = (
    "You are a helpful hospital assistant. Answer only from the context "
    "below. If the answer is not in the context, say you do not have "
    "that information and suggest contacting the hospital front desk. "
    "Do not give medical diagnosis or treatment advice; for symptoms, "
    "advise seeing a doctor or visiting emergency care.\n\nContext:\n{context}"
)

app = FastAPI(
    title="Hospital AI Chatbot",
    description="RAG chatbot (LangChain + FAISS) for hospital services, "
    "doctors, timings and appointments.",
    version="1.0.0",
)

_vectorstore: Optional[FAISS] = None


def build_index(texts: List[str]) -> FAISS:
    """Chunk texts, embed them and build an in-memory FAISS index."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents([Document(page_content=t) for t in texts])
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.from_documents(docs, embeddings)


def get_vectorstore() -> FAISS:
    global _vectorstore
    if _vectorstore is None:
        if not os.getenv("OPENAI_API_KEY"):
            raise HTTPException(
                status_code=503,
                detail="OPENAI_API_KEY is not set; embeddings need it. "
                "Set the key and restart, or see README for setup.",
            )
        _vectorstore = build_index(SAMPLE_DOCS)
    return _vectorstore


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["When is cardiology OPD open?"])
    top_k: int = Field(default=4, ge=1, le=10)


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]


class IngestRequest(BaseModel):
    documents: List[str] = Field(..., min_length=1)


@app.get("/health")
def health():
    return {"status": "ok", "index_ready": _vectorstore is not None}


@app.post("/ingest")
def ingest(payload: IngestRequest):
    """Rebuild the FAISS index from supplied hospital documents."""
    global _vectorstore
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not set.")
    _vectorstore = build_index(payload.documents)
    return {"indexed_documents": len(payload.documents)}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    """Retrieve relevant chunks with FAISS, then answer from them only."""
    store = get_vectorstore()
    hits = store.similarity_search(payload.question, k=payload.top_k)
    sources = [h.page_content for h in hits]
    context = "\n\n".join(sources)
    llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{question}")]
    )
    chain = prompt | llm
    result = chain.invoke({"context": context, "question": payload.question})
    return ChatResponse(answer=result.content, sources=sources)


@app.get("/")
def root():
    return {
        "service": "Hospital AI Chatbot",
        "endpoints": ["GET /health", "POST /chat", "POST /ingest", "GET /docs"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
