# 🏥 Hospital AI Chatbot

> An AI-powered assistant for hospitals and local businesses that answers customer questions instantly — grounded in your own documents, not guesswork.

![Python](https://img.shields.io/badge/Python-3.11+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688) ![LangChain](https://img.shields.io/badge/LangChain-RAG-green) ![FAISS](https://img.shields.io/badge/FAISS-vector%20search-orange)

## Why this project?

Hospitals, clinics, salons, restaurants and other local businesses get the same questions every day: *What are your timings? Which doctors are available? How do I book an appointment? What services do you offer and what do they cost?* Staff spend hours repeating answers, and customers wait.

**Hospital AI Chatbot** solves this with Retrieval-Augmented Generation (RAG): it reads a business's own information (services, doctor profiles, timings, pricing, FAQs, policies), indexes it, and answers questions in natural language — citing the source information it used. If the answer is not in the documents, it says so instead of hallucinating.

## ✨ Features

- **Grounded answers (RAG)** — responses are generated only from retrieved business documents, reducing hallucinations.
- **Document ingestion** — load PDFs, text files and web pages (brochures, price lists, doctor schedules, FAQs).
- **Semantic search with FAISS** — fast vector similarity search over document chunks using embeddings.
- **LangChain orchestration** — chunking, embedding, retrieval chains and prompt management in one pipeline.
- **FastAPI backend** — clean REST endpoints (`/chat`, `/ingest`, `/health`) with automatic OpenAPI docs at `/docs`.
- **Multi-business ready** — swap the knowledge base to serve a hospital, clinic, salon, restaurant or any local business.
- **Appointment guidance** — answers booking questions and directs users to the right department or contact.
- **Source citations** — every answer can show which document chunk it came from, so users can trust and verify it.
- **Safe by design** — for medical emergencies or questions outside the knowledge base, it directs users to contact the hospital directly. It does not provide medical diagnosis.

## 🧱 Architecture

```text
Business documents (PDF / text / web)
        |
        v
  Loader + text splitter (LangChain)      <- chunking with overlap
        |
        v
  Embeddings model                        <- text -> vectors
        |
        v
  FAISS vector index                      <- stored locally, fast search
        |
        v
User question -> FastAPI /chat -> retriever (top-k chunks)
        |                                   |
        +-----------> LLM + prompt <--------+
                          |
                          v
              Grounded answer + sources
```

| Layer | Technology | Role |
|---|---|---|
| API | FastAPI + Uvicorn | REST endpoints, validation, OpenAPI docs |
| Orchestration | LangChain | Loaders, splitters, retrieval chain, prompts |
| Vector store | FAISS | Local, fast similarity search over embeddings |
| Embeddings | Sentence-Transformers / OpenAI | Convert text chunks and questions to vectors |
| LLM | OpenAI / open-source model | Generate the final natural-language answer |

## 🚀 Quick start

```bash
git clone https://github.com/mahesh-chennamsetty/hospital-ai-chatbot.git
cd hospital-ai-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your LLM API key
uvicorn app.main:app --reload
```

Then open `http://127.0.0.1:8000/docs` to try the API, ingest your documents via `POST /ingest`, and ask questions via `POST /chat`.

## 💬 Demo Q&A

> **User:** What are the hospital visiting hours?
> **Bot:** Visiting hours are 10 AM–12 PM and 4 PM–7 PM every day. ICU visits are limited to one attendant at a time. *(Source: hospital_faq.pdf)*
>
> **User:** Which cardiologist is available on Sunday?
> **Bot:** Dr. Sharma (Cardiology) is available on Sundays from 9 AM to 1 PM. You can book an appointment at the front desk or by calling the hospital. *(Source: doctor_schedule.pdf)*
>
> **User:** Do you offer a full-body health checkup? What does it cost?
> **Bot:** Yes — the full-body checkup includes blood tests, ECG and a physician consultation. Please check the latest price list in the health-packages document, or ask me about a specific package. *(Source: health_packages.pdf)*
>
> **User:** I have chest pain, what medicine should I take?
> **Bot:** I can't provide medical advice or diagnosis. Chest pain can be serious — please contact the hospital emergency department or your local emergency number immediately.

## 🗂️ Planned structure

```text
hospital-ai-chatbot/
  app/            FastAPI app, routes and schemas
  rag/            loaders, splitter, embeddings, FAISS index, chain
  data/           sample business documents (FAQs, schedules, prices)
  tests/          API and retrieval tests
  requirements.txt
  .env.example
```

## 🛣️ Roadmap

- [ ] WhatsApp / website chat widget integration
- [ ] Appointment booking flow with calendar slots
- [ ] Multi-language support (English, Hindi, Telugu)
- [ ] Admin dashboard to upload and manage documents
- [ ] Conversation memory and follow-up questions
- [ ] Deployment guide (Docker + cloud)

## ⚠️ Disclaimer

This chatbot provides general information about a business's services. It is **not** a substitute for professional medical advice, diagnosis or treatment. In an emergency, contact your hospital or local emergency services immediately.

## 👤 Author

**Mahesh Chennamsetty** — building practical AI products for local businesses.
GitHub: [@mahesh-chennamsetty](https://github.com/mahesh-chennamsetty)

## 📄 License

MIT — free to use, modify and build upon.
