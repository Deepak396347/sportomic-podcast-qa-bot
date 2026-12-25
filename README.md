# 🎙️ Elon Musk Podcast Q&A Bot (Upgraded with LangGraph + LangChain + FAISS)

**Live Cloud Demo:** https://agentic-podcast-rag.streamlit.app  
**GitHub Repository:** https://github.com/Deepak396347/sportomic-podcast-qa-bot

---

## Overview
An AI-powered Podcast Question Answering Bot originally developed for the Sportomic AI Internship Assignment and upgraded to an agentic RAG (Retrieval-Augmented Generation) architecture using **LangGraph**, **LangChain**, and **FAISS**, now deployed live on **Streamlit Community Cloud**.

The bot allows users to ask questions about the podcast and receive:
- Grounded, transcript-based answers with retrieved excerpts
- Accurate timestamps and direct YouTube jump links (original pipeline)
- Conditional relevance grading with a safe hallucination fallback for off-topic queries

---

## Architecture (Agentic RAG Upgrade)
`Retrieve (FAISS Top-3)` → `Grade Documents (Stop-Word & Token Filter)` → **Conditional Router:**
- **Relevant** → `Generate` (LangChain `PromptTemplate` + GPT-2 + Retrieved Excerpt)
- **Not Relevant** → `Fallback` (Safe Off-Topic Response)

---

## Features
- **Stateful Agent Orchestration (LangGraph):** Uses `StateGraph` to manage shared state (`question`, `documents`, `is_relevant`, `generation`, `route`) across retrieval, grading, and routing nodes.
- **Hallucination Guardrail & Stop-Word Filter:** Filters out common stop words and enforces whole-word keyword overlap so generic or off-topic queries (e.g., *"What is your name?"*, *"What is the capital of France?"*) route to a safe fallback instead of fabricating answers.
- **Transcript Extraction & Chunking (LangChain):** Pulls podcast transcripts via the YouTube Transcript API and splits them into overlapping chunks with LangChain's `RecursiveCharacterTextSplitter`.
- **Semantic Search & Vector Store:** Encodes transcript chunks into 384-dimensional embeddings using Sentence Transformers (`all-MiniLM-L6-v2`) and stores them in **FAISS (`IndexFlatL2`)**.
- **Timestamp Retrieval & Navigation:** Returns accurate timestamps and direct YouTube jump links (original pipeline).
- **Live Cloud Web UI & Colab Support:** Deployed interactively on **Streamlit Community Cloud** (with lazy model loading via `@st.cache_resource` and CPU-only PyTorch), and also runnable via Gradio in Google Colab.

---

## Tech Stack
- **Python**
- **LangGraph** (`StateGraph`, conditional edges)
- **LangChain** (`langchain-core`, `langchain-text-splitters`)
- **YouTube Transcript API**
- **Sentence Transformers** (`all-MiniLM-L6-v2`)
- **FAISS** (`IndexFlatL2` / `faiss-cpu`)
- **Hugging Face Transformers** (`openai-community/gpt2`)
- **Streamlit** (`1.44.0`) — Streamlit Community Cloud deployment
- **Gradio** — Google Colab UI
- **NumPy**

---

## Workflow
1. Extract transcript from YouTube (`transcript.txt`)
2. Split transcript into overlapping chunks using LangChain (`RecursiveCharacterTextSplitter`) and generate 384-dim embeddings
3. Store vectors in FAISS (`IndexFlatL2`)
4. Accept user query through the Streamlit Cloud UI (`streamlit_app.py`) or Gradio UI
5. **Retrieve:** Search top-3 matching chunks from FAISS
6. **Grade:** Remove stop words and check whole-word keyword overlap to verify relevance
7. **Route:**
   - **On-Topic:** Format context with a LangChain `PromptTemplate` and generate a grounded answer with the retrieved transcript excerpt
   - **Off-Topic:** Trigger the safe hallucination fallback

---

## Demo Screenshots (LangGraph Routing)

### 1. Grounded Answer (On-Topic Query)
- **Input:** `"What is this podcast about?"` (or `"What did you say about SpaceX?"`)
- **Route Status:** `Grounded Answer (Relevant Chunks Found)`

### 2. Hallucination Fallback (Off-Topic Query)
- **Input:** `"What is the capital of France?"` (or `"What is your name?"`)
- **Route Status:** `Fallback Triggered (Off-Topic / Not in Transcript)`

*(Tip: Paste your original `![...](...)` image links here from GitHub Raw view if you want them embedded.)*

---

## Sample Questions
- What advice does Elon Musk give to entrepreneurs?
- What does Elon Musk think about AI?
- What does Elon Musk think about education?
- What did you say about SpaceX?

---

## Accuracy Verification (Original Timestamp Pipeline)

| Question | Timestamp | Correct? |
| :--- | :---: | :---: |
| What advice does Elon Musk give to entrepreneurs? | 00:20:40 | Yes |
| What does Elon Musk think about AI? | 01:27:11 | Yes |
| What does Elon Musk think about education? | 01:12:28 | Yes |
| What is Elon Musk most excited about right now? | 00:19:58 | Yes |
| What does Elon Musk say about useful products and services? | 00:18:33 | Yes |

---

## How to Run

### Option 1: Live Cloud App (Recommended)
Open **[https://agentic-podcast-rag.streamlit.app](https://agentic-podcast-rag.streamlit.app/)** in your browser—no setup required.

### Option 2: Run Locally (Streamlit)
git clone [https://github.com/Deepak396347/sportomic-podcast-qa-bot.git](https://github.com/Deepak396347/sportomic-podcast-qa-bot.git)
cd sportomic-podcast-qa-bot
pip install -r requirements.txt
streamlit run streamlit_app.py
Option 3: Google Colab (Gradio)
Open Sportomic_AI_Lab_Task.ipynb in Google Colab.

Upload transcript.txt into the Colab Files sidebar.

Install dependencies:

Bash
pip install -q langgraph langchain-core langchain-text-splitters faiss-cpu sentence-transformers transformers gradio
Run all cells to build the FAISS index, compile the LangGraph agent, and launch the Gradio UI.

Author
Deepak Pandey

GitHub: https://github.com/Deepak396347

LinkedIn: https://www.linkedin.com/in/deepak-pandey-800188220/
