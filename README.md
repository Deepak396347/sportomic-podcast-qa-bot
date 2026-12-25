# Elon Musk Podcast Q&A Bot (Upgraded with LangGraph + FAISS)

## Overview
An AI-powered Podcast Question Answering Bot originally developed for the **Sportomic AI Internship Assignment** and upgraded to an **agentic RAG** (Retrieval-Augmented Generation) architecture using **LangGraph**.

The bot allows users to ask questions about the podcast and receive:
- Grounded, transcript-based answers with retrieved excerpts
- Accurate timestamps and direct YouTube jump links (original pipeline)
- Conditional relevance grading with a safe **hallucination fallback** for off-topic queries

---

## Architecture (Agentic RAG Upgrade)

```mermaid
flowchart TD
    A([User Question]) --> B[Node 1: Retrieve<br/>FAISS IndexFlatL2 + all-MiniLM-L6-v2]
    B --> C[Node 2: Grade Documents<br/>Relevance Check]
    C -->|Relevant| D[Node 3a: Generate Answer<br/>GPT-2 + Retrieved Excerpt]
    C -->|Off-Topic| E[Node 3b: Fallback<br/>Safe Hallucination Guardrail]
    D --> F([Gradio UI Output + Route Status])
    E --> F
```

---

## Features
- **Stateful Agent Orchestration (LangGraph):** Uses `StateGraph` to manage shared state (`question`, `documents`, `is_relevant`, `generation`) across retrieval, grading, and routing nodes.
- **Hallucination Guardrail:** Routes off-topic queries to a safe fallback response instead of fabricating answers.
- **Transcript Extraction:** Pulls podcast transcripts via the YouTube Transcript API.
- **Semantic Search & Vector Store:** Encodes transcript chunks into 384-dimensional embeddings using Sentence Transformers (`all-MiniLM-L6-v2`) and stores them in **FAISS** (`IndexFlatL2`).
- **Timestamp Retrieval & Navigation:** Returns accurate timestamps and direct YouTube jump links.
- **Interactive Web UI:** Built with **Gradio** and runnable directly in Google Colab.

---

## Tech Stack
- **Python**
- **LangGraph** (`StateGraph`)
- **YouTube Transcript API**
- **Sentence Transformers** (`all-MiniLM-L6-v2`)
- **FAISS** (`IndexFlatL2`)
- **Hugging Face Transformers** (`openai-community/gpt2`)
- **Gradio**
- **NumPy**

---

## Workflow
1. Extract transcript from YouTube (`transcript.txt`)
2. Create transcript chunks and generate 384-dim embeddings
3. Store vectors in FAISS (`IndexFlatL2`)
4. Accept user query through Gradio UI
5. **Retrieve:** Search top matching chunks from FAISS
6. **Grade:** Check whether retrieved chunks are relevant to the question
7. **Route:**
   - **On-Topic:** Generate a grounded answer with the retrieved transcript excerpt
   - **Off-Topic:** Trigger the safe hallucination fallback

---

## Demo Screenshots (LangGraph Routing)

### 1. Grounded Answer (On-Topic Query)
- **Input:** `"What is this podcast about?"`
- **Route Status:** `Grounded Answer (Relevant Chunks Found)`

![Grounded Answer](Screenshot/grounded_answer.png)

### 2. Hallucination Fallback (Off-Topic Query)
- **Input:** `"What is the capital of France?"`
- **Route Status:** `Fallback Triggered (Off-Topic / Not in Transcript)`

![Fallback Triggered](Screenshot/fallback_triggered.png)

---

## Sample Questions
- What advice does Elon Musk give to entrepreneurs?
- What does Elon Musk think about AI?
- What does Elon Musk think about education?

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

## How to Run (Google Colab)
1. Open `Sportomic_AI_Lab_Task.ipynb` in Google Colab.
2. Upload `transcript.txt` into the Colab Files sidebar.
3. Install dependencies:
   ```bash
   pip install -q langgraph faiss-cpu sentence-transformers transformers gradio
   ```
4. Run all cells to build the FAISS index, compile the LangGraph agent, and launch the Gradio UI.

---

## Author
**Deepak Pandey**  
- GitHub: [github.com/Deepak396347](https://github.com/Deepak396347)  
- LinkedIn: [linkedin.com/in/deepak-pandey-800188220](https://www.linkedin.com/in/deepak-pandey-800188220/)  
