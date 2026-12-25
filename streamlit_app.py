import re
from typing import TypedDict, List
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langgraph.graph import StateGraph, END

st.set_page_config(page_title="Sportomic Podcast Q&A Agent", page_icon="🎙️")

STOP_WORDS = {
    "what", "your", "name", "this", "that", "with", "from", "have",
    "about", "does", "were", "when", "where", "which", "would", "could",
    "should", "there", "their", "they", "them", "been", "being", "into",
    "will", "more", "some", "like", "just", "very", "also", "then", "than",
}

@st.cache_resource
def load_agent():
    # 1. Load transcript and split with LangChain
    with open("transcript.txt", "r", encoding="utf-8") as f:
        full_transcript_text = f.read()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    chunk_texts = text_splitter.split_text(full_transcript_text)

    # 2. Build FAISS index with Sentence Transformers
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = np.array(
        embed_model.encode(chunk_texts, show_progress_bar=False),
        dtype="float32",
    )
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    # 3. Load LLM (GPT-2 on CPU)
    llm = pipeline("text-generation", model="openai-community/gpt2")

    def call_llm(prompt: str, max_new_tokens: int = 80) -> str:
        output = llm(
            prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.2,
            return_full_text=False,
        )[0]["generated_text"]
        for stop in ["\nQuestion:", "\n\n", "Question:"]:
            if stop in output:
                output = output.split(stop)[0]
        return output.strip()

    # 4. Define LangGraph State & PromptTemplate
    class GraphState(TypedDict):
        question: str
        documents: List[str]
        is_relevant: bool
        generation: str
        route: str

    rag_prompt = PromptTemplate.from_template(
        "Answer the question based on the podcast transcript below.\n\n"
        "Transcript:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    )

    def retrieve(state: GraphState) -> dict:
        q_vec = np.array(embed_model.encode([state["question"]]), dtype="float32")
        _, indices = index.search(q_vec, k=3)
        docs = [chunk_texts[i] for i in indices[0]]
        return {"documents": docs}

    def grade_documents(state: GraphState) -> dict:
        q_tokens = set(re.findall(r"\b[a-z0-9]+\b", state["question"].lower()))
        q_words = {w for w in q_tokens if len(w) > 3 and w not in STOP_WORDS}

        if not q_words:
            return {
                "is_relevant": False,
                "route": "Fallback Triggered (Off-Topic / Not in Transcript)",
            }

        combined_tokens = set(
            re.findall(r"\b[a-z0-9]+\b", " ".join(state["documents"]).lower())
        )
        overlap = len(q_words & combined_tokens)

        min_required = 2 if len(q_words) >= 3 else 1
