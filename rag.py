import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

TOP_K = 4

class RAG:
    def __init__(self, chunks):
        self.chunks = chunks
        self.model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        texts = [c['text'] for c in chunks]
        self.embeddings = self.model.encode(texts, convert_to_numpy=True)
        faiss.normalize_L2(self.embeddings)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def retrieve(self, query, top_k=TOP_K):
        q_emb = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_emb)
        D, I = self.index.search(q_emb, top_k)
        results = []
        for idx, score in zip(I[0], D[0]):
            if idx < 0:
                continue
            item = self.chunks[idx]
            results.append({'text': item['text'], 'meta': item['meta'], 'score': float(score)})
        return results

    def build_prompt(self, question, retrieved):
        header = (
            "You are an assistant. Use ONLY the supplied Context sections below to answer the user's question.\n"
            "If the answer cannot be found in the context, say you don't know and offer to search for more resources.There is no need to assume anything\n"
            "Be concise and factual.\n"
            "For every statement, indicate the source by its context number.\n Example: -[Context 1] Chain-of-Thought Prompting is a method...\n\n"
        )
        context_parts = []
        for i, r in enumerate(retrieved, 1):
            context_parts.append(f"--- Context {i} (source: {r['meta']['url']}, chunk: {r['meta']['chunk_id']}) ---\n{r['text']}\n")
        context = '\n'.join(context_parts)
        prompt = f"{header}Context:\n{context}\nQuestion: {question}\nAnswer:"
        return prompt
