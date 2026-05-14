# RAG Pipeline — Retrieval-Augmented Generation over LLM Research Papers

A retrieval-augmented generation (RAG) system built from scratch in Python that enables grounded question-answering over academic research papers. Built to explore how chunk size and retrieval strategy affect LLM reasoning quality.

## What This Project Does

Large language models hallucinate. When asked a question they don't know, they generate a confident but incorrect response from training memory rather than facts.

This pipeline solves that by grounding responses in retrieved document context:

1. Research papers are loaded and split into overlapping text chunks
2. Each chunk is converted into a dense vector embedding using OpenAI's embedding model
3. Embeddings are indexed in FAISS for fast similarity search
4. At query time, the top-3 most semantically similar chunks are retrieved
5. Retrieved chunks are injected into a prompt alongside the question
6. GPT-3.5-turbo generates an answer grounded only in the retrieved context

If the answer isn't in the document, the system says so — it does not hallucinate.

## Architecture
User Query → OpenAI Embeddings → FAISS Similarity Search → Context + Prompt → GPT-3.5-turbo → Grounded Answer

## Research Question

How does chunk size affect retrieval precision and answer quality in a RAG pipeline over dense academic text?

### Experiment Results

| Chunk Size | Chunks Created | Observation |
|------------|----------------|-------------|
| 200 | 306 | Fragments too small — vague answers, missing technical detail |
| 500 | 110 | Best overall — matches natural paragraph boundaries of the paper |
| 1000 | 51 | Correct but verbose — adjacent content dilutes retrieval signal |

**Finding:** Chunk size 500 with 50-token overlap performed best for dense academic text. It approximates the natural semantic unit of a research paper (the paragraph). Chunk 200 retrieved context-starved fragments. Chunk 1000 bundled multiple concepts into one retrievable unit, reducing precision.

## Hallucination Test

Asked: "Who is the CEO of Google?" — not present in the source document.

Pipeline responded: "Based on the context provided, there is no information about who the CEO of Google is."

A vanilla GPT-3.5 call returns "Sundar Pichai" from training memory. RAG bounds responses strictly to retrieved evidence, not parametric memory.

## Tech Stack

| Component | Technology |
|-----------|------------|
| PDF Loading | LangChain PDFMinerLoader |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embeddings | OpenAI text-embedding-ada-002 |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| LLM | GPT-3.5-turbo |
| Orchestration | LangChain LCEL |

## Knowledge Base

- **Vaswani et al. (2017)** — *Attention Is All You Need* — foundational Transformer architecture
- **Devlin et al. (2018)** — *BERT: Pre-training of Deep Bidirectional Transformers* — bidirectional language model pretraining
## Sample Q&A

**Q: What is the attention mechanism?**
> The attention mechanism maps a query and a set of key-value pairs to an output computed as a weighted sum of the values, where weights are determined by a compatibility function between the query and keys.

**Q: How does multi-head attention work and why is it better than single attention?**
> Multi-head attention works by linearly projecting queries, keys, and values multiple times with different learned projections, performing attention in parallel on each projected version, then concatenating results. This allows the model to jointly attend to information from different representation subspaces at different positions — something single-head attention inhibits by averaging.

**Q: Who is the CEO of Google?**
> Based on the context provided, there is no information about who the CEO of Google is.

## What I'd Do Next

- Benchmark retrieval precision@k with ground-truth Q&A pairs
- Compare OpenAI embeddings vs local sentence-transformers for cost vs quality tradeoff
- Add a LangChain agent layer for dynamic retrieval decisions
- Extend knowledge base to BERT and RLHF papers for cross-paper retrieval
- Explore DeepSpeed for faster inference at scale

## Setup

```bash
git clone https://github.com/Swayam1129/rag-pipeline.git
cd rag-pipeline
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
echo "OPENAI_API_KEY=your-key-here" > .env
cp your-paper.pdf docs.pdf
python3 rag.py
```

## Why I Built This

To understand how retrieval-augmented generation differs from pure parametric LLM inference — a core distinction in modern LLM deployment and a key research area in LLM reasoning systems.

## References

- Vaswani et al. (2017) — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [LangChain Documentation](https://python.langchain.com)
- [FAISS by Facebook AI Research](https://github.com/facebookresearch/faiss)
- [OpenAI API](https://platform.openai.com/docs)