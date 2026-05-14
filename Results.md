# Experiment Results — Chunk Size vs Answer Quality

**Model:** GPT-3.5-turbo  
**Embeddings:** OpenAI text-embedding-ada-002  
**Source:** Attention Is All You Need (Vaswani et al., 2017)  
**Retrieval:** top-3 chunks per query  

---

## Question: How does multi-head attention work and why is it better than single attention?

**Chunk size 200 (306 chunks):**
> Multi-head attention allows the model to attend to information from different representation subspaces at different positions simultaneously. This is better than single attention because it allows for more comprehensive and nuanced processing of the input data.

**Chunk size 500 (110 chunks):**
> Multi-head attention works by linearly projecting queries, keys, and values multiple times with different learned projections, performing attention in parallel on each projected version, then concatenating results. This allows the model to jointly attend to information from different representation subspaces at different positions — something single-head attention inhibits by averaging.

**Chunk size 1000 (51 chunks):**
> Multi-head attention works by linearly projecting queries, keys, and values multiple times with different learned projections, performing attention function in parallel on each projected version, and then concatenating and projecting the output values. This allows the model to jointly attend to information from different representation subspaces at different positions. Multi-head attention is better than single attention because it allows for more complex and diverse attention patterns to be learned, as well as preventing averaging which can inhibit the model's ability to attend to different information effectively.

**Observation:** Chunk 200 retrieved fragments too small to contain the full technical explanation — the answer was vague and missed key details like the projection mechanism. Chunk 500 retrieved a complete paragraph with precise technical language directly from the paper. Chunk 1000 produced a correct answer but slightly verbose, mixing content from adjacent sections of the paper.

---

## Question: What is the attention mechanism?

**Chunk size 500 (110 chunks):**
> The attention mechanism maps a query and a set of key-value pairs to an output, where the output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

---

## Hallucination Test: Who is the CEO of Google?

**All chunk sizes:**
> Based on the context provided, there is no information about who the CEO of Google is.

**Observation:** Across all chunk size configurations, the pipeline correctly refused to answer from training memory. A vanilla GPT-3.5-turbo call without RAG returns "Sundar Pichai" from parametric memory. This confirms the pipeline's core behavior — responses are strictly bounded by retrieved evidence.

---

## Summary

| Chunk Size | Chunks | Answer Quality | Verdict |
|------------|--------|----------------|---------|
| 200 | 306 | Vague, missing technical detail | Too small — loses paragraph context |
| 500 | 110 | Precise, technically accurate | Best for dense academic text |
| 1000 | 51 | Correct but verbose | Introduces adjacent content as noise |

**Conclusion:** For dense academic text like research papers, chunk size 500 with 50-token overlap best approximates the natural semantic unit (paragraph). Smaller chunks lose surrounding context needed for nuanced answers. Larger chunks dilute retrieval precision by bundling multiple concepts into a single retrievable unit.