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

---

## Multi-Document Retrieval — BERT + Attention Is All You Need

**Knowledge base extended to two papers:**
- Vaswani et al. (2017) — Attention Is All You Need
- Devlin et al. (2018) — BERT: Pre-training of Deep Bidirectional Transformers

**Total chunks at chunk size 500:** 294 across both documents

---

**Q: What is the difference between BERT and the original Transformer?**
> BERT is designed to pretrain deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers, while the original Transformer does not have this bidirectional capability.

**Q: How does BERT use attention differently than the Transformer?**
> BERT fine-tunes the pre-trained model with a simple classification layer added, while the original Transformer uses a feature-based approach where fixed features are extracted from the pre-trained model.

**Q: What problem does BERT solve that the original Transformer does not?**
> BERT solves the unidirectionality constraint by using a masked language model pre-training objective, allowing it to condition on both left and right context in all layers.

**Q: What is masked language modeling?**
> A pre-training objective where a percentage of input tokens are randomly masked, and the model is trained to predict those masked tokens.

**Q: How does positional encoding work in the Transformer?**
> Positional encodings are added to the input embeddings at the bottoms of the encoder and decoder stacks. They have the same dimension as the embeddings and provide information about the relative or absolute position of tokens in the sequence.

**Observation:** The pipeline correctly identified which paper to retrieve from for each question without any explicit routing logic — FAISS similarity search alone was sufficient to separate BERT-specific and Transformer-specific concepts. This demonstrates that semantic embedding captures paper-level domain boundaries naturally.