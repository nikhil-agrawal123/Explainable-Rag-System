# DataForge compared with LightRAG

DataForge is the explainable RAG system in this repository. LightRAG is an open-source graph RAG system (version 1.5.8 was tested). Both answered the same 10 multi-step questions from the same 200 documents, using the same local models, on 30 December 2026.

**In short:** DataForge got 4 of 10 answers exactly right and LightRAG got 3, with DataForge taking less than half the time per question. One question is too small a difference to say which system is more accurate.

## Results

| | DataForge | LightRAG, default mode (graph + text search) | LightRAG, naive mode (text search only) |
|---|---|---|---|
| Exactly correct answers | **4 of 10** | 3 of 10 | 2 of 10 |
| Partial-match score (token F1, 0 to 1) | **0.40** | 0.36 | 0.26 |
| Median time per question | **17.5 s** | 38.6 s | 25.5 s |
| Needed paragraphs that reached the model | 26 of 29 | 27 of 29 | 27 of 29 |
| Questions where all needed paragraphs reached the model | 8 of 10 | 9 of 10 | 9 of 10 |
| Errors | 0 | 0 | 0 |

All 28 citations in DataForge's answers pointed to text it had really retrieved. LightRAG lists its references by document at the end of an answer, so this check could not be applied to it in the same way.

### Question by question

✅ exactly right, 🟡 partly right or right in other words, ❌ wrong or no answer

| # | Correct answer | DataForge | LightRAG default | LightRAG naive |
|---|---|---|---|---|
| 1 | Major League Soccer | ✅ | ✅ | ✅ |
| 2 | Lawrence Hilton-Jacobs | ❌ named the singers, not the actor | ❌ "There is no such movie" | ❌ "Not in a movie" |
| 3 | The dynasty regrouped and defeated the Portuguese | ❌ no evidence found | ❌ "No such expulsion occurred" | ❌ "No such event occurred" |
| 4 | Brian Moynihan | ✅ | ✅ | ✅ |
| 5 | Francisco Guterres | ✅ | ✅ | ❌ named another president |
| 6 | 1930 | ❌ no answer | ❌ no answer | ❌ no answer |
| 7 | George Benson | ✅ | 🟡 added a wrong second name | 🟡 added a name the question excluded |
| 8 | Southwards | ❌ no answer | ❌ no answer | 🟡 "South" |
| 9 | Josh Beckett | ❌ no answer | 🟡 found him, but was cut off before its final answer | ❌ cut off, no answer |
| 10 | Maria Bello | 🟡 named her in the text, but gave her character's name as the final answer | ❌ could not choose between two characters | 🟡 gave only her character's name |

## What the results show

- **Using the text is harder than finding it.** DataForge had every needed paragraph for 8 questions but answered only 4 exactly right. LightRAG had them for 9 and answered 3. The small 4b model is the likely limit for both.
- **More linked facts means fewer right answers.** DataForge got 3 of 4 two-step questions, 1 of 3 three-step questions and 0 of 3 four-step questions.
- **LightRAG's graph may help, but this test cannot prove it.** Its default mode beat its own text-only mode by one question.

## Architecture of DataForge

```text
INDEXING
  PDF ─> chunks of up to 1,000 characters ─> 3 model calls per chunk ─> Chroma (one collection)
         (a title on its own is joined       (entities, topic,         text, embedding, entities
          to the text that follows)           relations)               and relations per chunk

ANSWERING
  Question
     │
     ▼
  1. Split into up to 5 smaller questions, and keep the original  (model call)
     ▼
  2. Vector search: 5 chunks for each question
     ▼
  3. Reranker compares every chunk with the original question, keeps the best 10
     ▼
  4. Build a small graph from the relations stored with those 10 chunks
     ▼
  5. Write the answer from the chunks and the graph, citing a chunk ID per claim  (model call)
     ▼
  6. Check every citation against the retrieved chunks
```

The graph is built separately for each question, **after** the text has been found. It helps the model connect facts and lets the user see them, but it does not help find more text. Each relation keeps the ID of its chunk, so every line in the graph leads back to its source.

## Architecture of LightRAG

```text
INDEXING
  Document ─> chunks of up to 1,200 tokens ─> model call: entities and relations, with descriptions
              (100 tokens overlap)            second model call: find what the first one missed
                                                 │
                                                 ▼
                             Merge the same entity or relation across ALL documents
                             (long lists of descriptions are summarised by the model)
                                                 │
                   ┌─────────────────┬───────────┴───────┬──────────────────┐
                   ▼                 ▼                   ▼                  ▼
             knowledge graph    entity vectors    relation vectors     chunk vectors

ANSWERING (default "mix" mode)
  Question ─> model call: pull out specific and general keywords
     │
     ├─ specific keywords ─> entity vectors ───> matching entities + their relations
     ├─ general keywords ──> relation vectors ─> matching relations + their entities
     └─ whole question ────> chunk vectors ────> matching chunks
                                   │
                                   ▼
              Merge the three results and add the chunks that the entities
              and relations came from
                                   ▼
              Rerank the chunks, then trim everything to a token budget
                                   ▼
              Model call: write the answer, with a list of references at the end
```

LightRAG keeps **one graph for the whole document collection** and searches it directly. An entity mentioned in two documents becomes one node, so the graph can lead from one document to another. Its naive mode skips the graph and uses only the chunk vectors.

LightRAG can use different storage systems. This test used its defaults: JSON files, NanoVectorDB and a NetworkX graph.

## Main differences

| | DataForge | LightRAG |
|---|---|---|
| Graph | Small, one per question | One for the whole collection |
| Graph used to find text | No | Yes |
| Same entity in several documents | Joined at question time, if the names match exactly | Merged during indexing, with a combined description |
| Handling complex questions | Splits them into smaller questions | Pulls out specific and general keywords |
| Text sent to the model | 10 best chunks and their relations | 12 to 20 chunks, plus about 20 to 35 entities and 40 relations in this test |
| Citations | After each claim, by chunk | Reference list at the end, by document |
| Citation check | Built in: flags IDs that were not retrieved | None used in this test |
| Model calls while indexing | 3 per chunk | 2 per chunk, plus summaries |
| Model calls per question | 2 | 2 |

**DataForge's strengths** are shorter prompts, faster answers and claims that can be traced to an exact piece of text. **LightRAG's strength** is reaching text through connections between documents, which is something DataForge could add.

## How the test was done

- **Questions:** 10 from the public MuSiQue dataset: four needing 2 linked facts, three needing 3 and three needing 4. Each comes with paragraphs that look relevant but are not. All 200 documents were searched together.
- **Same for both:** `qwen3.5:4b` for all text (thinking off, temperature 0), `qwen3-embedding:0.6b` for embeddings, `BAAI/bge-reranker-v2-m3` for reranking, an 8,192-token context, the same request for a short final answer, and the same scoring.
- **Computer:** a laptop with an RTX 4050 (6 GB). Models ran one request at a time, and the reranker ran on the processor.
- **LightRAG indexing:** 76 minutes for 200 documents, giving 1,499 entities and 1,207 relations. No documents failed. DataForge's index already existed, so its time was not measured.

### Changes to LightRAG's defaults

- **Smaller text budget:** its default of 30,000 tokens does not fit in 8,192, so it was reduced to 6,500, with the entity and relation shares reduced in proportion.
- **JSON extraction:** its default format lost every relation in 2 of 3 trial documents with the 4b model. The JSON option kept them.
- **One request at a time,** because of the small graphics card.

### Limits of this test

- Ten questions are too few to rank the systems.
- LightRAG is designed for larger models and longer contexts, so these settings may hold it back. On question 9, both of its modes ran out of context before finishing.
- One document, needed for question 9, was only partly read into LightRAG's graph because the model's output was cut off.
- The test did not check whether each cited text really supports its claim.
