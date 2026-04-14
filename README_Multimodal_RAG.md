
# Multimodal RAG Enhancement Package

This package extends the prior RAG implementation to satisfy the multimodal rubric:

1. Integrate multimodal capabilities  
2. Implement image understanding, document parsing, and multimodal search  
3. Test cross-modal consistency and relevance  
4. Document modality-specific prompt strategies

## Included files

- `run_eval.py`  
  Enhanced evaluation runner with:
  - text retrieval
  - optional multimodal asset retrieval
  - retrieved-context injection
  - cross-modal consistency metrics

- `run_eval_prompt_sweep.py`  
  Enhanced prompt sweep runner with:
  - multimodal retrieval
  - side-by-side strategy comparison
  - cross-modal consistency aggregation

- `multimodal_doc_parser.py`  
  Parses sidecar captions, OCR text, and metadata for images or extracted assets.

- `cross_modal_eval.py`  
  Computes roll-up metrics from evaluation CSV output.

- `modality_prompt_strategies.md`  
  Submission-ready writeup on prompt design and modality considerations.

- `example_assets_layout.md`  
  Shows how to arrange images and parsed assets in `docs/assets`.

## Expected asset layout

Place parsed assets under `docs/assets/`.

Example:
- `docs/assets/credit_score_trend.png`
- `docs/assets/credit_score_trend.caption.txt`
- `docs/assets/credit_score_trend.ocr.txt`
- `docs/assets/credit_score_trend.json`

## Execution sequence

### 1. Build text retrieval index
```bash
python index_docs.py --doc-dir docs --out-dir vector_db
```

### 2. Run multimodal RAG evaluation
```bash
python run_eval.py --examples TestSuite.jsonl --use-rag --vector-db vector_db --assets-dir docs/assets --out outputs/mm_rag_eval.csv --metrics-out outputs/mm_rag_metrics.csv
```

### 3. Run prompt sweep
```bash
python run_eval_prompt_sweep.py --examples TestSuite.jsonl --prompt-sweep --use-rag --vector-db vector_db --assets-dir docs/assets --out-prefix outputs/mm_
```

### 4. Compute cross-modal metrics
```bash
python cross_modal_eval.py --eval-csv outputs/mm_rag_eval.csv --out outputs/cross_modal_metrics.json
```

## Notes

- This package assumes your existing project already contains:
  - `prompts.py`
  - `models.py`
  - `tool_runner.py`
  - `project_embeddings.py`
  - `rag_config.py`
  - `retriever.py`
  - `vector_store.py`
  - `reranker.py`

- For document parsing:
  - PDF, OCR, or chart extraction can be preprocessed into text and stored in `docs/` or `docs/assets/`.
  - The multimodal parser consumes those sidecar outputs for retrieval.

- If you want stronger image understanding later, replace the lexical asset scorer with:
  - CLIP embeddings
  - image captioning
  - OCR pipeline
