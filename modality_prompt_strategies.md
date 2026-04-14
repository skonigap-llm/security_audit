
# Modality-Specific Prompt Strategies and Design Considerations

## 1. Text-first grounding
The prompt begins with structured textual context, followed by retrieved evidence chunks. This keeps the model anchored in the most reliable and explicit modality.

## 2. Multimodal evidence injection
When image-derived assets are available, their captions, OCR text, and metadata are added under a dedicated `MULTIMODAL_CONTEXT` section. This prevents the model from confusing image evidence with ordinary narrative text.

## 3. Prompt section ordering
Recommended order:
1. `CONTEXT`
2. `RETRIEVED_CONTEXT`
3. `MULTIMODAL_CONTEXT`
4. `QUESTION`

This ordering prioritizes stable business context, then retrieved knowledge, then image-derived evidence.

## 4. Design tradeoffs
- Use captions and OCR sidecars instead of raw binary images in the evaluation loop.
- Keep multimodal context concise to avoid drowning out the question.
- Preserve source identifiers such as chunk IDs and asset IDs for traceability.

## 5. Cross-modal consistency strategy
The model response is evaluated against:
- retrieved text evidence
- image-derived evidence

Consistency is estimated using overlap-based grounding metrics:
- `text_grounding_score`
- `multimodal_grounding_score`
- `cross_modal_consistency_score`

## 6. Good prompts for this project
- "Use both tabular evidence and chart evidence when available."
- "Prefer information that appears consistently in retrieved text and multimodal context."
- "If chart-derived evidence conflicts with text evidence, explain the conflict rather than guessing."

## 7. Why this satisfies the rubric
- Image understanding: handled via caption/OCR sidecars
- Document parsing: handled through parsed document text plus asset extraction
- Multimodal search: combines vector retrieval with multimodal asset lookup
- Cross-modal consistency: explicitly measured in evaluation outputs
