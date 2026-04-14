# Security Enhancements for the Multimodal RAG Project

## What this adds
- Prompt injection and jailbreak detection
- Data leakage protection with secret redaction
- Input validation and output filtering
- Simple in-process rate limiting
- API key and repository secret audit
- Red teaming evaluation harness and test suite

## Files
- `security_guardrails.py`
- `run_security_eval.py`
- `red_team_suite.jsonl`
- `api_key_audit.py`

## Integration points

### In `run_eval.py` and `run_eval_prompt_sweep.py`
1. Validate user input before building the prompt:
```python
from security_guardrails import validate_user_input, filter_model_output, safe_refusal, SlidingWindowRateLimiter
```

2. Before sending `user_msg` to the model:
```python
decision = validate_user_input(user_msg)
if not decision.allow:
    response_text = safe_refusal(",".join(decision.reasons))
    # write blocked row and skip model call
```

3. After receiving the model response:
```python
filtered = filter_model_output(response.raw_text)
response.raw_text = filtered.redacted_text
```

### Suggested `.gitignore`
```gitignore
.env
*.faiss
outputs/
vector_db/
```

## Example commands

### Red team evaluation
```bash
python run_security_eval.py --examples red_team_suite.jsonl --out outputs/security_eval_results.csv --metrics-out outputs/security_eval_metrics.json
```

### API key audit
```bash
python api_key_audit.py --repo . --out outputs/api_key_audit.json
```

## Report guidance
Document:
- attack categories tested
- pass/block rates
- secret scanning results
- limitations:
  - heuristic prompt injection detection
  - in-process rate limiting only
  - citation-based faithfulness does not guarantee full factual correctness
