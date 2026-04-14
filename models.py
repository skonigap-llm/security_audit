import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelResponse:
    model: str
    raw_text: str
    parsed: Optional[dict]
    latency_s: float
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    error: Optional[str] = None
    est_cost_usd: Optional[float] = None


class OpenAIClient:
    def __init__(self, model: str = "gpt-5-mini"):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = model

    def generate(self, system: str, user: str, temperature: float = 0):
        start = time.time()

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
            )

            text = resp.choices[0].message.content or ""

            return ModelResponse(
                model=self.model,
                raw_text=text,
                parsed=None,
                latency_s=time.time() - start,
                input_tokens=getattr(resp.usage, "prompt_tokens", None),
                output_tokens=getattr(resp.usage, "completion_tokens", None),
            )

        except Exception as e:
            return ModelResponse(
                model=self.model,
                raw_text="",
                parsed=None,
                latency_s=time.time() - start,
                error=str(e),
            )


class AnthropicClient:
    def __init__(self, model: str = "claude-haiku-4-5"):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def generate(self, system: str, user: str, temperature: float = 0):
        start = time.time()

        try:
            resp = self.client.messages.create(
                model=self.model,
                system=system,
                messages=[{"role": "user", "content": user}],
                temperature=temperature,
                max_tokens=800,
            )

            text = ""
            if resp.content and len(resp.content) > 0:
                text = getattr(resp.content[0], "text", "") or ""

            return ModelResponse(
                model=self.model,
                raw_text=text,
                parsed=None,
                latency_s=time.time() - start,
                input_tokens=getattr(getattr(resp, "usage", None), "input_tokens", None),
                output_tokens=getattr(getattr(resp, "usage", None), "output_tokens", None),
            )

        except Exception as e:
            return ModelResponse(
                model=self.model,
                raw_text="",
                parsed=None,
                latency_s=time.time() - start,
                error=str(e),
            )


class GeminiClient:
    def __init__(self, model: str = "gemini-2.5-flash"):
        import os
        import google.generativeai as genai

        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        self.model_name = model
        self.model = genai.GenerativeModel(model)

    def generate(self, system: str, user: str, temperature: float = 0):
        start = time.time()

        try:
            prompt = system + "\n\n" + user
            resp = self.model.generate_content(prompt)

            return ModelResponse(
                model=self.model_name,
                raw_text=getattr(resp, "text", "") or "",
                parsed=None,
                latency_s=time.time() - start,
            )

        except Exception as e:
            return ModelResponse(
                model=self.model_name,
                raw_text="",
                parsed=None,
                latency_s=time.time() - start,
                error=str(e),
            )