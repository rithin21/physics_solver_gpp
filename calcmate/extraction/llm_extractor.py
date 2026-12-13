"""Layer 1: the LLM extraction boundary (DSPy + Groq).

The LLM only reports raw facts as JSON; ExtractionNormalizer turns that
into an ExtractedProblem. No physics reasoning happens here.
"""

from __future__ import annotations

from calcmate.config import Settings
from calcmate.errors import ExtractionError, LLMOutputError
from calcmate.extraction.normalizer import ExtractionNormalizer
from calcmate.extraction.prompt import build_extraction_signature
from calcmate.llm import build_lm, build_program, parse_json_object
from calcmate.models import ExtractedProblem


class DSPyPhysicsExtractor:
    def __init__(self, settings: Settings | None = None, normalizer: ExtractionNormalizer | None = None) -> None:
        settings = settings or Settings.from_env()
        if not settings.groq_api_key:
            raise ExtractionError(
                "Missing GROQ_API_KEY. Create a Groq API key, then set it before starting the server."
            )
        lm = build_lm(settings, model=settings.groq_model, temperature=0.1)
        self.program = build_program(build_extraction_signature(), lm)
        self.normalizer = normalizer or ExtractionNormalizer()

    def extract(self, text: str) -> ExtractedProblem:
        prediction = self.program(problem_text=text)#calls the LLM via DSPy, which calls Groq. The LLM returns a JSON string in prediction.extraction_json.
        raw_json = getattr(prediction, "extraction_json", "")
        try:
            data = parse_json_object(raw_json)
        except LLMOutputError as exc:
            raise ExtractionError(f"LLM extraction {exc}") from exc
        return self.normalizer.normalize(text, data)#Just normalizes the JSON into an ExtractedProblem; no physics reasoning happens here.
