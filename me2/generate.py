"""S5: answer generation (online step 5).

Qwen3-VL is prompted with the original (image, question), the SEAP matrix
(S4), the retrieved text evidence, and reference images when available.
Generation is greedy (temperature 0). The prompt explicitly asks the model to
cite the matrix attributes it used, giving the interpretable, evidence-grounded
answer chain the thesis claims.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any

from me2_config import GEN_TEMPERATURE, GEN_MAX_NEW_TOKENS

GEN_PROMPT = """Answer the question about the image using ONLY the retrieved knowledge below.

Question: {question}

{seap}

{evidence}

Rules:
1. Ground every factual claim in the matrix or evidence above; if they do not
   contain the answer, answer from the image alone and say so briefly.
2. Answer concisely: give the final answer first, then one line
   "Evidence: <attributes/snippets used>".
3. If the question asks for multiple entities, separate answers with ";".

Final answer:"""


def generate_answer(eng, question: str, image, seap: Dict[str, Any],
                    seap_text: str, sections: List[dict],
                    reference_images: Optional[List[Any]] = None) -> Dict[str, Any]:
    """Produce the final answer dict {answer, evidence_line, raw}."""
    evidence_txt = "\n".join(
        f"[{i}] ({s.get('title') or 'section'}) {s['text'][:400]}"
        for i, s in enumerate(sections[:6])
    ) or "(no text snippets retrieved)"
    prompt = GEN_PROMPT.format(question=question, seap=seap_text, evidence=evidence_txt)
    images = [image] + list(reference_images or [])
    raw = eng.chat(prompt, images=images, max_new_tokens=GEN_MAX_NEW_TOKENS,
                   temperature=GEN_TEMPERATURE)
    answer, evidence_line = _split_answer(raw)
    return {"answer": answer, "evidence_line": evidence_line, "raw": raw,
            "matrix": seap}


def _split_answer(raw: str) -> tuple:
    """Split 'answer' from the trailing 'Evidence:' line."""
    txt = raw.strip()
    low = txt.lower()
    idx = low.rfind("evidence:")
    if idx > 0:
        return txt[:idx].strip(" -\n"), txt[idx + len("evidence:"):].strip()
    return txt, ""


def short_answer_for_scoring(answer: str, max_len: int = 120) -> str:
    """Strip trailing commentary so EM/F1 compare the answer span itself."""
    txt = answer.split("\n")[0].strip()
    if len(txt) > max_len:
        txt = txt[:max_len].rsplit(" ", 1)[0]
    return txt
