"""Answer extraction, normalization, voting, and scoring helpers."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from fractions import Fraction
from typing import Any, Dict, List, Optional

try:
    import sympy
    from sympy.parsing.latex import parse_latex
except Exception:  # pragma: no cover - optional dependency path
    sympy = None
    parse_latex = None


_WHITESPACE_RE = re.compile(r"\s+")
_BOXED_RE = re.compile(r"(?:\\boxed|boxed)\s*\{", flags=re.IGNORECASE)
_JSON_ANSWER_RE = re.compile(
    r'["\']answer["\']\s*[:=]\s*["\']?\(?([A-Za-z])\)?["\']?',
    flags=re.IGNORECASE,
)
_DEGREE_WORD_RE = re.compile(r"\bdegrees?\b|\bdeg\.?\b", flags=re.IGNORECASE)


def _normalize_unicode(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value or ""))


def extract_boxed_answer_text(value: Any) -> str:
    text = _normalize_unicode(value).strip()
    if not text:
        return ""

    matches = list(_BOXED_RE.finditer(text))
    extracted = ""
    for match in matches:
        brace_start = match.end() - 1
        depth = 0
        for idx in range(brace_start, len(text)):
            char = text[idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[brace_start + 1 : idx].strip()
                    if candidate:
                        extracted = candidate
                    break
    return extracted


def extract_json_answer_letter(value: Any) -> str:
    text = _normalize_unicode(value)
    if not text:
        return ""
    match = _JSON_ANSWER_RE.search(text)
    if match is None:
        return ""
    return match.group(1).strip().upper()


def extract_answer_anchor_text(value: Any) -> str:
    text = _normalize_unicode(value).strip()
    if not text:
        return ""

    anchor_patterns = (
        r"(?:^|\b)(?:the\s+)?final\s+answer\s*(?:is|:)\s*(.+)$",
        r"(?:^|\b)answer\s*(?:is|:)\s*(.+)$",
    )
    for raw_line in reversed(text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        for pattern in anchor_patterns:
            match = re.search(pattern, line, flags=re.IGNORECASE)
            if match is not None:
                candidate = match.group(1).strip().strip("`$ ")
                if candidate:
                    return candidate
    return ""


def extract_final_answer(
    value: Any,
    task_type: str = "math_open",
) -> str:
    text = _normalize_unicode(value).strip()
    if not text:
        return ""

    normalized_task_type = str(task_type or "math_open").strip().lower()
    if normalized_task_type in {"multiple_choice", "mcq", "choice"}:
        return (
            extract_json_answer_letter(text)
            or extract_answer_anchor_text(text)
            or text
        ).strip()

    return (
        extract_boxed_answer_text(text)
        or extract_answer_anchor_text(text)
        or text
    ).strip()


def _strip_math_delimiters(text: str) -> str:
    candidate = text.strip()
    if candidate.startswith("$") and candidate.endswith("$") and len(candidate) >= 2:
        candidate = candidate[1:-1].strip()
    if candidate.startswith(r"\(") and candidate.endswith(r"\)"):
        candidate = candidate[2:-2].strip()
    if candidate.startswith(r"\[") and candidate.endswith(r"\]"):
        candidate = candidate[2:-2].strip()
    return candidate


def _strip_angle_units(text: str) -> str:
    candidate = text
    candidate = candidate.replace(r"^\circ", "")
    candidate = candidate.replace(r"\circ", "")
    candidate = candidate.replace("°", "")
    candidate = _DEGREE_WORD_RE.sub("", candidate)
    return candidate


def _unwrap_outer_brackets(text: str) -> str:
    candidate = text.strip()
    bracket_pairs = [("(", ")"), ("[", "]"), ("{", "}")]
    changed = True
    while changed and len(candidate) >= 2:
        changed = False
        for left, right in bracket_pairs:
            if candidate.startswith(left) and candidate.endswith(right):
                depth = 0
                balanced = True
                for idx, char in enumerate(candidate):
                    if char == left:
                        depth += 1
                    elif char == right:
                        depth -= 1
                        if depth == 0 and idx != len(candidate) - 1:
                            balanced = False
                            break
                if balanced:
                    candidate = candidate[1:-1].strip()
                    changed = True
                    break
    return candidate


def canonicalize_math_text(value: Any) -> str:
    text = extract_final_answer(value, task_type="math_open")
    if not text:
        return ""

    candidate = _strip_math_delimiters(text)
    candidate = candidate.replace("\u2212", "-")
    candidate = candidate.replace("\u00d7", "*")
    candidate = candidate.replace("\u00f7", "/")
    candidate = candidate.replace("−", "-")
    candidate = candidate.replace("—", "-")
    candidate = candidate.replace("–", "-")
    candidate = candidate.replace("\n", " ").replace("\t", " ")
    candidate = candidate.replace(r"\left", "").replace(r"\right", "")
    candidate = candidate.replace(r"\!", "")
    candidate = candidate.replace(r"\,", "")
    candidate = candidate.replace(r"\;", "")
    candidate = candidate.replace(r"\:", "")
    candidate = candidate.replace(r"\ ", "")
    candidate = candidate.replace(r"\dfrac", r"\frac")
    candidate = candidate.replace(r"\tfrac", r"\frac")
    candidate = candidate.strip().strip("`'\"")
    candidate = _unwrap_outer_brackets(candidate)
    candidate = _strip_angle_units(candidate)
    candidate = _WHITESPACE_RE.sub("", candidate)
    return candidate.lower()


def normalize_multiple_choice_answer(value: Any) -> str:
    text = extract_final_answer(value, task_type="multiple_choice").strip()
    if not text:
        return ""
    if len(text) == 1 and text.isalpha():
        return text.lower()
    text = _normalize_unicode(text)
    candidates = re.findall(r"\b([A-E])\b", text, flags=re.IGNORECASE)
    if candidates:
        return candidates[-1].lower()
    return text.lower().strip()


def normalize_answer(value: Any, task_type: str = "math_open") -> str:
    normalized_task_type = str(task_type or "math_open").strip().lower()
    if normalized_task_type in {"multiple_choice", "mcq", "choice"}:
        return normalize_multiple_choice_answer(value)
    return canonicalize_math_text(value)


def postprocess_completion_for_prompt(value: Any, prompt_style: str = "") -> str:
    text = _normalize_unicode(value).strip()
    if not text:
        return ""

    normalized_prompt_style = str(prompt_style or "").strip().lower()
    if normalized_prompt_style != "direct_answer_boxed":
        return text

    boxed = extract_boxed_answer_text(text)
    if boxed:
        return rf"\boxed{{{boxed}}}"

    anchor = extract_answer_anchor_text(text)
    if anchor:
        return anchor

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return text

    last_line = lines[-1].strip().strip("`$ ")
    if last_line and len(last_line) <= 120:
        return last_line
    return text


def _split_top_level_commas(text: str) -> List[str]:
    items: List[str] = []
    depth = 0
    start = 0
    for idx, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            items.append(text[start:idx].strip())
            start = idx + 1
    items.append(text[start:].strip())
    return [item for item in items if item]


def _latex_fraction_to_plain(text: str) -> str:
    candidate = text
    pattern = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    previous = None
    while previous != candidate:
        previous = candidate
        candidate = pattern.sub(r"(\1)/(\2)", candidate)
    return candidate


def _try_fraction(value: str) -> Optional[Fraction]:
    candidate = value.strip()
    if not candidate:
        return None
    candidate = _latex_fraction_to_plain(candidate)
    candidate = candidate.replace(" ", "")
    if candidate.endswith("%"):
        base = _try_fraction(candidate[:-1])
        if base is None:
            return None
        return base / 100
    try:
        return Fraction(candidate)
    except Exception:
        return None


def _try_float(value: str) -> Optional[float]:
    candidate = value.strip()
    if not candidate:
        return None
    fraction = _try_fraction(candidate)
    if fraction is not None:
        return float(fraction)
    try:
        return float(candidate)
    except Exception:
        return None


def _try_sympy_equivalence(pred: str, gt: str) -> Optional[bool]:
    if sympy is None:
        return None

    plain_pred = _latex_fraction_to_plain(pred)
    plain_gt = _latex_fraction_to_plain(gt)
    try:
        pred_expr = sympy.sympify(plain_pred)
        gt_expr = sympy.sympify(plain_gt)
        return bool(sympy.simplify(pred_expr - gt_expr) == 0)
    except Exception:
        pass

    if parse_latex is None:
        return None

    try:
        pred_expr = parse_latex(pred)
        gt_expr = parse_latex(gt)
        return bool(sympy.simplify(pred_expr - gt_expr) == 0)
    except Exception:
        return None


def math_answers_equal(prediction: Any, ground_truth: Any) -> bool:
    pred = canonicalize_math_text(prediction)
    gt = canonicalize_math_text(ground_truth)
    if not pred or not gt:
        return False
    if pred == gt:
        return True

    pred_items = _split_top_level_commas(pred)
    gt_items = _split_top_level_commas(gt)
    if len(pred_items) > 1 or len(gt_items) > 1:
        if len(pred_items) != len(gt_items):
            return False
        return all(math_answers_equal(left, right) for left, right in zip(pred_items, gt_items))

    pred_float = _try_float(pred)
    gt_float = _try_float(gt)
    if pred_float is not None and gt_float is not None:
        return math.isclose(pred_float, gt_float, rel_tol=1e-9, abs_tol=1e-9)

    sympy_result = _try_sympy_equivalence(pred, gt)
    if sympy_result is not None:
        return sympy_result

    return False


def answers_equal(
    prediction: Any,
    ground_truth: Any,
    task_type: str = "math_open",
) -> bool:
    normalized_task_type = str(task_type or "math_open").strip().lower()
    if normalized_task_type in {"multiple_choice", "mcq", "choice"}:
        return normalize_multiple_choice_answer(prediction) == normalize_multiple_choice_answer(
            ground_truth
        )
    return math_answers_equal(prediction, ground_truth)


def score_answer(
    prediction: Any,
    ground_truth: Any,
    task_type: str = "math_open",
) -> float:
    return 1.0 if answers_equal(prediction, ground_truth, task_type=task_type) else 0.0


def majority_vote(
    raw_answers: List[str],
    task_type: str = "math_open",
) -> Dict[str, Any]:
    extracted_answers = [
        extract_final_answer(answer, task_type=task_type)
        for answer in raw_answers
    ]
    normalized_answers = [
        normalize_answer(answer, task_type=task_type)
        for answer in extracted_answers
    ]

    answer_counts: Counter[str] = Counter()
    first_seen_index: Dict[str, int] = {}
    raw_by_normalized: Dict[str, str] = {}
    for idx, (extracted, normalized) in enumerate(zip(extracted_answers, normalized_answers)):
        key = normalized or canonicalize_math_text(extracted) or extracted.strip().lower()
        answer_counts[key] += 1
        if key not in first_seen_index:
            first_seen_index[key] = idx
            raw_by_normalized[key] = extracted

    if not answer_counts:
        return {
            "selected_answer": "",
            "selected_normalized_answer": "",
            "selected_raw_answer": "",
            "answer_counts": {},
            "selected_count": 0,
            "majority_ratio": 0.0,
            "is_tie": False,
            "extracted_answers": extracted_answers,
            "normalized_answers": normalized_answers,
        }

    ranked_answers = sorted(
        answer_counts.items(),
        key=lambda item: (-item[1], first_seen_index[item[0]], item[0]),
    )
    selected_key, selected_count = ranked_answers[0]
    is_tie = (
        len(ranked_answers) > 1 and ranked_answers[1][1] == selected_count
    )

    return {
        "selected_answer": raw_by_normalized.get(selected_key, ""),
        "selected_normalized_answer": selected_key,
        "selected_raw_answer": raw_answers[first_seen_index[selected_key]],
        "answer_counts": dict(
            sorted(
                answer_counts.items(),
                key=lambda item: (-item[1], first_seen_index[item[0]], item[0]),
            )
        ),
        "selected_count": selected_count,
        "majority_ratio": selected_count / max(1, len(raw_answers)),
        "is_tie": is_tie,
        "extracted_answers": extracted_answers,
        "normalized_answers": normalized_answers,
    }


def maybe_parse_json(text: Any) -> Optional[Dict[str, Any]]:
    candidate = _normalize_unicode(text).strip()
    if not candidate:
        return None
    try:
        parsed = json.loads(candidate)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None
