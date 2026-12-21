"""Benchmarks, answer grading and distillation prompts.

Datasets come from the Hugging Face Hub; set HF_DATASETS_CACHE to reuse a local cache.
"""

from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import tempfile
from typing import Any

from datasets import load_dataset

SYSTEM_PROMPT_SUFFIX = (
    "\nSolve the problem accurately without redundant repetition, and put your final answer inside \\boxed{...}."
)
CODE_PROMPT = "Complete the following Python function. Return only clean Python code in a ```python``` block.\n\n"


# ---------------------------------------------------------------------------- grading
def extract_boxed_contents(text: str) -> list[str]:
    """Extracts contents of all `\\boxed{...}` occurrences supporting nested `{...}` braces."""
    results: list[str] = []
    needle = "\\boxed{"
    start = 0
    while True:
        idx = text.find(needle, start)
        if idx == -1:
            break
        pos = idx + len(needle)
        depth = 1
        buf = []
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
                buf.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    buf.append(ch)
            else:
                buf.append(ch)
            pos += 1
        if depth == 0:
            results.append("".join(buf).strip())
        start = pos
    return results


def parse_math_value(raw: str) -> tuple[float | None, str]:
    """Normalizes a raw math answer string (preserving tuple commas & LaTeX symbols) and parses
    a scalar float ONLY when the expression is genuinely a single numeric/fractional value.
    """
    s = raw.strip()
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\(?:mathrm|mathbf|left|right|!|;|:|\$)", "", s)
    s = s.replace("\\,", "").replace("$", "").strip()
    # Strip thousands separators inside numbers (e.g. 1,250 -> 1250) without touching tuple commas (3, 2)
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)
    if s.endswith("\\%"):
        s = s[:-2].strip()
    elif s.endswith("%"):
        s = s[:-1].strip()

    norm_str = re.sub(r"\s+", "", s)

    # Pure scalar number
    if re.fullmatch(r"[+\-]?\d+(?:\.\d+)?", norm_str):
        val = float(norm_str)
        return val, f"{val:.6g}"

    # Pure numeric \frac{a}{b}
    m_frac = re.fullmatch(r"([+\-]?)\s*\\frac\{\s*([+\-]?\d+(?:\.\d+)?)\s*\}\{\s*([+\-]?\d+(?:\.\d+)?)\s*\}", s)
    if m_frac:
        sign = -1.0 if m_frac.group(1) == "-" else 1.0
        num = float(m_frac.group(2))
        den = float(m_frac.group(3))
        if abs(den) > 1e-12:
            val = sign * (num / den)
            return val, f"{val:.6g}"

    # Pure numeric a/b
    m_slash = re.fullmatch(r"([+\-]?\d+(?:\.\d+)?)/([+\-]?\d+(?:\.\d+)?)", norm_str)
    if m_slash:
        num = float(m_slash.group(1))
        den = float(m_slash.group(2))
        if abs(den) > 1e-12:
            val = num / den
            return val, f"{val:.6g}"

    return None, norm_str


def extract_answer_candidate(text: str, *, is_gold: bool = False) -> tuple[float | None, str]:
    boxed = extract_boxed_contents(text)
    if boxed:
        return parse_math_value(boxed[-1])
    hashes = re.findall(r"####\s*([^\n]+)", text)
    if hashes:
        return parse_math_value(hashes[-1])
    if is_gold:
        return parse_math_value(text)
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if nums:
        val = float(nums[-1].replace(",", ""))
        return val, f"{val:.6g}"
    return None, ""


def grade_math_answer(pred_text: str, gold_answer: str) -> bool:
    gold_val, gold_norm = extract_answer_candidate(str(gold_answer), is_gold=True)
    pred_val, pred_norm = extract_answer_candidate(pred_text, is_gold=False)
    if gold_val is not None and pred_val is not None:
        tol = max(1e-3, 1e-4 * abs(gold_val))
        return abs(pred_val - gold_val) <= tol
    if gold_norm and pred_norm and gold_norm == pred_norm:
        return True
    return False


def extract_python_code(reply: str, prompt_header: str, entry_point: str) -> str:
    """Extracts Python implementation from a chat reply for HumanEval unit-test verification."""
    # Prefer fenced ```python ... ``` or ``` ... ``` block
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    candidate = blocks[-1].strip() if blocks else reply.strip()

    # If model wrote full `def <entry_point>` function, use it directly (prepend imports from prompt)
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", candidate):
        # Grab any leading imports from prompt_header not already in candidate
        imports = "\n".join(
            ln for ln in prompt_header.splitlines() if ln.startswith(("from ", "import "))
        )
        return (imports + "\n\n" + candidate) if imports else candidate

    # Otherwise treat candidate as function body appended to prompt_header
    indented = "\n".join(("    " + ln if ln.strip() and not ln.startswith((" ", "\t")) else ln) for ln in candidate.splitlines())
    return prompt_header.rstrip() + "\n" + indented + "\n"


def check_humaneval_solution(reply: str, item: dict[str, Any], timeout_s: float = 4.0) -> bool:
    code = extract_python_code(reply, item["prompt_raw"], item["entry_point"])
    harness = (
        f"{code}\n\n"
        f"{item['test']}\n\n"
        f"check({item['entry_point']})\n"
    )
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(harness)
            tmp_path = tf.name
        res = subprocess.run(
            [sys.executable, tmp_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------- held-out benchmarks
def benchmark_items(
    *, gsm8k: tuple[int, int] = (120, 500), math500: tuple[int, int] = (150, 350), humaneval: tuple[int, int] = (80, 84),
    seed: int = 1973,
) -> list[dict[str, Any]]:  # fmt: skip
    """(start, count) slices of GSM8K test, MATH-500 and HumanEval. Each item: suite, id, prompt, seed, grade(text).
    The defaults are the held-out split behind every number in the README."""
    items: list[dict[str, Any]] = []

    def math_item(suite: str, iid: str, question: str, answer: str, s: int) -> dict[str, Any]:
        return {"suite": suite, "id": iid, "prompt": question + SYSTEM_PROMPT_SUFFIX, "seed": s,
                "grade": lambda text: grade_math_answer(text, answer)}  # fmt: skip

    start, n = gsm8k
    if n:
        for i, row in enumerate(load_dataset("openai/gsm8k", "main", split=f"test[{start}:{start + n}]")):
            items.append(math_item("gsm8k", f"gsm8k_{start + i}", row["question"].strip(), row["answer"].split("####")[-1].strip(), seed + i))
    start, n = math500
    if n:
        for i, row in enumerate(load_dataset("HuggingFaceH4/MATH-500", split=f"test[{start}:{start + n}]")):
            items.append(math_item("math500", f"math500_{start + i}", str(row["problem"]).strip(), str(row["answer"]).strip(), seed + 500 + i))
    start, n = humaneval
    if n:
        for i, row in enumerate(load_dataset("openai/openai_humaneval", split=f"test[{start}:{start + n}]")):
            task = {"prompt_raw": row["prompt"], "test": row["test"], "entry_point": row["entry_point"]}
            items.append({"suite": "humaneval", "id": row["task_id"], "seed": seed + 1000 + i,
                          "prompt": f"{CODE_PROMPT}```python\n{row['prompt']}```",
                          "grade": lambda text, task=task: check_humaneval_solution(text, task)})  # fmt: skip
    return items


# ---------------------------------------------------------------------------- distillation prompts
def math_train_prompts(seed: int) -> list[str]:
    """Multi-step GSM8K train problems interleaved 1:1 with Hendrycks MATH train problems (all levels)."""
    rng = random.Random(seed)
    gsm = []
    for row in load_dataset("openai/gsm8k", "main", split="train"):
        ans = row["answer"].strip()
        n_steps = max(len(re.findall(r"<<[^>]+>>", ans)), ans.count("\n"))
        if len(ans) >= 170 or n_steps >= 3:  # skip one-liners: nothing to distill in a single short block
            gsm.append(row["question"].strip() + SYSTEM_PROMPT_SUFFIX)
    rng.shuffle(gsm)
    hendrycks = [row["problem"].strip() + SYSTEM_PROMPT_SUFFIX
                 for row in load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train")
                 if extract_boxed_contents(row["solution"])]  # fmt: skip
    rng.shuffle(hendrycks)
    out = []
    for i in range(max(len(gsm), len(hendrycks))):
        out += ([gsm[i]] if i < len(gsm) else []) + ([hendrycks[i]] if i < len(hendrycks) else [])
    return out


def distill_prompts(mix: str, seed: int) -> list[tuple[str, str]]:
    """(source, prompt) pairs. 'math': GSM8K + MATH. 'mix': 50% math, 35% MBPP code (disjoint from HumanEval),
    15% no_robots chat, interleaved in fixed 20-item cycles."""
    math = math_train_prompts(seed)
    if mix == "math":
        return [("math", p) for p in math]
    assert mix == "mix", mix
    rng = random.Random(seed + 13)
    code = []
    for split in ("train", "validation"):
        for i, row in enumerate(load_dataset("google-research-datasets/mbpp", "sanitized", split=split)):
            desc, sig = str(row["prompt"]).strip(), re.search(r"^(def\s+[A-Za-z_]\w*\s*\([^)]*\)\s*:)", str(row["code"]), re.M)
            code.append(f'{CODE_PROMPT}```python\n{sig.group(1)}\n    """{desc}"""\n```' if sig and i % 2 == 0
                        else f"{desc}\nReturn clean, self-contained Python code inside a ```python``` block.")  # fmt: skip
    rng.shuffle(code)
    chat = []
    for row in load_dataset("HuggingFaceH4/no_robots", split="train"):
        msgs = row.get("messages") or []
        if msgs and msgs[0].get("role") == "user" and 20 <= len(txt := str(msgs[0].get("content", "")).strip()) <= 900:
            chat.append(txt)
    rng.shuffle(chat)
    pools = {"m": ("math", math), "c": ("code", code), "g": ("chat", chat)}
    pattern, used, out = "mcmcmgmcmcmgmcmcmgmc", {"m": 0, "c": 0, "g": 0}, []
    while len(out) < 2000:
        for slot in pattern:
            src, pool = pools[slot]
            out.append((src, pool[used[slot] % len(pool)]))
            used[slot] += 1
    return out
