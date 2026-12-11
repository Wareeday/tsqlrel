"""Resumable SQL generation with pluggable backends.

Backends
  hf    : Hugging Face transformers (GPU; Kaggle/Colab). Greedy + N sampled candidates, log-probs.
  mock  : deterministic fake model used ONLY for tests/synthetic runs (outputs are SYNTHETIC).

Generation reads prompt files only (never gold SQL). Output: one JSON line per question,
appended as soon as it is finished, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .data import append_jsonl, read_jsonl
from .prompts import chat_messages

_SQL_BLOCK = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    """Pull one SQL statement out of a model response."""
    if not text:
        return ""
    m = _SQL_BLOCK.search(text)
    if m:
        sql = m.group(1).strip()
    else:
        m2 = re.search(r"\b(select|with)\b.*", text, re.S | re.I)
        sql = m2.group(0).strip() if m2 else text.strip()
    sql = sql.split(";")[0].strip()
    return re.sub(r"\s+", " ", sql)


@dataclass
class GenOutput:
    greedy_sql: str
    greedy_logprob_mean: float | None = None
    greedy_logprob_min: float | None = None
    samples: list[str] = field(default_factory=list)
    n_tokens: int = 0
    seconds: float = 0.0


class Backend(Protocol):
    name: str
    def generate_one(self, prompt: str, n_samples: int, qid: str) -> GenOutput: ...


class HFBackend:
    """Transformers backend. Install with `pip install -e .[llm]` on a GPU machine."""

    def __init__(self, model_name: str, revision: str | None = None, dtype: str = "float16",
                 max_new_tokens: int = 256, temperature: float = 0.7, top_p: float = 0.95,
                 load_in_4bit: bool = False, seed: int = 0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model_name
        self.max_new_tokens, self.temperature, self.top_p, self.seed = max_new_tokens, temperature, top_p, seed
        self.tok = AutoTokenizer.from_pretrained(model_name, revision=revision)
        kw = dict(revision=revision, device_map="auto")
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["torch_dtype"] = getattr(torch, dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kw).eval()
        try:
            from huggingface_hub import model_info
            self.resolved_revision = model_info(model_name, revision=revision).sha
        except Exception:
            self.resolved_revision = revision or "unknown"

    def _ids(self, prompt: str):
        text = self.tok.apply_chat_template(chat_messages(prompt), tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt").to(self.model.device)

    def generate_one(self, prompt: str, n_samples: int, qid: str) -> GenOutput:
        torch = self.torch
        t0 = time.time()
        enc = self._ids(prompt)
        plen = enc["input_ids"].shape[1]
        with torch.no_grad():
            g = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                    return_dict_in_generate=True, output_scores=True,
                                    pad_token_id=self.tok.eos_token_id)
            trans = self.model.compute_transition_scores(g.sequences, g.scores, normalize_logits=True)[0]
        gen_ids = g.sequences[0, plen:]
        lp = trans[: len(gen_ids)].float().cpu().tolist()
        text = self.tok.decode(gen_ids, skip_special_tokens=True)
        samples = []
        if n_samples > 0:
            import hashlib
            torch.manual_seed(int(hashlib.sha256(f'{self.seed}|{qid}'.encode()).hexdigest()[:8], 16))
            with torch.no_grad():
                s = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=True,
                                        temperature=self.temperature, top_p=self.top_p,
                                        num_return_sequences=n_samples, pad_token_id=self.tok.eos_token_id)
            samples = [extract_sql(self.tok.decode(row[plen:], skip_special_tokens=True)) for row in s]
        return GenOutput(greedy_sql=extract_sql(text),
                         greedy_logprob_mean=float(sum(lp) / max(1, len(lp))) if lp else None,
                         greedy_logprob_min=float(min(lp)) if lp else None,
                         samples=samples, n_tokens=len(lp), seconds=time.time() - t0)


def run_generation(prompt_file: str | Path, out_file: str | Path, backend, n_samples: int = 5,
                   limit: int | None = None, log_every: int = 25) -> int:
    """Generate for every prompt not already present in ``out_file``. Returns number newly generated."""
    rows = read_jsonl(prompt_file)
    if limit:
        rows = rows[:limit]
    done = set()
    if Path(out_file).exists():
        done = {r["qid"] for r in read_jsonl(out_file)}
    todo = [r for r in rows if r["qid"] not in done]
    try:
        from tqdm import tqdm
        it = tqdm(todo, desc=f"generate[{Path(prompt_file).stem}]")
    except Exception:
        it = todo
    for i, r in enumerate(it):
        o = backend.generate_one(r["prompt"], n_samples, r["qid"])
        append_jsonl(out_file, {
            "qid": r["qid"], "db_id": r["db_id"], "family": r["family"], "question": r["question"],
            "model": backend.name, "greedy_sql": o.greedy_sql, "samples": o.samples,
            "logprob_mean": o.greedy_logprob_mean, "logprob_min": o.greedy_logprob_min,
            "n_tokens": o.n_tokens, "seconds": o.seconds, "n_calls": 1 + (1 if n_samples else 0),
            "n_sequences": 1 + n_samples})
    return len(todo)
