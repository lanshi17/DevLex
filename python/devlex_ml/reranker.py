"""Optional rerankers for DevLex hybrid retrieval.

Supported backends:
  - `Qwen3Reranker`: Qwen3-Reranker causal-LM yes/no logit reranker
    (e.g. `Qwen/Qwen3-Reranker-0.6B`).
  - `CrossEncoderReranker`: sequence-classification cross-encoders
    (e.g. `BAAI/bge-reranker-v2-m3`).
"""

from __future__ import annotations

import torch
from transformers import AutoConfig
from transformers import AutoModelForCausalLM
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_RERANKER_INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"


class CrossEncoderReranker:
    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str | torch.device | None = None,
        max_length: int = 512,
    ) -> None:
        self.model_name = str(model_name_or_path)
        self.max_length = int(max_length)
        self.device = (
            torch.device(device)
            if device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.bos_token
        load_kwargs = {}
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            load_kwargs["dtype"] = torch.bfloat16
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, **load_kwargs
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def score(self, query: str, passages: list[str], *, batch_size: int = 16) -> list[float]:
        if not passages:
            return []
        scores: list[float] = []
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        for start in range(0, len(passages), batch_size):
            pairs = [[query, passage] for passage in passages[start : start + batch_size]]
            encoded = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = self.model(**encoded).logits
            logits = logits.float().cpu()
            if logits.ndim == 1:
                batch_scores = logits
            elif logits.shape[-1] == 1:
                batch_scores = logits[:, 0]
            elif logits.shape[-1] == 2:
                batch_scores = logits[:, 1] - logits[:, 0]
            else:
                batch_scores = logits[:, -1]
            scores.extend(float(x) for x in batch_scores.tolist())
        return scores


class Qwen3Reranker:
    """Causal-LM reranker scoring the probability of the `yes` token.

    Follows the official Qwen3-Reranker prompt/logit recipe:
    score = softmax([logit("no"), logit("yes")])[1].
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str | torch.device | None = None,
        max_length: int = 8192,
        instruct: str | None = None,
    ) -> None:
        self.model_name = str(model_name_or_path)
        self.instruct = instruct or DEFAULT_RERANKER_INSTRUCT
        self.max_length = int(max_length)
        self.device = (
            torch.device(device)
            if device
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.bos_token
        self.true_id = int(self.tokenizer.convert_tokens_to_ids("yes"))
        self.false_id = int(self.tokenizer.convert_tokens_to_ids("no"))
        load_kwargs = {}
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            load_kwargs["dtype"] = torch.bfloat16
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **load_kwargs).to(self.device)
        self.model.eval()
        prefix = (
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the "
            "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
            "<|im_end|>\n<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n thinking\n\n</think>\n\n"
        self.prefix_ids = list(self.tokenizer.encode(prefix, add_special_tokens=False))
        self.suffix_ids = list(self.tokenizer.encode(suffix, add_special_tokens=False))

    @torch.no_grad()
    def score(self, query: str, passages: list[str], *, batch_size: int = 8) -> list[float]:
        if not passages:
            return []
        doc_budget = max(1, self.max_length - len(self.prefix_ids) - len(self.suffix_ids))
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        scores: list[float] = []
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        for start in range(0, len(passages), batch_size):
            rows: list[list[int]] = []
            for passage in passages[start : start + batch_size]:
                text = f"<Instruct>: {self.instruct}\n<Query>: {query}\n<Document>: {passage}"
                doc_ids = list(
                    self.tokenizer.encode(
                        text,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=doc_budget,
                    )
                )
                rows.append(self.prefix_ids + doc_ids + self.suffix_ids)
            width = max(len(row) for row in rows)
            input_ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long)
            attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
            for i, row in enumerate(rows):
                input_ids[i, width - len(row) :] = torch.tensor(row, dtype=torch.long)
                attention_mask[i, width - len(row) :] = 1
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :]
            logits = logits.float().cpu()
            logits = torch.stack([logits[:, self.false_id], logits[:, self.true_id]], dim=1)
            probs = torch.softmax(logits, dim=1)[:, 1]
            scores.extend(float(x) for x in probs.tolist())
        return scores


def load_reranker(
    model_name_or_path: str,
    *,
    device: str | torch.device | None = None,
    max_length: int | None = None,
    instruct: str | None = None,
):
    config = AutoConfig.from_pretrained(str(model_name_or_path))
    architectures = [str(a) for a in (getattr(config, "architectures", None) or [])]
    is_causal_lm = any(
        name.endswith("ForCausalLM") or name.endswith("ForConditionalGeneration")
        for name in architectures
    )
    if is_causal_lm:
        return Qwen3Reranker(
            model_name_or_path,
            device=device,
            max_length=max_length or 8192,
            instruct=instruct,
        )
    return CrossEncoderReranker(
        model_name_or_path,
        device=device,
        max_length=max_length or 512,
    )
