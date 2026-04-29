"""Parity test: OpenRLHF's gopo-style RM input builder must produce
byte-identical input_ids/attention_mask to gopo's score_rollouts for the same
(prompt_messages, completion_text) fixture.

This is the load-bearing contract for the port. If the RM sees different
token-ids under the two trainers, step-0 reward diverges and any "GRPO vs PPO,
algorithm only" comparison becomes a reward-confound rather than an algorithm
comparison.

Path A (reference): the relevant portion of gopo's score_rollouts inlined
verbatim from /root/gopo/src/open_r1/utils/rm_input.py:88-150 — we can't
import open_r1 here because no single conda env has both trl (gopo's runtime
dep) and openrlhf installed cleanly. The inline copy is the single source of
truth for "what the RM sees" and must be kept in sync with that file by hand
if it ever changes (the docstring in rm_input.py explicitly forbids silent
drift).

Path B (under test): openrlhf RemoteExperienceMaker._build_rm_inputs, called
as an unbound method against a stub `self` so we don't need Ray or model
weights.

Tokenizer is a pure-Python character-level shim — same shim shape gopo uses
in tests/test_ppo_rm_input_matches_grpo.py — so the test runs CPU-only with
no HF cache or network dependence.
"""

from __future__ import annotations

import types
import unittest

import torch


SYSTEM_PROMPT = "Summarize the following text in 100 words or less"
USER_PROMPT_A = "Source text 1"
USER_PROMPT_B = "Source text 2"
COMPLETION_A = "This is summary A."
COMPLETION_B = "Another summary B."


class _CharTokenizerShim:
    """Character-level tokenizer with the surface gopo and OpenRLHF call.

    Provides:
      - apply_chat_template(messages, tokenize=False, ...)
      - batch_decode(ids, skip_special_tokens=True)
      - __call__(text=..., return_tensors='pt', padding=True, padding_side='left',
                 add_special_tokens=False)

    Same chat-template layout as the Qwen3 stubs in gopo's existing test so we
    can assert structural invariants if needed.
    """

    name_or_path = "Qwen/Qwen3-1.7B"
    pad_token_id = 0
    eos_token_id = 1

    def __init__(self):
        # Reserve 0 for pad, 1 for an eos-like sentinel so skip_special_tokens
        # has something to strip if a test wants to exercise it.
        self._char_to_id = {"<PAD>": 0, "<EOS>": 1}
        self._id_to_char = {0: "", 1: ""}

    def _enc_char(self, ch: str) -> int:
        if ch not in self._char_to_id:
            new_id = len(self._char_to_id)
            self._char_to_id[ch] = new_id
            self._id_to_char[new_id] = ch
        return self._char_to_id[ch]

    def encode(self, text: str) -> list[int]:
        return [self._enc_char(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            i = int(i)
            if skip_special_tokens and i in (self.pad_token_id, self.eos_token_id):
                continue
            out.append(self._id_to_char.get(i, ""))
        return "".join(out)

    def batch_decode(self, ids_tensor, skip_special_tokens=True):
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in ids_tensor]

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=False,
        **kwargs,
    ):
        assert tokenize is False, "shim only supports tokenize=False"
        chunks = []
        for msg in conversation:
            chunks.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
        return "".join(chunks)

    def __call__(
        self,
        text=None,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        add_special_tokens=False,
        **_,
    ):
        ids_per_row = [self.encode(t) for t in text]
        max_len = max(len(row) for row in ids_per_row)
        input_ids = torch.full((len(ids_per_row), max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, row in enumerate(ids_per_row):
            pad_n = max_len - len(row)
            if padding_side == "left":
                input_ids[i, pad_n:] = torch.tensor(row)
                attention_mask[i, pad_n:] = 1
            else:
                input_ids[i, : len(row)] = torch.tensor(row)
                attention_mask[i, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _build_completion_tensor(tok, completions):
    """Right-pad per-row encoded completions to a common length, mimicking
    vLLM's padded completion_ids tensor.
    """
    rows = [tok.encode(c) for c in completions]
    max_len = max(len(r) for r in rows)
    out = torch.full((len(rows), max_len), tok.pad_token_id, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r)
    return out


def _gopo_reference_rm_inputs(actor_tokenizer, rm_tokenizer, prompts, completion_ids):
    """Inlined verbatim from /root/gopo/src/open_r1/utils/rm_input.py:88-150.

    Builds the (input_ids, attention_mask) the RM would see under gopo's
    score_rollouts for the same (prompts, completion_ids) fixture.

    Keep this in sync with score_rollouts by hand — its docstring explicitly
    forbids silent drift between trainers.
    """
    completions_text = actor_tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

    is_conversational_input = (
        len(prompts) > 0
        and isinstance(prompts[0], list)
        and len(prompts[0]) > 0
        and isinstance(prompts[0][0], dict)
        and "role" in prompts[0][0]
    )
    if is_conversational_input:
        # gopo mutates `prompts` here (.pop()). Mirror that mutation on a copy.
        prompts = [list(p) for p in prompts]
        completions = []
        for prompt, completion in zip(prompts, completions_text):
            bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
            completions.append([{"role": "assistant", "content": bootstrap + completion}])
        # Match data_utils.apply_chat_template's "messages"-keyed branch:
        #   tokenizer.apply_chat_template(example["messages"], tools=tools, tokenize=False)
        texts = [
            rm_tokenizer.apply_chat_template(p + c, tokenize=False)
            for p, c in zip(prompts, completions)
        ]
    else:
        texts = [p + c for p, c in zip(prompts, completions_text)]

    return rm_tokenizer(
        text=texts,
        return_tensors="pt",
        padding=True,
        padding_side="left",
        add_special_tokens=False,
    )


class TestRMInputParity(unittest.TestCase):
    """Compare token-level RM inputs across paths."""

    def _run_gopo(self, prompts, completions, tok):
        completion_ids = _build_completion_tensor(tok, completions)
        ref = _gopo_reference_rm_inputs(tok, tok, prompts, completion_ids)
        return ref["input_ids"], ref["attention_mask"]

    def _run_openrlhf(self, prompts, completions, tok):
        # Import lazily so module import errors surface as test failures with
        # a useful traceback, not collection errors.
        from openrlhf.trainer.ppo_utils.experience_maker import RemoteExperienceMaker

        # Build a fake `samples` micro-batch matching what concat_experiences
        # produces: sequences = [prompt_pad, completion_ids] concatenated, but
        # _build_rm_inputs only reads the trailing action span (action_mask
        # shape determines width), so a degenerate prompt of length 0 is fine.
        completion_ids = _build_completion_tensor(tok, completions)
        action_len = completion_ids.shape[1]
        # action_mask doesn't gate decoding (skip_special_tokens handles pads),
        # so an all-ones mask of the right shape suffices.
        action_mask = torch.ones_like(completion_ids)
        sequences = completion_ids  # no prompt prefix needed for this test

        samples = types.SimpleNamespace(
            sequences=sequences,
            action_mask=action_mask,
            raw_prompts=list(prompts),
            prompts=[""] * len(prompts),
        )

        stub_self = types.SimpleNamespace(tokenizer=tok, rm_tokenizer=tok)
        rm_inputs_list = RemoteExperienceMaker._build_rm_inputs(stub_self, [samples])
        self.assertEqual(len(rm_inputs_list), 1)
        return rm_inputs_list[0]["input_ids"], rm_inputs_list[0]["attention_mask"]

    def test_byte_identical_inputs_conversational(self):
        tok = _CharTokenizerShim()
        prompts = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_A},
            ],
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT_B},
            ],
        ]
        completions = [COMPLETION_A, COMPLETION_B]

        gopo_ids, gopo_mask = self._run_gopo(prompts, completions, tok)
        ppo_ids, ppo_mask = self._run_openrlhf(prompts, completions, tok)

        self.assertEqual(tuple(ppo_ids.shape), tuple(gopo_ids.shape))
        self.assertTrue(torch.equal(ppo_ids, gopo_ids), "input_ids mismatch")
        self.assertTrue(torch.equal(ppo_mask, gopo_mask), "attention_mask mismatch")

    def test_left_padding_invariant(self):
        """Required by RM pooling equivalence: pads must be on the left so
        the last 1 of attention_mask sits at T-1."""
        tok = _CharTokenizerShim()
        prompts = [
            [
                {"role": "user", "content": "short"},
            ],
            [
                {"role": "user", "content": "much longer prompt body that makes row 2 wider"},
            ],
        ]
        completions = ["x", "yyyyyyyyy"]

        ids, mask = self._run_openrlhf(prompts, completions, tok)
        # Row that needed padding has zeros on the left, ones on the right.
        for r in range(ids.shape[0]):
            row_mask = mask[r]
            ones_idx = (row_mask == 1).nonzero(as_tuple=True)[0]
            if ones_idx.numel() < ids.shape[1]:
                # Padded row: last index must be T-1 (so EOS-pooling lands there).
                self.assertEqual(int(ones_idx[-1]), ids.shape[1] - 1)
                # And the leading positions are zeros (left padding).
                self.assertTrue(bool((row_mask[: int(ones_idx[0])] == 0).all()))

    def test_continue_final_message_bootstrap(self):
        """When the last prompt message is an assistant turn, its content
        must be popped and prepended to the completion before re-rendering —
        gopo's continue_final_message semantic. This guards against the
        regression where the assistant turn ends up duplicated in the RM
        input."""
        tok = _CharTokenizerShim()
        prompts = [
            [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "BOOT"},
            ],
        ]
        completions = ["TAIL"]

        gopo_ids, _ = self._run_gopo(prompts, completions, tok)
        ppo_ids, _ = self._run_openrlhf(prompts, completions, tok)
        self.assertTrue(torch.equal(ppo_ids, gopo_ids))
        # And the rendered text must contain BOOTTAIL (not BOOT...BOOTTAIL).
        text = tok.decode(ppo_ids[0], skip_special_tokens=False)
        self.assertEqual(text.count("BOOT"), 1)
        self.assertIn("BOOTTAIL", text)

    def test_non_conversational_string_concat(self):
        """When raw_prompts is None, the OpenRLHF path falls back to
        ``texts = [p + c for p, c in zip(prompts, completions)]`` — same as
        gopo's non-conversational branch. We don't run gopo here (its
        non-conversational path expects list[str] prompts), but we assert the
        fallback shape against a hand-built reference.
        """
        tok = _CharTokenizerShim()
        from openrlhf.trainer.ppo_utils.experience_maker import RemoteExperienceMaker

        completions = ["abc", "de"]
        completion_ids = _build_completion_tensor(tok, completions)
        action_mask = torch.ones_like(completion_ids)

        samples = types.SimpleNamespace(
            sequences=completion_ids,
            action_mask=action_mask,
            raw_prompts=[None, None],
            prompts=["P1:", "P2:"],
        )
        stub_self = types.SimpleNamespace(tokenizer=tok, rm_tokenizer=tok)
        out = RemoteExperienceMaker._build_rm_inputs(stub_self, [samples])[0]

        expected = tok(text=["P1:abc", "P2:de"], padding_side="left")
        self.assertTrue(torch.equal(out["input_ids"], expected["input_ids"]))
        self.assertTrue(torch.equal(out["attention_mask"], expected["attention_mask"]))


def _gopo_normalize(rewards_per_func: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Inlined verbatim from rm_input.py:177-184 (the `if normalize_rewards`
    block). Operates on a (B*world, F) matrix. Returns (B*world,) final
    weighted reward.

    Matches gopo's `nanstd` (rm_input.py:30-35) in its exact form including
    the NaN-propagating ``(x - mean) * mask`` arithmetic — so this reference
    is bit-equal to score_rollouts when the inputs contain no NaNs.
    """
    def nanstd(x: torch.Tensor) -> torch.Tensor:
        mean = torch.nanmean(x)
        mask = ~torch.isnan(x)
        variance = torch.sum(((x - mean) * mask) ** 2) / mask.sum().clamp(min=1)
        return variance.sqrt()

    mean = rewards_per_func.nanmean(dim=0, keepdim=True)
    std = (
        torch.stack([nanstd(rewards_per_func[:, i]) for i in range(rewards_per_func.shape[1])])
        .unsqueeze(0)
        .clamp(min=1e-8)
    )
    rewards_per_func = (rewards_per_func - mean) / std
    return (rewards_per_func * weights.unsqueeze(0)).nansum(dim=1)


def _openrlhf_runtime_zscore(rewards_list):
    """Inlined from experience_maker.make_experience's --rm_runtime_zscore
    branch. Mutates a list in-place is what the production path does; here
    we return a new list so the test can compare without side-effects.
    """
    all_r = torch.cat([r.reshape(-1) for r in rewards_list], dim=0).float()
    mask = ~torch.isnan(all_r)
    if not mask.any():
        return rewards_list
    centered = torch.where(mask, all_r - torch.nanmean(all_r), torch.zeros_like(all_r))
    mean = torch.nanmean(all_r)
    std = ((centered.pow(2) * mask).sum() / mask.sum().clamp(min=1)).sqrt().clamp(min=1e-8)
    normalized = (all_r - mean) / std
    splits = [r.numel() for r in rewards_list]
    flat = list(torch.split(normalized, splits))
    return [n.view_as(r) for n, r in zip(flat, rewards_list)]


class TestZScoreParity(unittest.TestCase):
    """gopo's per-func nanstd normalization vs OpenRLHF's runtime z-score.

    For the single-RM case (F=1, weight=1) the two should produce identical
    normalized rewards on NaN-free input, modulo the per-experience splitting
    OpenRLHF does to keep tensors aligned with the rollout micro-batches.
    """

    def test_single_rm_no_nan_match(self):
        torch.manual_seed(0)
        # Three "micro-batches" of varied size — what _flatten_results returns.
        rewards_list = [
            torch.randn(4),
            torch.randn(7),
            torch.randn(5),
        ]

        # OpenRLHF path.
        normalized_orlhf = _openrlhf_runtime_zscore(rewards_list)
        flat_orlhf = torch.cat([n.reshape(-1) for n in normalized_orlhf], dim=0)

        # gopo path: stack into (B, F=1), normalize, weight=1.
        all_r = torch.cat([r.reshape(-1) for r in rewards_list], dim=0).unsqueeze(1)
        flat_gopo = _gopo_normalize(all_r, weights=torch.ones(1))

        # Same numerical result.
        self.assertTrue(
            torch.allclose(flat_orlhf, flat_gopo, atol=1e-6),
            f"\nOpenRLHF:\n{flat_orlhf}\ngopo:\n{flat_gopo}",
        )

        # And the per-experience splitting preserves shapes.
        for n, r in zip(normalized_orlhf, rewards_list):
            self.assertEqual(tuple(n.shape), tuple(r.shape))

    def test_constant_input_no_div_by_zero(self):
        """If every reward is identical, std=0 → both paths must clamp at
        1e-8 and produce 0-centered output (not NaN/Inf). gopo clamps at the
        per-func std level; OpenRLHF clamps the scalar std. Same effect."""
        rewards_list = [torch.full((4,), 3.5), torch.full((4,), 3.5)]

        normalized_orlhf = _openrlhf_runtime_zscore(rewards_list)
        flat_orlhf = torch.cat([n.reshape(-1) for n in normalized_orlhf])
        self.assertTrue(torch.isfinite(flat_orlhf).all())
        # Centered: x - mean = 0, divided by clamped std (1e-8) is still 0.
        self.assertTrue(torch.allclose(flat_orlhf, torch.zeros_like(flat_orlhf)))

        all_r = torch.cat([r.reshape(-1) for r in rewards_list], dim=0).unsqueeze(1)
        flat_gopo = _gopo_normalize(all_r, weights=torch.ones(1))
        self.assertTrue(torch.allclose(flat_gopo, torch.zeros_like(flat_gopo)))


if __name__ == "__main__":
    unittest.main()
