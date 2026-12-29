"""Unit tests for Strata mode: config validation + parameter mapping.

Stdlib-only (unittest) so they also run where fastapi/ollama are not
installed; pytest collects them as usual.

Policy under test: unsupported parameters NEVER reject the request.
They are dropped and named in warnings; supported ones are mapped.
"""

import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.strata import (  # noqa: E402
    STRATA_MODELS,
    build_strata_payload,
    ignored_param_names,
    strata_context_bucket,
    strata_context_flag,
    unsupported_response,
)

MODEL = "qwen4-35b-a3b-compact"
MSGS = [{"role": "user", "content": "hi"}]


def build(raw, ctx=16384):
    return build_strata_payload(raw, model=MODEL, configured_ctx=ctx,
                                default_max_tokens=16384)


class TestContextBuckets(unittest.TestCase):
    def test_buckets(self):
        self.assertEqual(strata_context_flag(16384), "32k")
        self.assertEqual(strata_context_flag(32768), "32k")
        self.assertEqual(strata_context_flag(100000), "128k")
        self.assertEqual(strata_context_bucket(999999), 131072)


class TestParamMapping(unittest.TestCase):
    def test_openai_params_pass_through(self):
        payload, warnings = build({
            "model": MODEL, "messages": MSGS, "stream": True,
            "temperature": 0.7, "top_p": 0.9, "top_k": 20,
            "presence_penalty": 0.5, "seed": 42, "stop": ["END"],
            "reasoning_effort": "low",
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": "auto", "max_tokens": 512})
        self.assertEqual(warnings, [])
        self.assertEqual(payload["temperature"], 0.7)
        self.assertEqual(payload["max_tokens"], 512)
        self.assertTrue(payload["stream"])
        self.assertEqual(payload["tool_choice"], "auto")

    def test_ollama_options_mapped(self):
        payload, warnings = build({
            "messages": MSGS,
            "options": {"num_predict": 256, "temperature": 0.2,
                        "repeat_penalty": 1.1, "num_ctx": 16384}})
        self.assertEqual(warnings, [])
        self.assertEqual(payload["max_tokens"], 256)
        self.assertEqual(payload["repetition_penalty"], 1.1)
        self.assertNotIn("options", payload)
        self.assertNotIn("num_ctx", payload)

    def test_ctx_spellings_within_launch_context_accepted(self):
        for name in ("num_ctx", "ctx", "context", "context_length",
                     "max_context"):
            payload, warnings = build({"messages": MSGS, name: 16384})
            self.assertEqual(warnings, [], name)

    def test_ctx_above_launch_context_ignored_with_notice(self):
        payload, warnings = build({"messages": MSGS, "num_ctx": 100000},
                                  ctx=16384)
        self.assertEqual(ignored_param_names(warnings), ["num_ctx"])
        self.assertIn("--num-ctx 100000", warnings[0])
        self.assertEqual(payload["messages"], MSGS)  # request continues

    def test_unsupported_params_ignored_never_rejected(self):
        payload, warnings = build({
            "messages": MSGS, "keep_alive": "60m",
            "options": {"num_batch": 500, "num_gpu": -1,
                        "flash_attn": True, "draft_num_predict": 4,
                        "mirostat": 2},
            "logit_bias": {"1": 2}, "some_future_param": 1})
        self.assertEqual(
            set(ignored_param_names(warnings)),
            {"keep_alive", "num_batch", "num_gpu", "flash_attn",
             "draft_num_predict", "mirostat", "logit_bias",
             "some_future_param"})
        self.assertEqual(payload["messages"], MSGS)

    def test_malformed_supported_param_ignored_not_rejected(self):
        payload, warnings = build({"messages": MSGS,
                                   "temperature": 99, "top_p": "x",
                                   "max_tokens": -5})
        self.assertEqual(set(ignored_param_names(warnings)),
                         {"temperature", "top_p", "max_tokens"})
        self.assertNotIn("temperature", payload)
        # default cap still applied
        self.assertEqual(payload["max_tokens"], 16384)

    def test_num_predict_minus_one_means_unlimited(self):
        payload, warnings = build({"messages": MSGS,
                                   "options": {"num_predict": -1}})
        self.assertEqual(warnings, [])
        self.assertNotIn("max_tokens", payload)

    def test_thinking_maps_to_chat_template_kwargs(self):
        payload, warnings = build({"messages": MSGS, "thinking": False})
        self.assertEqual(warnings, [])
        self.assertEqual(payload["chat_template_kwargs"],
                         {"enable_thinking": False})

    def test_unloaded_model_ignored_with_notice(self):
        payload, warnings = build(
            {"messages": MSGS, "model": "qwen4-35b-a3b-ultra"})
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(ignored_param_names(warnings), ["model"])

    def test_top_level_wins_over_options(self):
        payload, _ = build({"messages": MSGS, "temperature": 0.9,
                            "options": {"temperature": 0.1}})
        self.assertEqual(payload["temperature"], 0.9)


class TestUnsupportedResponse(unittest.TestCase):
    def test_501_body(self):
        body = unsupported_response("Embeddings")
        self.assertEqual(body["error"]["code"], "STRATA_UNSUPPORTED")
        self.assertIn("--engine ollama", body["error"]["message"])


class TestConfigValidation(unittest.TestCase):
    def run_config(self, env):
        code = ("from src.config import ENGINE, MODEL_NAME; "
                "print(ENGINE, MODEL_NAME)")
        full = {**os.environ, **env}
        return subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, env=full,
                              cwd=os.path.join(os.path.dirname(__file__),
                                               ".."))

    def test_default_engine_is_ollama(self):
        r = self.run_config({"ENGINE": "", "MODEL_NAME": "qwen3.5:9b"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ollama qwen3.5:9b", r.stdout)
        r = self.run_config({"ENGINE": "strata", "MODEL_NAME": MODEL})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("strata " + MODEL, r.stdout)

    def test_strata_rejects_non_fixed_model(self):
        r = self.run_config({"ENGINE": "strata",
                             "MODEL_NAME": "qwen3.5:9b"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("qwen4-35b-a3b-compact", r.stderr)

    def test_strata_rejects_multiple_models(self):
        r = self.run_config(
            {"ENGINE": "strata",
             "MODEL_NAME": MODEL + " qwen4-35b-a3b-ultra"})
        self.assertNotEqual(r.returncode, 0)

    def test_bad_engine_rejected(self):
        r = self.run_config({"ENGINE": "vllm", "MODEL_NAME": MODEL})
        self.assertNotEqual(r.returncode, 0)

    def test_fixed_model_list(self):
        self.assertEqual(STRATA_MODELS, (
            "qwen4-35b-a3b-compact", "qwen4-35b-a3b-balanced",
            "qwen4-35b-a3b-ultra"))


if __name__ == "__main__":
    unittest.main()
