"""CPU contract for U2-A10: exact profile and the single --mem-fraction-static source.

Drives ``serve-fast.sh wa --print`` in a clean environment (print mode exits
before any server start, cache-directory creation or CUDA touch) and asserts
the launch identity the card binds:

* exactly one fraction flag, resolved from one subtraction
  0.85 - 4.2/95.6 = 0.806066945607 (never the bare rounded 0.80);
* the canonical lossy-off env of the exact profile;
* the WA decode graph list 1..CONC, KV/draft dtypes and the NEXTN widths;
* caller fraction overrides refused in wa (single-source rule);
* draft-side approximations kept draft-side, target head never requantised,
  and no FR-Spec token map anywhere in the launch.

GPU-pending: the real boot with the printed argv (G1).
"""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4]
BASE_FRACTION = "0.85"
RESERVE_GB = "4.2"
GPU_GB = "95.6"
RESOLVED_FRACTION = format(float(BASE_FRACTION) - float(RESERVE_GB) / float(GPU_GB), ".12g")
EXACT_ENV = {
    "SGLANG_MOE_PRUNE_SINGLETON_TAU": "0",
    "SGLANG_MOE_PRUNE_IN_PROLOGUE": "0",
    "SGLANG_GDN_QKVZ_NVFP4": "0",
    "SGLANG_HC_MIX2_FP8": "0",
    "SGLANG_HC_MIX2": "0",
    "FLASH_NEXT_EDITION": "normal",
    "OEA": "0",
}
FR_SPEC_MARKERS = ("FR-Spec", "FR_SPEC", "freq_32768")


def wa_print(**overrides):
    """Run the card's print gate in a fully replaced, minimal environment."""
    env = {
        "PATH": os.environ["PATH"],
        "HOME": "/tmp",
        "PYTHON": sys.executable,
        "TARGET_MODEL": "/srv/llm-models/Qwen3.8-Flash-Next-FP4-Local",
        "CONC": "8",
        "CUDA_VISIBLE_DEVICES": "",
        "FLASH_NEXT_ADMIN_API_KEY": "cpu-test-placeholder",
    }
    env.update({key: str(value) for key, value in overrides.items() if value is not None})
    return subprocess.run(
        ["bash", str(ROOT / "serve-fast.sh"), "wa", "--print"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def launched(result):
    # The missing-flashinfer-trees notice on stderr is expected in a CPU tree
    # (preflight pitfall a); the contract is rc and the JSON on stdout.
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def final_value(argv, flag):
    """argparse last-wins value of an option in the printed argv."""
    index = len(argv) - 1 - argv[::-1].index(flag)
    return argv[index + 1]


class TestU2A10ExactProfile(unittest.TestCase):
    def test_card_done_gate_single_fraction_and_exact_env(self):
        # The card's literal command: TARGET_MODEL + CONC only; the launcher
        # defaults must already carry the lab identity.
        data = launched(wa_print())
        argv, env = data["argv"], data["env"]
        self.assertEqual(argv.count("--mem-fraction-static"), 1)
        self.assertEqual(final_value(argv, "--mem-fraction-static"), RESOLVED_FRACTION)
        self.assertEqual(RESOLVED_FRACTION, "0.806066945607")
        self.assertEqual(env["MEM_FRACTION"], RESOLVED_FRACTION)
        self.assertEqual(env["WA_MEM_FRACTION"], BASE_FRACTION)
        self.assertEqual(env["DISPLAY_RESERVE_GB"], RESERVE_GB)
        self.assertEqual(env["GPU_MEMORY_GB"], GPU_GB)
        for key, value in EXACT_ENV.items():
            self.assertEqual(env.get(key), value, key)
        self.assertEqual(env["SGLANG_OEA_K0"], "0")
        self.assertEqual(env["SGLANG_LMHEAD_NVFP4"], "0")
        self.assertEqual(env["SGLANG_FRONT_TIMING"], "1")  # A11 phase marks stay armed
        # C03 owns the absent cute_dsl_cache provider; REF's =1 default is not
        # import-closed at this head and must stay opt-in until that card lands.
        self.assertEqual(env["SGLANG_CUTE_DSL_PERSIST"], "0")
        self.assertNotIn("SGLANG_DONOR_SM120_SWIGLU", env)
        self.assertNotIn("FLASH_NEXT_PRINT_ONLY", env)
        self.assertFalse([k for k in env if k.startswith("SGLANG_EXPERT_TIER_")])
        joined = json.dumps(data)
        for marker in FR_SPEC_MARKERS:
            self.assertNotIn(marker, joined)

    def test_lab_identity_env_resolves_identically(self):
        # run-u2.sh (C01) passes the lab constants explicitly; that arm must
        # resolve to the same single flag value.
        data = launched(
            wa_print(DISPLAY_RESERVE_GB=RESERVE_GB, GPU_MEMORY_GB=GPU_GB,
                     FLASH_NEXT_HICACHE_GB=0))
        argv, env = data["argv"], data["env"]
        self.assertEqual(argv.count("--mem-fraction-static"), 1)
        self.assertEqual(final_value(argv, "--mem-fraction-static"), RESOLVED_FRACTION)
        self.assertEqual(env["MEM_FRACTION"], RESOLVED_FRACTION)
        self.assertNotIn("--enable-hierarchical-cache", argv)

    def test_graph_sizes_kv_and_draft_dtypes_and_nextn_widths(self):
        data = launched(wa_print())
        argv = data["argv"]
        start = argv.index("--cuda-graph-bs-decode") + 1
        self.assertEqual(argv[start:start + 8], [str(bs) for bs in range(1, 9)])
        self.assertEqual(final_value(argv, "--max-running-requests"), "8")
        self.assertEqual(final_value(argv, "--chunked-prefill-size"), "8192")
        self.assertEqual(final_value(argv, "--kv-cache-dtype"), "fp8_e4m3")
        self.assertNotIn("--speculative-draft-kv-cache-dtype", argv)  # unset by default
        self.assertEqual(final_value(argv, "--quantization"), "modelopt_fp4")
        self.assertEqual(final_value(argv, "--dtype"), "bfloat16")
        self.assertEqual(final_value(argv, "--speculative-algorithm"), "NEXTN")
        self.assertEqual(final_value(argv, "--speculative-num-steps"), "15")
        self.assertEqual(final_value(argv, "--speculative-num-draft-tokens"), "16")
        self.assertEqual(final_value(argv, "--speculative-draft-model-quantization"),
                         "modelopt_fp4")
        self.assertIn("--speculative-adaptive", argv)
        self.assertEqual(final_value(argv, "--speculative-adaptive-config"),
                         str(ROOT / "adaptive/w16_c8.json"))
        self.assertEqual(final_value(argv, "--context-length"), "262144")
        self.assertIn("--enable-metrics", argv)
        self.assertEqual(final_value(argv, "--speculative-token-map"),
                         "tokenmaps/public_49152.pt")
        # Draft-side KV dtype opt-in keeps its own flag for the lab identity.
        draft = launched(wa_print(LAB_DRAFT_KV_DTYPE="nvfp4"))
        self.assertEqual(final_value(draft["argv"], "--speculative-draft-kv-cache-dtype"),
                         "nvfp4")

    def test_refuses_caller_fraction_overrides_in_wa(self):
        for override in (
            {"_extra": ["--mem-fraction-static", "0.9"]},
            {"_extra": ["--mem-fraction-static=0.9"]},
            {"_extra": ["--mem-f", "0.9"]},
            {"_extra": ["--mem", "0.9"]},
        ):
            result = wa_print()  # sanity: baseline launch works
            self.assertEqual(result.returncode, 0, result.stderr)
            launch = subprocess.run(
                ["bash", str(ROOT / "serve-fast.sh"), "wa", "--print",
                 *override["_extra"]],
                cwd=ROOT,
                env={
                    "PATH": os.environ["PATH"],
                    "HOME": "/tmp",
                    "PYTHON": sys.executable,
                    "TARGET_MODEL": "/srv/llm-models/Qwen3.8-Flash-Next-FP4-Local",
                    "CONC": "8",
                    "CUDA_VISIBLE_DEVICES": "",
                    "FLASH_NEXT_ADMIN_API_KEY": "cpu-test-placeholder",
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(launch.returncode, 2, override)
            self.assertIn("single fraction source", launch.stderr)
            self.assertEqual(launch.stdout, "")

    def test_conc1_single_flag_regression(self):
        # The REF-era defect doubled the flag for every wa launch; guard the
        # CONC=1 path too, where the trailing-argument validation loop of the
        # CONC>1 branch never ran.
        data = launched(wa_print(CONC=1))
        argv = data["argv"]
        self.assertEqual(argv.count("--mem-fraction-static"), 1)
        self.assertEqual(final_value(argv, "--mem-fraction-static"), RESOLVED_FRACTION)
        self.assertNotIn("--cuda-graph-bs-decode", argv)

    def test_long_context_cannot_rebase_the_fraction(self):
        # CONTEXT_LENGTH above 262144 must not silently swap the base to 0.96;
        # an explicit WA_LONG_MEM_FRACTION stays honoured (opt-in).
        data = launched(wa_print(CONTEXT_LENGTH="524288"))
        argv = data["argv"]
        self.assertEqual(argv.count("--mem-fraction-static"), 1)
        self.assertEqual(final_value(argv, "--mem-fraction-static"), RESOLVED_FRACTION)
        self.assertEqual(final_value(argv, "--context-length"), "524288")
        opt_in = launched(wa_print(CONTEXT_LENGTH="524288", WA_LONG_MEM_FRACTION="0.90"))
        self.assertEqual(opt_in["argv"].count("--mem-fraction-static"), 1)
        self.assertEqual(
            final_value(opt_in["argv"], "--mem-fraction-static"),
            format(0.90 - float(RESERVE_GB) / float(GPU_GB), ".12g"),
        )

    def test_hicache_ram_only_default_and_off(self):
        default = launched(wa_print())
        self.assertIn("--enable-hierarchical-cache", default["argv"])
        self.assertEqual(final_value(default["argv"], "--hicache-size"), "32")
        self.assertIn("--hicache-write-policy", default["argv"])
        self.assertEqual(final_value(default["argv"], "--hicache-write-policy"),
                         "write_through")
        off = launched(wa_print(FLASH_NEXT_HICACHE_GB=0))
        self.assertNotIn("--enable-hierarchical-cache", off["argv"])

    def test_draft_side_approximations_audited_target_stays_exact(self):
        # Draft-side only: NVFP4 draft lm head and the public_49152 shortlist
        # shape the PROPOSALS; the target side never requantises its lm head
        # (SGLANG_LMHEAD_NVFP4=0, bf16 dtype) and every draft token passes the
        # target verification, so accepted tokens follow the target model
        # regardless of the draft approximation (proof recorded in
        # docs/u2/reports/U2-A10.md).
        data = launched(wa_print())
        env = data["env"]
        self.assertEqual(env["SGLANG_MTP_LMHEAD_NVFP4"], "1")
        self.assertEqual(env["SGLANG_RND_DRAFT_CTX_VOCAB"], "256")
        # The recur-head shortlist ships with the tree (A09), so serve-fast
        # arms it by default; it only ever selects DRAFT recurrent-head rows.
        self.assertEqual(env["SGLANG_RND_MTP_RECUR_HEAD"], "tokenmaps/public_32768.pt")
        self.assertEqual(env["SGLANG_LMHEAD_NVFP4"], "0")
        self.assertEqual(env["SGLANG_RND_DL_TAU"], "0")  # wa default: no DL tau
        self.assertIn("SGLANG_RND_DL_TAU_BY_S", env)  # per-position draft width, audited
        self.assertEqual(final_value(data["argv"], "--dtype"), "bfloat16")


if __name__ == "__main__":
    unittest.main()
