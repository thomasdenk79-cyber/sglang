"""Static wiring gate for SGLANG_EXPERT_MAP_INDEX (U2-P04 port from A05).

The launcher sets the flag; this pins the reader in Qwen4-Exp weight loading
and checks, without importing torch, that the index yields the same mapping
order as the linear scan for the first accepted match.
"""

import ast
import re
import unittest
from itertools import islice
from pathlib import Path

SRT = Path(__file__).resolve().parents[4] / "python" / "sglang" / "srt"
MODEL = SRT / "models" / "qwen4_exp.py"


def _load_index_class():
    tree = ast.parse(MODEL.read_text())
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_ExpertMapIndex"
    )
    ns = {"re": re, "islice": islice}
    exec(compile(ast.Module([node], []), str(MODEL), "exec"), ns)
    return ns["_ExpertMapIndex"]


def _mappings(num_experts=4):
    out = []
    for e in range(num_experts):
        for proj, shard in (("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3")):
            param = "experts.w2_" if proj == "down_proj" else "experts.w13_"
            out.append((param, f"experts.{e}.{proj}.", e, shard))
    return out


class TestU2ExpertMapIndexWiring(unittest.TestCase):
    def test_env_flag_declared(self):
        self.assertRegex(
            (SRT / "environ.py").read_text(), r"SGLANG_EXPERT_MAP_INDEX = EnvBool\(False\)"
        )

    def test_loader_reads_flag_with_stock_fallback(self):
        text = MODEL.read_text()
        self.assertRegex(
            text,
            r"_ExpertMapIndex\(expert_params_mapping\)\s+"
            r"if envs\.SGLANG_EXPERT_MAP_INDEX\.get\(\)\s+else None",
        )
        self.assertRegex(
            text,
            r"elif expert_map_index is not None:\s+"
            r"current_expert_params_mapping = expert_map_index\.candidates\(name\)\s+"
            r"else:\s+current_expert_params_mapping = expert_params_mapping",
        )

    def test_index_matches_linear_scan(self):
        cls = _load_index_class()
        maps = _mappings(12)
        index = cls(maps)
        names = [
            "model.layers.3.mlp.experts.11.up_proj.weight",
            "model.layers.3.mlp.experts.1.down_proj.weight_scale",
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
        ]
        for name in names:
            linear = [m for m in maps if m[1] in name]
            got = [m for m in index.candidates(name) if m[1] in name]
            self.assertEqual(got, linear, name)


if __name__ == "__main__":
    unittest.main()
