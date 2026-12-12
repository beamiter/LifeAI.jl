"""Protocol tests for the paired Flint profiler using tiny CPU-only traces."""
import hashlib
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_flint_decode import compare


class FlintComparisonTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.fixture = self.root / "fixture.json"
        self.fixture.write_text(json.dumps(dict(chunk_size=4, repeats=1, decode_steps=2, quality_tokens=2,
            cases=[dict(name="x", prompt_ids=[0, 1], continuation_ids=[1, 2])],
            quality_cases=[dict(name="free")])))
        self.folders = [self.root / side for side in ("before", "after")]
        for i, folder in enumerate(self.folders):
            folder.mkdir()
            trial = dict(position=i+1, prefill_s=0.1, decode_s=0.25 if i else 0.5, grouped=42, logical=60)
            if i:
                trial.update(setup_and_first_s=0.15, replay_s=0.1)
            case = dict(name="x", prompt_tokens=2, decode_steps=2, trials=[trial],
                        top1_ids=[0, 1, 2], logits_steps=[0, 1, 2], logits_file="logits.f32")
            report = dict(device="test", julia="1.12", cuda_jl="6", backend="test", kv_dtype="Float32",
                          activation_dtype="FP4", weight_dtype="NVFP4", nvfp4_revision="test", vocab_size=3,
                          fixture_sha256=hashlib.sha256(self.fixture.read_bytes()).hexdigest(), prompt_chunk_size=4,
                          quality=[dict(name="free", token_ids=[1, 2], text="x")], complete=True, cases=[case],
                          cuda_graph=bool(i), timing="paired")
            (folder / "lifeai-w4a4.json").write_text(json.dumps(report))
            (folder / "logits.f32").write_bytes(struct.pack("<9f", 1, 0, 0, 0, 1, 0, 0, 0, 1))
            api = ["cuMemcpyDtoHAsync_v2", "cuGraphLaunch" if i else "cuLaunchKernelEx"]
            events = [dict(cat="CUDA host API", name=n) for n in api]
            events += [dict(cat="GPU", name=f"_flint_{n}_kernel") for n in
                       ("expert_pack", "route", "device_gate_up", "device_down")]
            meta = dict(device="test", forced_step=2, prompt_tokens=2, token_id=2)
            (folder / "decode.trace.json").write_text(json.dumps(dict(metadata=meta, traceEvents=events)))

    def change(self, mutate, *, both=False, name="lifeai-w4a4.json"):
        for folder in self.folders if both else self.folders[1:]:
            path = folder / name
            data = json.loads(path.read_bytes())
            mutate(data)
            path.write_text(json.dumps(data))

    def check_bad(self):
        with self.assertRaises(ValueError):
            compare(self.fixture, *self.folders)

    def test_graph_timing_includes_setup(self):
        report = compare(self.fixture, *self.folders)
        self.assertEqual(report["cases"][0]["after"]["decode_tokens_per_second"], 8)
        self.assertEqual(report["cases"][0]["after"]["replay_tokens_per_second"], 10)
        self.change(lambda r: r["cases"][0]["trials"][0].update(decode_s=0.1))
        self.check_bad()

    def test_missing_top_tokens_in_both_reports(self):
        self.change(lambda r: r["cases"][0].update(top1_ids=[0,1]), both=True)
        self.check_bad()

    def test_same_incorrect_winner_in_both_reports(self):
        self.change(lambda r: r["cases"][0].update(top1_ids=[0,1,0]), both=True)
        self.check_bad()

    def test_same_nonfinite_vector_on_both_sides(self):
        for folder in self.folders:
            path = folder / "logits.f32"
            path.write_bytes(struct.pack("<f", math.nan) + path.read_bytes()[4:])
        self.check_bad()

    def test_empty_greedy_tokens(self):
        self.change(lambda r: r["quality"][0].update(token_ids=[]), both=True)
        self.check_bad()

    def test_malformed_boolean_token(self):
        self.change(lambda r: r["quality"][0].update(token_ids=[True,2]), both=True)
        self.check_bad()

    def test_duplicate_graph_replay(self):
        self.change(lambda t: t["traceEvents"].append(dict(cat="CUDA host API",name="cuGraphLaunch")),
                    name="decode.trace.json")
        self.check_bad()

    def test_missing_expert_work(self):
        self.change(lambda r: r["cases"][0]["trials"][0].update(grouped=21))
        self.check_bad()

    def test_parallel_attention_requires_matched_layers(self):
        for i,folder in enumerate(self.folders):
            path = folder / "lifeai-w4a4.json"
            report = json.loads(path.read_bytes())
            report["parallel_attention"] = report.pop("cuda_graph")
            path.write_text(json.dumps(report))
            trace_path = folder / "decode.trace.json"
            trace = json.loads(trace_path.read_bytes())
            trace["traceEvents"][1]["name"] = "cuLaunchKernelEx"
            name = "_flint_single_partials_kernel" if i else "_flint_long_attention_partials_kernel"
            trace["traceEvents"].extend([dict(cat="GPU", name=name),
                dict(cat="GPU", name="_flint_long_attention_merge_kernel")])
            trace_path.write_text(json.dumps(trace))
        report = compare(self.fixture, *self.folders)
        self.assertEqual(report["trace"]["after"]["parallel_partials"], 1)
        self.change(lambda t: t["traceEvents"].pop(), name="decode.trace.json")
        self.check_bad()

    def test_separately_captured_trace_is_bound_to_both_original_reports(self):
        report = compare(self.fixture, *self.folders)
        origin = dict(variant="graph", phase="profile", report_sha256=report["report_sha256"],
                      rechecked_vectors_per_mode=3)
        source = self.root / "trace-source.json"
        source.write_text(json.dumps(origin))
        self.assertEqual(compare(self.fixture, *self.folders)["trace_source"], origin)
        self.change(lambda r: r.update(resident_vram_mib=1024))
        self.check_bad()

    def test_truncated_logits(self):
        path = self.folders[1] / "logits.f32"
        path.write_bytes(path.read_bytes()[:-4])
        self.check_bad()


if __name__ == "__main__":
    unittest.main()
