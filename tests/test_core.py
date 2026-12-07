"""Core, archived-result and Figure 7 checks without training or full SHAP."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from adacycle.config import PRIMARY, ABLATIONS, MODELS, HORIZONS, L, experiment_jobs
from adacycle.training import make_model, loss_for_batch, clip_training_gradients
from adacycle.data.dataset import Data
from adacycle.interpretability import (
    ForecastAdapter,
    decomposition_tables,
    grouped_shap_tables,
    permutation_shap,
)


def inputs(horizon, groups=4):
    batch = groups
    t = 168 + horizon
    return (
        torch.randn(batch, 168),
        torch.randn(batch, t, 5),
        torch.randn(batch, t, 10),
        torch.randn(batch, t, 4),
        torch.randn(batch, 4),
        torch.arange(t).repeat(batch, 1) % 24,
        torch.arange(t).repeat(batch, 1) % 168,
        torch.arange(groups),
    )


class CoreSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_plan_scope(self):
        with patch.dict(os.environ, {"ADACYCLE_SELECTION_JSON": "{}"}):
            jobs = experiment_jobs()
            self.assertEqual(len(jobs), 360)
            self.assertEqual(sum(j["model"] in ABLATIONS for j in jobs), 120)
            self.assertEqual({j["seed"] for j in jobs}, {42, 2024, 2025, 777, 1234})
            self.assertEqual({j["site"] for j in jobs}, {"Fox", "Rat"})
            with self.assertRaises(ValueError):
                experiment_jobs(models=["AdaCycle-w/o-ExoAtt"])
            with self.assertRaises(ValueError):
                experiment_jobs(seeds=[2026])

    def test_cli_plans_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for suite, count in [("all", 360), ("comparison", 240), ("ablations", 120)]:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "run.py"),
                        "--stage",
                        "plan",
                        "--suite",
                        suite,
                    ],
                    cwd=directory,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertEqual(json.loads(proc.stdout)["jobs"], count)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_all_models_forward_and_training_loss(self):
        for name in MODELS:
            with self.subTest(model=name):
                groups = 1 if name == "AdaCycle-w/o-Cluster" else 4
                data = SimpleNamespace(
                    site="Fox",
                    horizon=24,
                    groups=groups,
                    weather_names=list(range(5)),
                    cal=torch.zeros(1, 10),
                    thermal=torch.zeros(1, 4),
                )
                torch.manual_seed(42)
                model = make_model(name, data)
                batch = inputs(24, groups)
                target = torch.randn(groups, 24)
                prediction, loss, _ = loss_for_batch(
                    model, batch, target, name, torch.ones(groups)
                )
                self.assertEqual(tuple(prediction.shape), (groups, 24))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(
                    all(
                        torch.isfinite(p.grad).all()
                        for p in model.parameters()
                        if p.grad is not None
                    )
                )

    def test_primary_and_ablations_all_horizons(self):
        for name in (PRIMARY, *ABLATIONS):
            for h in HORIZONS:
                with self.subTest(model=name, horizon=h):
                    groups = 1 if name == "AdaCycle-w/o-Cluster" else 4
                    data = SimpleNamespace(
                        site="Fox",
                        horizon=h,
                        groups=groups,
                        weather_names=list(range(5)),
                        cal=torch.zeros(1, 10),
                        thermal=torch.zeros(1, 4),
                    )
                    model = make_model(name, data).eval()
                    with torch.no_grad():
                        result = model(inputs(h, groups))
                    self.assertEqual(tuple(result.shape), (groups, h))
                    self.assertTrue(torch.isfinite(result).all())

    def test_huber_peak_weight_and_explicit_regularization(self):
        from adacycle.training import peak_loss

        model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            model.weight.fill_(2.0)
            model.bias.fill_(3.0)
        model.explicit_l2 = 1e-4
        pred, target = torch.tensor([[0.5, 2.0, -2.0]]), torch.tensor([[0.0, 1.0, 1.0]])
        loss = peak_loss(pred, target, torch.tensor([[1.0]]), model)
        # SmoothL1(beta=1): .125, .5, 2.5. The latter two receive weight 1.5.
        expected = (0.125 + 1.5 * 0.5 + 1.5 * 2.5) / 3 + 1e-4 * (4 + 9)
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_finite_gradient_norm_overflow_fallback(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.experiment_settings = {"training": {"gradient_clip_norm": 100.0}}
        model.weight.grad = torch.full_like(model.weight, 1e25)
        before = clip_training_gradients(model)
        self.assertEqual(before.dtype, torch.float64)
        self.assertTrue(torch.isfinite(model.weight.grad).all())
        self.assertAlmostEqual(
            float(model.weight.grad.double().norm()), 100.0, places=4
        )
        model.weight.grad.fill_(float("inf"))
        with self.assertRaises(FloatingPointError):
            clip_training_gradients(model)


class PublishedResultTests(unittest.TestCase):
    def test_published_checksums(self):
        manifest = json.loads((ROOT / "manifest.json").read_text())["results"]
        for name, expected in manifest["files"].items():
            self.assertEqual(
                hashlib.sha256((ROOT / "results" / name).read_bytes()).hexdigest(),
                expected,
            )

    def test_complete_five_seed_scope(self):
        with (ROOT / "results/test_metrics.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        key = lambda row: (
            row["site"],
            int(row["horizon"]),
            int(row["seed"]),
            row["model"],
        )
        expected = {
            key(job)
            for job in experiment_jobs(
                sites=["Fox", "Rat"],
                horizons=[24, 48, 96, 168],
                seeds=[42, 2024, 2025, 777, 1234],
                models=[
                    "AdaCycle-TimeXer",
                    "CycleNet",
                    "TimeXer",
                    "DAG",
                    "GCGNet",
                    "CrossLinear",
                    "AdaCycle-w/o-RCF",
                    "AdaCycle-w/o-Cluster",
                    "AdaCycle-StaticCycle",
                ],
            )
        }
        totals = [row for row in rows if row["target"] == "total"]
        self.assertEqual(len(totals), len(expected))
        self.assertEqual({key(row) for row in totals}, expected)
        self.assertEqual(len({(*key(row), row["target"]) for row in rows}), len(rows))
        self.assertTrue(all(row["split"] == "test" for row in rows))
        with (ROOT / "results/run_summary.csv").open() as handle:
            summaries = list(csv.DictReader(handle))
        self.assertEqual(len(summaries), len(expected))
        self.assertEqual({key(row) for row in summaries}, expected)
        for row in summaries:
            self.assertLessEqual(int(row["best_epoch"]), int(row["completed_epochs"]))
            primary = row["model"].startswith("AdaCycle")
            self.assertEqual(
                row["selection_metric"],
                "validation_objective" if primary else "validation_MAE",
            )


class PermutationShapTests(unittest.TestCase):
    def test_linear_contributions_additivity_and_padded_batches(self):
        weights = torch.tensor(
            [[1, -2], [3, 0.5], [-1, 4], [2, 3], [-3, -1], [0.5, 2]],
            dtype=torch.float64,
        )
        bias = torch.tensor([100, -30], dtype=torch.float64)
        seen_batch_sizes = []

        def linear_model(values):
            seen_batch_sizes.append(len(values))
            return values.flatten(1) @ weights + bias

        baseline = torch.tensor([[[1, 2, 3], [4, 5, 6]]], dtype=torch.float64)
        x = torch.tensor([[[3, 1, 5], [8, 2, 7]]], dtype=torch.float64)
        masks = torch.zeros(3, 2, 3, dtype=torch.bool)
        for column in range(3):
            masks[column, :, column] = True
        expected = torch.stack(
            [((x - baseline) * mask).flatten(1)[0] @ weights for mask in masks]
        )
        phi, se, endpoints, error = permutation_shap(
            linear_model, x, baseline, masks, permutations=7, seed=42, batch_size=3
        )

        torch.testing.assert_close(phi, expected, rtol=0, atol=0)
        torch.testing.assert_close(se, torch.zeros_like(se), rtol=0, atol=0)
        torch.testing.assert_close(error, torch.zeros_like(error), rtol=0, atol=0)
        torch.testing.assert_close(phi.sum(0), endpoints[1] - endpoints[0])
        torch.testing.assert_close(
            endpoints, torch.cat((baseline, x)).flatten(1) @ weights + bias
        )
        self.assertTrue(seen_batch_sizes)
        self.assertEqual(set(seen_batch_sizes), {3})


class BundledInterpretabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.xai_root = ROOT / "results" / "interpretability"
        cls.manifest = json.loads((cls.xai_root / "manifest.json").read_text())
        cls.case_root = cls.xai_root / "Fox" / "H24" / "seed42"
        cls.data = Data("Fox", 24, clean_root=ROOT / "data" / "processed")
        cls.model = make_model("AdaCycle-TimeXer", cls.data).eval()
        cls.model.load_state_dict(
            torch.load(
                cls.case_root / "best.pt", map_location="cpu", weights_only=True
            ),
            strict=True,
        )

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.model.eval()
        self.previous_fastpath = torch.backends.mha.get_fastpath_enabled()
        # Mixed flags catch restoration that incorrectly enables every parameter.
        for index, parameter in enumerate(self.model.parameters()):
            parameter.requires_grad_(index % 3 != 0)

    def tearDown(self):
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)
        torch.backends.mha.set_fastpath_enabled(self.previous_fastpath)

    def runtime_state(self):
        return (
            [p.requires_grad for p in self.model.parameters()],
            torch.backends.mha.get_fastpath_enabled(),
            [
                tuple(layer.cross_attn._forward_pre_hooks)
                for layer in self.model.encoder
            ],
        )

    def test_future_load_is_neither_a_player_nor_a_model_input(self):
        adapter = ForecastAdapter(self.model, self.data, self.data.origins["test"][0])
        names, masks = adapter.groups()
        self.assertEqual(len(names), 21)
        self.assertFalse(masks[:, L:, : self.data.groups].any())
        torch.testing.assert_close(masks.sum(0), adapter.all_players.long())
        changed = adapter.x.clone()
        changed[:, L:, : self.data.groups] = 99999
        with torch.no_grad():
            torch.testing.assert_close(
                adapter(changed), adapter(adapter.x), rtol=0, atol=0
            )
        self.assertTrue(np.isfinite(adapter.check_identity()))

    def test_decomposition_conserves_load_and_restores_runtime(self):
        before = self.runtime_state()
        result = decomposition_tables(self.model, self.data)
        table = result["decomposition"]
        self.assertEqual(self.runtime_state(), before)
        self.assertEqual(len(table), 240)
        np.testing.assert_allclose(
            table[["base", "modulation", "residual"]].sum(axis=1),
            table.forecast,
            rtol=2e-6,
            atol=1e-3,
        )
        self.assertEqual(
            result["window"]["start"], self.manifest["paper_case"]["window_start"]
        )
        self.assertEqual(
            result["window"]["end"], self.manifest["paper_case"]["window_end"]
        )
        coefficients = result["cycle_coefficients"]
        self.assertEqual(list(coefficients), ["target", "cluster", "alpha", "gamma"])
        self.assertEqual(len(coefficients), 240 * self.data.groups)
        np.testing.assert_array_equal(
            result["cycle_prototypes"][["prototype_0", "prototype_1"]].to_numpy(),
            self.model.prototypes.detach().numpy().T,
        )

    def test_decomposition_removes_hooks_after_an_exception(self):
        before = self.runtime_state()
        with patch.object(
            self.model, "forecast_residual", side_effect=RuntimeError("test failure")
        ):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                decomposition_tables(self.model, self.data)
        self.assertEqual(self.runtime_state(), before)

    def test_grouped_shap_restores_fastpath_and_gradients_after_an_exception(self):
        def fail_inside_frozen_inference(adapter):
            self.assertFalse(torch.backends.mha.get_fastpath_enabled())
            self.assertFalse(any(p.requires_grad for p in adapter.model.parameters()))
            self.assertFalse(torch.is_grad_enabled())
            raise RuntimeError("test failure")

        for fastpath in (True, False):
            with self.subTest(original_fastpath=fastpath):
                torch.backends.mha.set_fastpath_enabled(fastpath)
                before = self.runtime_state()
                with patch.object(
                    ForecastAdapter, "check_identity", fail_inside_frozen_inference
                ):
                    with self.assertRaisesRegex(RuntimeError, "test failure"):
                        grouped_shap_tables(
                            self.model, self.data, samples=1, permutations=2
                        )
                self.assertEqual(self.runtime_state(), before)

    def test_training_mode_is_rejected_without_state_changes(self):
        self.model.train()
        before = self.runtime_state()
        for operation in (decomposition_tables, grouped_shap_tables):
            with self.subTest(operation=operation.__name__):
                with self.assertRaisesRegex(ValueError, r"eval\(\)"):
                    operation(self.model, self.data)
                self.assertTrue(self.model.training)
                self.assertEqual(self.runtime_state(), before)

    def test_archived_files_and_grouped_result_coverage(self):
        for relative, record in self.manifest["files"].items():
            with self.subTest(artifact=relative):
                content = (self.xai_root / relative).read_bytes()
                self.assertEqual(hashlib.sha256(content).hexdigest(), record["sha256"])
                self.assertEqual(len(content), record["bytes"])
        for relative, expected in self.manifest["processed_input_sha256"].items():
            with self.subTest(processed_input=relative):
                content = (ROOT / "data" / "processed" / relative).read_bytes()
                self.assertEqual(hashlib.sha256(content).hexdigest(), expected)

        jobs = self.manifest["completed_jobs"]
        self.assertEqual(len({(j["site"], j["horizon"], j["seed"]) for j in jobs}), 40)
        self.assertEqual({j["seed"] for j in jobs}, {42, 2024, 2025, 777, 1234})
        case = next(
            j for j in jobs if (j["site"], j["horizon"], j["seed"]) == ("Fox", 24, 42)
        )
        self.assertEqual(
            case["checkpoint_sha256"],
            self.manifest["files"]["Fox/H24/seed42/best.pt"]["sha256"],
        )
        table = pd.read_csv(self.case_root / "grouped_shap.csv")
        expected_origins = self.data.origins["test"][
            np.linspace(0, len(self.data.origins["test"]) - 1, 12).astype(int)
        ].tolist()
        self.assertEqual(sorted(table.origin.unique()), sorted(expected_origins))
        self.assertEqual(len(table), 12 * 21 * 24)
        self.assertFalse(table.duplicated(["origin", "feature", "lead"]).any())
        self.assertEqual(set(table.sample_type), {"uniform"})
        self.assertEqual(set(table.scheme), {"grouped"})
        self.assertEqual(set(table.reference_quantile), {0.5})
        self.assertEqual(set(table.lead), set(range(1, 25)))
        self.assertTrue(
            np.isfinite(table[["contribution", "monte_carlo_SE"]]).all().all()
        )
        self.assertTrue((table.monte_carlo_SE >= 0).all())
        ranking = pd.read_csv(self.case_root / "grouped_ranking.csv").set_index(
            "feature"
        )
        expected_ranking = table.groupby("feature").contribution.apply(
            lambda v: v.abs().mean()
        )
        np.testing.assert_allclose(
            ranking.loc[expected_ranking.index, "mean_abs_contribution"],
            expected_ranking,
            rtol=1e-12,
            atol=1e-12,
        )


class UnifiedEntrypointTests(unittest.TestCase):
    def invoke(self, directory, *arguments):
        # Fail before any training can run if an explain/prepare command is
        # accidentally routed through the training coordinator or trainer.
        harness = """
import builtins
from pathlib import Path
import runpy
import sys
original_import = builtins.__import__
def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected training dispatch")
def guarded_import(name, *args, **kwargs):
    module = original_import(name, *args, **kwargs)
    if name == "adacycle.study":
        module.main = module.coordinate = module.worker = forbidden
    if name == "adacycle.training":
        module.run = module.fit = forbidden
    return module
builtins.__import__ = guarded_import
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        return subprocess.run(
            [sys.executable, "-B", "-c", harness, str(ROOT / "run.py"), *arguments],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_explain_read_only_stages_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            for stage in ("plan", "verify"):
                with self.subTest(stage=stage):
                    proc = self.invoke(
                        directory,
                        "explain",
                        "--stage",
                        stage,
                        "--output",
                        str(Path(directory) / "unused"),
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    record = json.loads(proc.stdout)
                    if stage == "plan":
                        self.assertEqual(record["jobs"], 40)
                        self.assertEqual(len(record["selection"]), 40)
                    else:
                        self.assertTrue(record["passed"])
                        self.assertTrue(record["bundled_checkpoint_verified"])
                        self.assertEqual(record["explanation_csv_files"], 5)
                        self.assertEqual(
                            (record["site"], record["horizon"], record["seed"]),
                            ("Fox", 24, 42),
                        )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_explain_rejects_plotting_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            for arguments in (("--plot",), ("--dpi", "300"), ("--stage", "plot")):
                with self.subTest(arguments=arguments):
                    proc = self.invoke(directory, "explain", *arguments)
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertRegex(
                        proc.stderr, "unrecognized arguments|invalid choice"
                    )
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_explain_compute_rejects_missing_checkpoint_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = self.invoke(
                directory,
                "explain",
                "--stage",
                "compute",
                "--checkpoint",
                str(Path(directory) / "missing.pt"),
                "--output",
                str(Path(directory) / "unused"),
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn("Supply --checkpoint", proc.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_prepare_data_rejects_missing_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            raw.mkdir()
            output = Path(directory) / "processed"
            proc = self.invoke(
                directory,
                "prepare-data",
                "--raw-root",
                str(raw),
                "--output",
                str(output),
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn("Missing raw files", proc.stderr)
            self.assertFalse(output.exists())

    def test_prepare_data_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            raw.mkdir()
            for name in ("electricity_cleaned.csv", "metadata.csv", "weather.csv"):
                (raw / name).touch()
            output = Path(directory) / "processed"
            output.mkdir()
            sentinel = output / "existing.txt"
            sentinel.write_text("preserve this result")
            proc = self.invoke(
                directory,
                "prepare-data",
                "--raw-root",
                str(raw),
                "--output",
                str(output),
            )
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn("--output must be a new directory", proc.stderr)
            self.assertEqual(sentinel.read_text(), "preserve this result")
            self.assertEqual(list(output.iterdir()), [sentinel])

    def test_prepare_data_sets_raw_root_before_import(self):
        # Replace only the expensive rebuild at the import boundary. This
        # checks actual CLI/environment ordering in a fresh Python process.
        harness = """
import builtins
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).parent))
expected_raw = str(Path(sys.argv[sys.argv.index("--raw-root") + 1]).resolve())
original_import = builtins.__import__
def rebuild(output, workers=4):
    print(json.dumps(dict(raw=os.environ["ADACYCLE_RAW_ROOT"], output=str(output), workers=workers)))
def guarded_import(name, *args, **kwargs):
    if name in ("adacycle.data.dataset", "adacycle.data.preprocess"):
        assert os.environ.get("ADACYCLE_RAW_ROOT") == expected_raw, "Raw root set too late"
    if name == "adacycle.data.preprocess":
        return SimpleNamespace(rebuild=rebuild)
    if name in ("adacycle.study", "adacycle.training"):
        raise AssertionError("Unexpected training import")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
runpy.run_path(sys.argv[0], run_name="__main__")
"""
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            raw.mkdir()
            for name in ("electricity_cleaned.csv", "metadata.csv", "weather.csv"):
                (raw / name).touch()
            output = Path(directory) / "processed"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-c",
                    harness,
                    str(ROOT / "run.py"),
                    "prepare-data",
                    "--raw-root",
                    str(raw),
                    "--output",
                    str(output),
                    "--workers",
                    "3",
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                json.loads(proc.stdout),
                dict(raw=str(raw.resolve()), output=str(output.resolve()), workers=3),
            )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
