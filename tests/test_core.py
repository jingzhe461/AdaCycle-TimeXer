"""Small synthetic checks; no dataset, saved checkpoint or full study is needed."""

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
import torch
from adacycle.config import PRIMARY, ABLATIONS, MODELS, HORIZONS, experiment_jobs
from adacycle.training import make_model, loss_for_batch, clip_training_gradients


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


if __name__ == "__main__":
    unittest.main()
