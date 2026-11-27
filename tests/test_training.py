import json
from pathlib import Path
import tempfile
import unittest

import torch

from evaluate_accuracy import (
    EarlyStopping,
    generate_trial_seeds,
    is_defected_folder,
    stratified_split,
    write_accuracy_summary,
    write_trial_graphs,
)
from model import BinaryClassifier, SimCLRModel
from train import nt_xent_loss, split_paths


class TrainingTests(unittest.TestCase):
    def test_split_is_deterministic_and_disjoint(self) -> None:
        paths = [Path(f"image_{index}.png") for index in range(100)]

        first = split_paths(paths, seed=13)
        second = split_paths(paths, seed=13)

        self.assertEqual(first, second)
        self.assertEqual([len(part) for part in first], [70, 15, 15])
        self.assertFalse(set(first[0]) & set(first[1]))
        self.assertFalse(set(first[0]) & set(first[2]))
        self.assertFalse(set(first[1]) & set(first[2]))

    def test_contrastive_loss_and_encoder_shapes(self) -> None:
        model = SimCLRModel(projection_dim=16)
        images = torch.randn(4, 3, 64, 64)

        projections = model(images)
        loss = nt_xent_loss(projections, model(images), temperature=0.2)

        self.assertEqual(tuple(projections.shape), (4, 16))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(tuple(model.encoder(images).shape), (4, 256))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_forward_and_backward(self) -> None:
        model = SimCLRModel(projection_dim=16).cuda()
        first = torch.randn(4, 3, 64, 64, device="cuda")
        second = torch.randn(4, 3, 64, 64, device="cuda")
        loss = nt_xent_loss(model(first), model(second), temperature=0.2)

        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(model.encoder.features[0][0].weight.grad)

    def test_binary_class_mapping_and_stratified_splits(self) -> None:
        self.assertFalse(is_defected_folder("OK"))
        self.assertFalse(is_defected_folder("non_defected"))
        self.assertTrue(is_defected_folder("Stringing"))

        samples = [
            (Path(f"ok_{index}.jpg"), 0) for index in range(40)
        ] + [(Path(f"error_{index}.jpg"), 1) for index in range(60)]
        train, validation, test = stratified_split(samples, seed=7)

        self.assertEqual((len(train), len(validation), len(test)), (70, 15, 15))
        for split in (train, validation, test):
            self.assertEqual({label for _, label in split}, {0, 1})
        self.assertEqual(len({path for path, _ in train + validation + test}), 100)

    def test_trial_seeds_are_unique_and_reproducible(self) -> None:
        first = generate_trial_seeds(5, seed=13)

        self.assertEqual(first, generate_trial_seeds(5, seed=13))
        self.assertEqual(len(first), len(set(first)))
        self.assertTrue(all(0 <= seed < 2**32 for seed in first))

    def test_early_stopping_uses_patience_and_resets_on_improvement(self) -> None:
        stopping = EarlyStopping(patience=3)

        self.assertFalse(stopping.update(0.7))
        self.assertFalse(stopping.update(0.6))
        self.assertFalse(stopping.update(0.65))
        self.assertFalse(stopping.update(0.71))
        self.assertFalse(stopping.update(0.7))
        self.assertFalse(stopping.update(0.69))
        self.assertTrue(stopping.update(0.68))

    def test_trial_graphs_are_written_from_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            for trial, accuracy, losses in (
                ("trial_001", 0.75, [0.8, 0.5]),
                ("trial_002", 0.82, [0.7, 0.4, 0.3]),
            ):
                trial_dir = output_dir / trial
                trial_dir.mkdir()
                (trial_dir / "accuracy_report.json").write_text(
                    json.dumps(
                        {
                            "trial": trial,
                            "test_accuracy": accuracy,
                            "training_loss_history": losses,
                        }
                    ),
                    encoding="utf-8",
                )

            write_trial_graphs(output_dir)

            for graph_name in (
                "training_loss_by_trial.png",
                "test_accuracy_by_trial.png",
            ):
                graph_path = output_dir / graph_name
                self.assertTrue(graph_path.is_file())
                self.assertGreater(graph_path.stat().st_size, 0)

    def test_accuracy_summary_contains_means_and_sample_standard_deviations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            for trial, train, validation, test in (
                ("trial_001", 0.8, 0.6, 0.7),
                ("trial_002", 0.6, 0.8, 0.9),
            ):
                trial_dir = output_dir / trial
                trial_dir.mkdir()
                (trial_dir / "accuracy_report.json").write_text(
                    json.dumps(
                        {
                            "train_accuracy": train,
                            "validation_accuracy": validation,
                            "test_accuracy": test,
                        }
                    ),
                    encoding="utf-8",
                )

            write_accuracy_summary(output_dir)

            summary = (output_dir / "accuracy_summary.md").read_text(
                encoding="utf-8"
            )
            self.assertIn("| Training accuracy | 70.00% | 14.14 percentage points | 2 |", summary)
            self.assertIn("| Validation accuracy | 70.00% | 14.14 percentage points | 2 |", summary)
            self.assertIn("| Testing accuracy | 80.00% | 14.14 percentage points | 2 |", summary)
            self.assertTrue((output_dir / "accuracy_summary.csv").is_file())

    def test_binary_classifier_outputs_two_logits(self) -> None:
        model = BinaryClassifier()
        logits = model(torch.randn(2, 3, 64, 64))

        self.assertEqual(tuple(logits.shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
