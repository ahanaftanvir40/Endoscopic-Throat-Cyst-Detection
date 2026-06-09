"""
Evaluation Orchestrator — Endoscopic Throat Anomaly Detection
=============================================================

Ties together every evaluation framework component and produces
thesis-ready outputs: tables, figures, statistical tests, LaTeX.

Usage
-----
    # Full evaluation (requires unannotated/ and segmented/ directories):
    python evaluation/run_evaluation.py

    # Dry-run: load models, check shapes, skip data I/O:
    python evaluation/run_evaluation.py --dry-run

    # Skip slow statistical tests (cross-validation):
    python evaluation/run_evaluation.py --skip-stats

Output
------
    evaluation/results/complete_results.json   — all raw metrics
    evaluation/results/summary.json            — human-readable summary
    evaluation/results/statistical_tests.json  — CV + significance tests
    evaluation/thesis_figures/                 — PNG/EPS/PDF plots
    evaluation/thesis_tables.tex               — LaTeX comparison tables
    evaluation/thesis_figures.tex              — LaTeX figure references
    THESIS_EVALUATION_RESULTS.md              — updated with real numbers
"""

import os
import sys

# Ensure UTF-8 output encoding for console prints on Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass
import json
import argparse
import warnings
import time
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

# ---------------------------------------------------------------------------
# Path setup — allow running from project root or from evaluation/
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "KD_Train"))
sys.path.insert(0, str(PROJECT_ROOT / "Decoder"))

# ---------------------------------------------------------------------------
# Checkpoint and data paths (relative to project root)
# ---------------------------------------------------------------------------
KD_CHECKPOINT = PROJECT_ROOT / "KD_Train" / "checkpoints_multitask" / "best_multitask_student.pth"
FULL_CHECKPOINT = PROJECT_ROOT / "full_pipeline_checkpoints" / "best_full_model.pth"
IMAGE_ROOT = PROJECT_ROOT / "unannotated"
MASK_ROOT = PROJECT_ROOT / "segmented"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
FIGURES_DIR = PROJECT_ROOT / "evaluation" / "thesis_figures"

NUM_CLASSES = 8
BATCH_SIZE = 4
IMAGE_SIZE = 224


# ===========================================================================
# Model Adapter Wrappers
# ===========================================================================
# Every model must return a dict with at least one of:
#   'classification' — (B, num_classes) logits
#   'segmentation'   — (B, 1, H, W) raw logits (NOT sigmoid'd)
# The adapters below normalise the heterogeneous outputs from each baseline.

class _StandardWrapper(nn.Module):
    """
    Wraps a model whose forward() already returns the correct dict keys
    ('classification', 'segmentation'). Acts as identity but ensures
    'logits' is promoted to 'classification' if needed.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.model(x)
        if isinstance(out, dict):
            # Promote 'logits' to 'classification' if the primary key is missing
            if "logits" in out and "classification" not in out:
                out = dict(out)          # shallow copy so we don't mutate
                out["classification"] = out["logits"]
            return out
        # Bare tensor → classification only
        return {"classification": out}


class _ClassificationOnlyWrapper(nn.Module):
    """
    For models that output only classification logits (no segmentation).
    Used for MobileViT-XXS classification-only variant.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.model(x)
        if isinstance(out, dict):
            cls = out.get("classification", out.get("logits", None))
            if cls is None:
                raise ValueError(f"Model output has no 'classification' or 'logits' key: {list(out.keys())}")
            return {"classification": cls}
        return {"classification": out}


class _SegmentationOnlyWrapper(nn.Module):
    """
    For ablation models that output only segmentation (no classification head).
    PerformanceMetrics skips classification metrics when the key is absent.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        out = self.model(x)
        if isinstance(out, dict):
            return {"segmentation": out.get("segmentation", next(iter(out.values())))}
        return {"segmentation": out}


# ===========================================================================
# Test DataLoader Builder
# ===========================================================================

def _eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def _mask_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])


def build_test_dataloader(dry_run: bool = False) -> DataLoader:
    """
    Build the shared test DataLoader using the same 60/20/20 split (seed=42)
    that was used during training.

    In dry-run mode returns a tiny synthetic DataLoader so every code path
    can be exercised without needing the data directory.
    """
    if dry_run:
        print("  [dry-run] Using synthetic DataLoader (32 samples, 4 per batch)")
        images = torch.randn(32, 3, IMAGE_SIZE, IMAGE_SIZE)
        labels = torch.randint(0, NUM_CLASSES, (32,))
        masks = torch.zeros(32, 1, IMAGE_SIZE, IMAGE_SIZE)
        dataset = list(zip(images, masks, labels))
        return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Data directory not found: {IMAGE_ROOT}\n"
            "Run pre-processing/index.py first, or use --dry-run."
        )

    from multitask_index import MultiTaskThroatDataset

    full_dataset = MultiTaskThroatDataset(
        str(IMAGE_ROOT),
        str(MASK_ROOT),
        transform=_eval_transform(),
        mask_transform=_mask_transform(),
    )

    total = len(full_dataset)
    train_size = int(0.6 * total)
    val_size = int(0.2 * total)
    test_size = total - train_size - val_size

    # Reproduce the exact same split used in training (seed=42)
    _, _, test_dataset = torch.utils.data.random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    print(f"  Test set: {len(test_dataset)} samples")
    return DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )


# ===========================================================================
# Individual Model Loaders
# ===========================================================================

def load_proposed_model(dry_run: bool = False) -> Optional[nn.Module]:
    """Load the full proposed pipeline (EfficientNet-B0 encoder + BiFPN+U-Net decoder)."""
    print("\n  Loading Proposed Full Pipeline...")
    try:
        from decoder import FullMultiTaskModel

        encoder_ckpt = str(KD_CHECKPOINT) if KD_CHECKPOINT.exists() else None
        model = FullMultiTaskModel(
            num_classes=NUM_CLASSES,
            encoder_checkpoint=encoder_ckpt,
            freeze_encoder=True,
        )

        if not dry_run and FULL_CHECKPOINT.exists():
            ckpt = torch.load(FULL_CHECKPOINT, map_location="cpu")
            state = ckpt.get("model_state_dict", ckpt)
            model.load_state_dict(state, strict=False)
            print(f"    Loaded decoder weights from {FULL_CHECKPOINT.name}")

        return _StandardWrapper(model)
    except Exception as e:
        print(f"    WARNING: Could not load proposed model — {e}")
        return None


def load_ablation_models(dry_run: bool = False) -> Dict[str, Optional[nn.Module]]:
    """Load all four ablation variants."""
    from evaluation.baselines.ablation_studies import (
        AblationEncoderOnly,
        AblationSimpleDecoder,
        AblationNoMultiTask,
        AblationNoKnowledgeDistillation,
    )

    encoder_ckpt = str(KD_CHECKPOINT)
    results: Dict[str, Optional[nn.Module]] = {}

    specs = [
        ("Ablation: Encoder Only",       AblationEncoderOnly,               {"encoder_checkpoint": encoder_ckpt}),
        ("Ablation: Simple Decoder",      AblationSimpleDecoder,             {"encoder_checkpoint": encoder_ckpt}),
        ("Ablation: No Multi-Task",       AblationNoMultiTask,               {"encoder_checkpoint": encoder_ckpt}),
        ("Ablation: No Knowledge Distil", AblationNoKnowledgeDistillation,   {}),
    ]

    for name, cls, kwargs in specs:
        print(f"\n  Loading {name}...")
        try:
            model = cls(num_classes=NUM_CLASSES, **kwargs)
            # Choose wrapper based on which keys the ablation returns
            sample = model(torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE))
            if "segmentation" in sample and "classification" not in sample:
                wrapped = _SegmentationOnlyWrapper(model)
            else:
                wrapped = _StandardWrapper(model)
            results[name] = wrapped
            print(f"    OK  ({sum(p.numel() for p in model.parameters()):,} params)")
        except Exception as e:
            print(f"    WARNING: Could not load {name} — {e}")
            results[name] = None

    return results


def load_mobilevit(dry_run: bool = False) -> Optional[nn.Module]:
    """Load MobileViT-XXS baseline (classification only).

    Loads trained weights from evaluation/baselines/checkpoints/best_mobilevit.pth
    if available (produced by train_mobilevit.py), otherwise uses ImageNet
    pre-trained weights so the model is still comparable as a baseline.
    """
    print("\n  Loading MobileViT-XXS...")
    try:
        from evaluation.baselines.mobilevit_xxs import MobileViTXXS
        model = MobileViTXXS(num_classes=NUM_CLASSES, pretrained=not dry_run)

        ckpt_path = PROJECT_ROOT / "evaluation" / "baselines" / "checkpoints" / "best_mobilevit.pth"
        if ckpt_path.exists() and not dry_run:
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            val_acc = ckpt.get("val_metrics", {}).get("accuracy", "?")
            print(f"    Loaded trained checkpoint (val_acc={val_acc})")
        else:
            print("    No trained checkpoint found — using ImageNet pre-trained weights")

        wrapped = _ClassificationOnlyWrapper(model)
        print(f"    OK  ({sum(p.numel() for p in model.parameters()):,} params)")
        return wrapped
    except Exception as e:
        print(f"    WARNING: Could not load MobileViT-XXS — {e}")
        return None


def load_mednext_mamba(dry_run: bool = False) -> Optional[nn.Module]:
    """Load UNetR++ baseline (classification + segmentation).

    Loads trained weights from evaluation/baselines/checkpoints/best_mednext_mamba.pth
    if available (produced by train_mednext_mamba.py), otherwise uses random
    initialisation as a structural baseline.
    """
    print("\n  Loading UNetR++...")
    try:
        from evaluation.baselines.mednext_mamba import create_mednext_mamba_baseline
        model = create_mednext_mamba_baseline(num_classes=NUM_CLASSES)

        ckpt_path = PROJECT_ROOT / "evaluation" / "baselines" / "checkpoints" / "best_mednext_mamba.pth"
        if ckpt_path.exists() and not dry_run:
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            val_metrics = ckpt.get("val_metrics", {})
            print(f"    Loaded trained checkpoint "
                  f"(val_acc={val_metrics.get('accuracy', '?')}, "
                  f"val_dice={val_metrics.get('dice', '?')})")
        else:
            print("    No trained checkpoint found — using random initialisation")

        wrapped = _StandardWrapper(model)
        print(f"    OK  ({sum(p.numel() for p in model.parameters()):,} params)")
        return wrapped
    except Exception as e:
        print(f"    WARNING: Could not load UNetR++ — {e}")
        return None


def load_transunet_swinunet(dry_run: bool = False, include: bool = False) -> Optional[nn.Module]:
    """Load TransUNet + Swin-UNet baselines.

    These are real implementations with actual forward passes.
    If checkpoints are provided, they will be loaded; otherwise
    models use random initialization.
    """
    print("\n  Loading TransUNet + Swin-UNet baselines...")
    try:
        from evaluation.baselines.transunet_swinunet import create_sota_baseline

        trans_ckpt = PROJECT_ROOT / "evaluation" / "baselines" / "checkpoints" / "transunet_finetuned" / "best.pth"
        swin_ckpt = PROJECT_ROOT / "evaluation" / "baselines" / "checkpoints" / "swinunet_finetuned" / "best.pth"

        params = {}
        if trans_ckpt.exists() and not dry_run:
            params["trans_checkpoint"] = str(trans_ckpt)
        if swin_ckpt.exists() and not dry_run:
            params["swin_checkpoint"] = str(swin_ckpt)

        # Request both adapters from the factory
        models = create_sota_baseline(
            model_type="both",
            num_classes=NUM_CLASSES,
            device="cpu",
            trans_checkpoint=params.get("trans_checkpoint"),
            swin_checkpoint=params.get("swin_checkpoint"),
        )

        if isinstance(models, dict):
            wrapped_models: Dict[str, nn.Module] = {}
            for key, mdl in models.items():
                wrapped_models[key] = _StandardWrapper(mdl)
            print("    OK  (real TransUNet and Swin-UNet baselines loaded)")
            return wrapped_models

        # Fallback: single model
        wrapped = _StandardWrapper(models)
        print("    OK  (real baseline loaded)")
        return wrapped
    except Exception as e:
        print(f"    WARNING: Could not load TransUNet/Swin-UNet — {e}")
        return None


def build_model_registry(dry_run: bool = False, include_sota: bool = False) -> Dict[str, nn.Module]:
    """
    Collect all models to evaluate.

    Returns a dict: {display_name: wrapped_model}.
    Models that fail to load are omitted with a warning.
    """
    print("\n" + "=" * 60)
    print("Loading Models")
    print("=" * 60)

    registry: Dict[str, nn.Module] = {}

    # Proposed model
    m = load_proposed_model(dry_run)
    if m is not None:
        registry["Proposed (Full Pipeline)"] = m

    # Ablations
    ablations = load_ablation_models(dry_run)
    for name, m in ablations.items():
        if m is not None:
            registry[name] = m

    # Baselines
    m = load_mobilevit(dry_run)
    if m is not None:
        registry["MobileViT-XXS"] = m

    m = load_mednext_mamba(dry_run)
    if m is not None:
        registry["UNetR++"] = m

    # Load TransUNet and Swin-UNet (real implementations)
    m = load_transunet_swinunet(dry_run, include=include_sota)
    if m is not None:
        # If loader returned multiple models as a dict, register them
        # separately so each baseline is evaluated on its own.
        if isinstance(m, dict):
            for short_name, model in m.items():
                display = f"{short_name.capitalize()} (SOTA baseline)"
                registry[display] = model
        else:
            registry["TransUNet/Swin-UNet"] = m
    else:
        print(f"\n  TransUNet + Swin-UNet: SKIPPED (could not load)")

    print(f"\nTotal models loaded: {len(registry)}")
    return registry


# ===========================================================================
# Phase 1: Run ComprehensiveEvaluator on every model
# ===========================================================================

def run_evaluations(
    model_registry: Dict[str, nn.Module],
    test_loader: DataLoader,
    device: torch.device,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Evaluate all models and return the combined results dict."""
    from evaluation.comprehensive_evaluator import ComprehensiveEvaluator

    evaluator = ComprehensiveEvaluator()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in model_registry.items():
        try:
            evaluator.evaluate_model(model, test_loader, name, device=device)
        except Exception as e:
            print(f"\n  ERROR evaluating {name}: {e}")
            import traceback
            traceback.print_exc()

    evaluator.save_results(str(RESULTS_DIR))
    return dict(evaluator.results)


# ===========================================================================
# Phase 2: Comparative analysis — tables in all formats
# ===========================================================================

def run_comparative_analysis():
    """Generate comparison tables from saved results JSON."""
    print("\n" + "=" * 60)
    print("Phase 2: Comparative Analysis")
    print("=" * 60)

    results_file = RESULTS_DIR / "complete_results.json"
    if not results_file.exists():
        print("  No results file found — skipping comparative analysis.")
        return

    from evaluation.comparative_analysis import ComparativeAnalysis

    analysis = ComparativeAnalysis(results_dir=str(RESULTS_DIR))

    if not analysis.models:
        print("  No models in results — skipping.")
        return

    output_dir = str(RESULTS_DIR)
    analysis.generate_all_tables(output_dir=output_dir)
    report = analysis.generate_summary_report(output_dir=output_dir)
    print(f"  Summary report: {report}")

    trade_offs = analysis.analyze_trade_offs()
    print(f"  Trade-off analysis: Pareto frontier computed "
          f"({len(trade_offs.get('pareto_frontier', []))} models on frontier)")


# ===========================================================================
# Phase 3: Visualizations
# ===========================================================================

def run_visualizations():
    """Generate all publication-quality figures."""
    print("\n" + "=" * 60)
    print("Phase 3: Visualizations")
    print("=" * 60)

    results_file = RESULTS_DIR / "complete_results.json"
    if not results_file.exists():
        print("  No results file found — skipping visualizations.")
        return

    with open(results_file, encoding='utf-8') as f:
        all_results = json.load(f)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    from evaluation.visualization import ThesisVisualizer, LaTeXReportGenerator

    visualizer = ThesisVisualizer(results_dir=str(RESULTS_DIR))
    visualizer.output_dir = FIGURES_DIR

    try:
        visualizer.create_performance_comparison_chart()
        print("  Performance comparison chart: done")
    except Exception as e:
        print(f"  WARNING performance chart: {e}")

    try:
        visualizer.create_resource_comparison_chart()
        print("  Resource comparison chart: done")
    except Exception as e:
        print(f"  WARNING resource chart: {e}")

    try:
        visualizer.create_efficiency_accuracy_tradeoff()
        print("  Efficiency-accuracy scatter: done")
    except Exception as e:
        print(f"  WARNING efficiency scatter: {e}")

    try:
        visualizer.create_pareto_frontier()
        print("  Pareto frontier plot: done")
    except Exception as e:
        print(f"  WARNING pareto plot: {e}")

    # LaTeX figure references
    try:
        latex_gen = LaTeXReportGenerator(results_dir=str(RESULTS_DIR))
        latex_gen.output_dir = PROJECT_ROOT / "evaluation"
        latex_gen.save_thesis_tables()
        print("  thesis_tables.tex: done")
        latex_gen.save_figure_inclusions()
        print("  thesis_figures.tex: done")
    except Exception as e:
        print(f"  WARNING LaTeX generation: {e}")


def _build_viz_summary(all_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Flatten ComprehensiveEvaluator results into the summary dict shape
    expected by ThesisVisualizer (model_name → flat metric dict).
    """
    summary: Dict[str, Any] = {}
    for model_name, data in all_results.items():
        entry: Dict[str, Any] = {"model_name": model_name}

        # Resources
        res = data.get("resources", {})
        entry["parameters"] = res.get("parameters", {}).get("total", 0)
        entry["model_size_mb"] = res.get("model_size", {}).get("size_mb", 0)
        entry["inference_time_ms"] = res.get("timing", {}).get("mean_ms", 0)
        entry["fps"] = res.get("fps", {}).get("fps", 0)
        entry["gpu_memory_mb"] = res.get("memory", {}).get("gpu_memory_mb", 0)

        # Performance — classification
        cls = data.get("performance", {}).get("classification", {})
        entry["accuracy"] = cls.get("accuracy", None)
        entry["precision"] = cls.get("precision", None)
        entry["recall"] = cls.get("recall", None)
        entry["f1"] = cls.get("f1", None)
        entry["auc"] = cls.get("auc_macro", None)

        # Performance — segmentation
        seg = data.get("performance", {}).get("segmentation", {})
        entry["dice"] = seg.get("dice", None)
        entry["iou"] = seg.get("iou", None)

        # Efficiency
        eff = data.get("efficiency", {})
        entry["efficiency_score"] = eff.get("efficiency_score", None)

        summary[model_name] = entry
    return summary


# ===========================================================================
# Phase 4: Statistical validation
# ===========================================================================

def _collect_classification_data(dataset) -> tuple:
    """Stack images and labels from a Dataset or Subset (image, mask, label) tuples."""
    import numpy as np
    from torch.utils.data import Subset

    if isinstance(dataset, Subset):
        base = dataset.dataset
        indices = dataset.indices
    else:
        base = dataset
        indices = range(len(dataset))

    images, labels = [], []
    for idx in indices:
        img, _mask, label = base[idx]
        images.append(img.numpy())
        labels.append(int(label))

    return np.stack(images), np.array(labels)


def run_statistical_tests(
    model_registry: Dict[str, nn.Module],
    test_loader: DataLoader,
    device: torch.device,
    skip_stats: bool = False,
):
    """Run cross-validation, bootstrap CIs, and paired significance tests."""
    print("\n" + "=" * 60)
    print("Phase 4: Statistical Validation")
    print("=" * 60)

    if skip_stats:
        print("  Skipped (--skip-stats flag set).")
        return

    try:
        from evaluation.statistical_tests import StatisticalValidator

        validator = StatisticalValidator(n_folds=5, n_bootstrap=500)
        X, y = _collect_classification_data(test_loader.dataset)
        print(f"  Collected {len(y)} samples for cross-validation")

        for name, model in model_registry.items():
            print(f"\n  Cross-validating: {name}")
            try:
                validator.validate_single_model(
                    model=model,
                    X=X,
                    y=y,
                    device=device,
                    model_name=name,
                )
            except Exception as e:
                print(f"    WARNING: CV failed for {name} — {e}")

        # Pairwise significance tests between proposed model and baselines
        import numpy as np

        proposed = "Proposed (Full Pipeline)"
        if proposed in validator.results and len(validator.results) > 1:
            proposed_folds = [
                m["accuracy"]
                for m in validator.results[proposed]["cross_validation"]["fold_metrics"]
            ]
            comparisons = {}
            for other, other_results in validator.results.items():
                if other == proposed or other == "comparisons":
                    continue
                try:
                    other_folds = [
                        m["accuracy"]
                        for m in other_results["cross_validation"]["fold_metrics"]
                    ]
                    comparisons[f"{proposed} vs {other}"] = validator.compare_models(
                        np.array(proposed_folds),
                        np.array(other_folds),
                    )
                    print(f"  Significance test: {proposed} vs {other} — done")
                except Exception as e:
                    print(f"  WARNING significance test failed ({other}): {e}")
            if comparisons:
                validator.results["comparisons"] = comparisons

        validator.save_results(str(RESULTS_DIR / "statistical_tests.json"))
        print(f"\n  Statistical results saved.")

    except Exception as e:
        print(f"  WARNING: Statistical validation failed — {e}")
        import traceback
        traceback.print_exc()


# ===========================================================================
# Phase 5: Update THESIS_EVALUATION_RESULTS.md with real numbers
# ===========================================================================

def update_thesis_results_md(all_results: Dict[str, Any]):
    """Replace TBD placeholders in THESIS_EVALUATION_RESULTS.md with real values."""
    print("\n" + "=" * 60)
    print("Phase 5: Updating THESIS_EVALUATION_RESULTS.md")
    print("=" * 60)

    md_path = PROJECT_ROOT / "THESIS_EVALUATION_RESULTS.md"
    if not md_path.exists():
        print("  THESIS_EVALUATION_RESULTS.md not found — skipping.")
        return

    with open(md_path, encoding='utf-8') as f:
        content = f.read()

    summary = _build_viz_summary(all_results)

    replacements: Dict[str, str] = {}
    for model_name, entry in summary.items():
        # Build short label for pattern matching inside the MD table rows
        label_map = {
            "Proposed (Full Pipeline)": "Proposed (Full)",
            "Ablation: Encoder Only": "Encoder Only",
            "MobileViT-XXS": "MobileViT-XXS",
            "UNetR++": "UNetR++",
        }
        label = label_map.get(model_name, model_name)

        if entry.get("accuracy") is not None:
            acc_str = f"{entry['accuracy'] * 100:.2f}%"
            # Replace "TBD" accuracy in rows that contain this model label
            content = _replace_tbd_in_row(content, label, "Accuracy", acc_str)

        if entry.get("dice") is not None:
            dice_str = f"{entry['dice']:.3f}"
            content = _replace_tbd_in_row(content, label, "Dice", dice_str)

        if entry.get("inference_time_ms") is not None:
            time_str = f"{entry['inference_time_ms']:.1f}ms"
            content = _replace_tbd_in_row(content, label, "InferenceTime", time_str)

    with open(md_path, "w", encoding='utf-8') as f:
        f.write(content)
    print(f"  Updated: {md_path.name}")


def _replace_tbd_in_row(content: str, row_label: str, _col: str, value: str) -> str:
    """
    Replace the first 'TBD' occurrence in any line that contains row_label.
    This is intentionally simple: it handles the common case without
    fragile regex that could corrupt the document.
    """
    lines = content.split("\n")
    for i, line in enumerate(lines):
        if row_label in line and "TBD" in line:
            lines[i] = line.replace("TBD", value, 1)
    return "\n".join(lines)


# ===========================================================================
# Main Entry Point
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full evaluation pipeline for thesis comparison."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load models and run on synthetic data — no data directory needed.",
    )
    parser.add_argument(
        "--skip-stats",
        action="store_true",
        help="Skip cross-validation and statistical significance tests (saves time).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device: 'cuda', 'cpu', or 'mps'. Auto-detected if omitted.",
    )
    parser.add_argument(
        "--include-medsam2",
        action="store_true",
        help="Force include MedSAM2+nnU-Net adapter even without external checkpoints (may return dummy outputs).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------
    # Device selection
    # ------------------------------------------------------------------
    if args.device:
        # If user requested a specific device, try to honour it but
        # validate that CUDA/MPS support is actually available. Fall
        # back to CPU with a clear warning when requested device can't
        # be initialised (common on CPU-only builds of PyTorch).
        requested = args.device
        try:
            # If CUDA was requested but PyTorch wasn't built with CUDA,
            # constructing a torch.device('cuda') succeeds but moving
            # tensors/models will fail. Proactively check availability.
            if requested.startswith('cuda') and not torch.cuda.is_available():
                print(f"WARNING: CUDA requested but not available in this PyTorch build. Using CPU instead.")
                device = torch.device('cpu')
            elif requested == 'mps' and not (hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()):
                print(f"WARNING: MPS requested but not available. Using CPU instead.")
                device = torch.device('cpu')
            else:
                device = torch.device(requested)
        except Exception:
            print(f"WARNING: Could not use requested device '{requested}'. Falling back to CPU.")
            device = torch.device('cpu')
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("=" * 70)
    print("Endoscopic Throat Anomaly Detection — Evaluation Pipeline")
    print("=" * 70)
    print(f"  Device:   {device}")
    print(f"  Dry-run:  {args.dry_run}")
    print(f"  Stats:    {'disabled' if args.skip_stats else 'enabled'}")
    print(f"  Results -> {RESULTS_DIR}")
    print(f"  Figures -> {FIGURES_DIR}")
    print("=" * 70)

    start_total = time.time()

    # ------------------------------------------------------------------
    # Build test dataloader
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Building Test DataLoader")
    print("=" * 60)
    test_loader = build_test_dataloader(dry_run=args.dry_run)

    # ------------------------------------------------------------------
    # Load all models
    # ------------------------------------------------------------------
    model_registry = build_model_registry(dry_run=args.dry_run, include_sota=args.include_medsam2)

    if not model_registry:
        print("\nERROR: No models could be loaded. Aborting.")
        sys.exit(1)

    if args.dry_run:
        print("\n[dry-run] Model shape check:")
        sample_batch = next(iter(test_loader))
        images = sample_batch[0].to(device)
        for name, model in model_registry.items():
            model.eval().to(device)
            with torch.no_grad():
                try:
                    out = model(images)
                    keys = list(out.keys())
                    shapes = {k: tuple(v.shape) for k, v in out.items()}
                    print(f"  {name}: {keys}  shapes={shapes}")
                except Exception as e:
                    print(f"  {name}: ERROR — {e}")
        elapsed = time.time() - start_total
        print(f"\n[dry-run] Complete in {elapsed:.1f}s — all imports OK.")
        return

    # ------------------------------------------------------------------
    # Phase 1: Evaluate all models
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Phase 1: Model Evaluation")
    print("=" * 60)
    all_results = run_evaluations(model_registry, test_loader, device, dry_run=args.dry_run)

    # ------------------------------------------------------------------
    # Phase 2: Comparative analysis tables
    # ------------------------------------------------------------------
    run_comparative_analysis()

    # ------------------------------------------------------------------
    # Phase 3: Visualizations + LaTeX
    # ------------------------------------------------------------------
    run_visualizations()

    # ------------------------------------------------------------------
    # Phase 4: Statistical validation
    # ------------------------------------------------------------------
    run_statistical_tests(
        model_registry, test_loader, device, skip_stats=args.skip_stats
    )

    # ------------------------------------------------------------------
    # Phase 5: Update thesis MD
    # ------------------------------------------------------------------
    update_thesis_results_md(all_results)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - start_total
    print("\n" + "=" * 70)
    print(f"Evaluation complete in {elapsed / 60:.1f} minutes")
    print(f"  Results:          {RESULTS_DIR}/complete_results.json")
    print(f"  Figures:          {FIGURES_DIR}/")
    print(f"  LaTeX tables:     evaluation/thesis_tables.tex")
    print(f"  LaTeX figures:    evaluation/thesis_figures.tex")
    print(f"  Thesis summary:   THESIS_EVALUATION_RESULTS.md")
    print("=" * 70)


if __name__ == "__main__":
    main()
