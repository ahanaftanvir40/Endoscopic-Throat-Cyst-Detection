"""
Comprehensive Evaluator Framework for Throat Anomaly Detection Models

Unified evaluation system for profiling computational resources and computing
performance metrics across all models (proposed, baselines, ablations).

Components:
1. Resource Profiling: CPU, GPU, memory, execution time
2. Performance Metrics: Classification and segmentation metrics
3. Efficiency Analysis: FPS, FLOPs, efficiency scores
"""

import torch
import torch.nn as nn
import time
import psutil
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict
import json
import os
from pathlib import Path


class ResourceProfiler:
    """
    Profile computational resource usage of deep learning models.

    Measures:
    - Parameter count and model size
    - Memory usage (CPU and GPU)
    - Inference time and FPS
    - CPU and GPU utilization
    """

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _get_model_device(self, model: nn.Module) -> torch.device:
        """Return the device of the model's parameters or buffers, fallback to CPU.

        Some adapter models may have zero parameters (adapter interfaces); in
        that case we should not raise StopIteration — default to CPU so the
        profiling functions can still run (they will exercise forward() on CPU).
        """
        try:
            return next(model.parameters()).device
        except StopIteration:
            try:
                return next(model.buffers()).device
            except StopIteration:
                return torch.device('cpu')

    def count_parameters(self, model: nn.Module) -> Dict[str, int]:
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = total - trainable

        return {
            'total': total,
            'trainable': trainable,
            'frozen': frozen,
            'total_readable': f"{total:,}",
            'trainable_readable': f"{trainable:,}",
            'frozen_readable': f"{frozen:,}"
        }

    def get_model_size(self, model: nn.Module) -> Dict[str, float]:
        """Calculate model size in MB."""
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())

        total_size_bytes = param_size + buffer_size
        total_size_mb = total_size_bytes / (1024 * 1024)

        return {
            'size_bytes': total_size_bytes,
            'size_mb': total_size_mb,
            'size_gb': total_size_mb / 1024
        }

    def measure_inference_time(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> Dict[str, float]:
        """
        Measure average inference time with warmup.

        Returns:
            Dictionary with timing statistics in milliseconds
        """
        model.eval()
        device = self._get_model_device(model)

        times = []

        # Warmup runs
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= warmup_runs:
                    break
                if isinstance(batch, (tuple, list)):
                    x = batch[0].to(device)
                else:
                    x = batch.to(device)
                _ = model(x)

        # Timed runs
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= num_runs:
                    break
                if isinstance(batch, (tuple, list)):
                    x = batch[0].to(device)
                else:
                    x = batch.to(device)

                # Synchronize for accurate timing
                if device.type == 'cuda':
                    torch.cuda.synchronize()

                start = time.perf_counter()
                _ = model(x)

                if device.type == 'cuda':
                    torch.cuda.synchronize()

                end = time.perf_counter()
                times.append((end - start) * 1000)  # Convert to ms

        times = np.array(times)

        return {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'median_ms': float(np.median(times)),
            'min_ms': float(np.min(times)),
            'max_ms': float(np.max(times)),
            'total_runs': len(times)
        }

    def compute_fps(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader
    ) -> Dict[str, float]:
        """
        Compute frames per second (FPS).

        Returns:
            Dictionary with FPS statistics
        """
        timing_stats = self.measure_inference_time(model, dataloader, num_runs=50)

        mean_time_sec = timing_stats['mean_ms'] / 1000

        return {
            'fps': 1.0 / mean_time_sec if mean_time_sec > 0 else 0,
            'avg_inference_time_sec': mean_time_sec,
            'inference_time_ms': timing_stats['mean_ms']
        }

    def measure_memory_usage(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device
    ) -> Dict[str, float]:
        """
        Measure memory usage during inference.

        Returns:
            Dictionary with memory statistics in MB
        """
        model.eval()
        process = psutil.Process(os.getpid())

        # Baseline memory
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline_gpu = torch.cuda.memory_allocated() / (1024 * 1024)
        else:
            baseline_gpu = 0

        baseline_cpu = process.memory_info().rss / (1024 * 1024)

        # Measure peak memory during inference
        peak_memory_cpu = baseline_cpu
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, (tuple, list)):
                    x = batch[0].to(device)
                else:
                    x = batch.to(device)

                _ = model(x)

                peak_memory_cpu = max(
                    peak_memory_cpu,
                    process.memory_info().rss / (1024 * 1024)
                )

                if device.type == 'cuda':
                    torch.cuda.synchronize()

                # Just measure first batch for peak
                break

        if device.type == 'cuda':
            peak_gpu = torch.cuda.max_memory_allocated() / (1024 * 1024)
        else:
            peak_gpu = 0

        return {
            'cpu_memory_mb': peak_memory_cpu - baseline_cpu,
            'gpu_memory_mb': peak_gpu - baseline_gpu,
            'baseline_cpu_mb': baseline_cpu,
            'baseline_gpu_mb': baseline_gpu,
            'peak_cpu_mb': peak_memory_cpu,
            'peak_gpu_mb': peak_gpu
        }

    def measure_cpu_utilization(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        duration_sec: int = 10
    ) -> Dict[str, float]:
        """
        Measure CPU utilization during sustained inference.

        Returns:
            Dictionary with CPU utilization statistics
        """
        model.eval()
        device = self._get_model_device(model)

        cpu_percents = []
        start_time = time.time()

        with torch.no_grad():
            for batch in dataloader:
                if time.time() - start_time > duration_sec:
                    break

                if isinstance(batch, (tuple, list)):
                    x = batch[0].to(device)
                else:
                    x = batch.to(device)

                cpu_percent = psutil.cpu_percent(interval=0.1)
                cpu_percents.append(cpu_percent)

                _ = model(x)

        if cpu_percents:
            return {
                'mean_cpu_percent': float(np.mean(cpu_percents)),
                'max_cpu_percent': float(np.max(cpu_percents)),
                'min_cpu_percent': float(np.min(cpu_percents)),
                'samples': len(cpu_percents)
            }
        else:
            return {
                'mean_cpu_percent': 0,
                'max_cpu_percent': 0,
                'min_cpu_percent': 0,
                'samples': 0
            }

    def profile_model_resources(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        model_name: str = "Unknown"
    ) -> Dict[str, Any]:
        """
        Complete resource profiling of a model.

        Args:
            model: PyTorch model to profile
            dataloader: Data loader for test data
            model_name: Name of the model for reporting

        Returns:
            Dictionary with all resource metrics
        """
        print(f"\nProfiling resources for: {model_name}")

        device = self._get_model_device(model)

        # 1. Parameter count
        params = self.count_parameters(model)
        print(f"  Parameters: {params['total_readable']} total, {params['trainable_readable']} trainable")

        # 2. Model size
        size = self.get_model_size(model)
        print(f"  Model size: {size['size_mb']:.2f} MB")

        # 3. Inference time
        timing = self.measure_inference_time(model, dataloader)
        print(f"  Inference time: {timing['mean_ms']:.2f} ± {timing['std_ms']:.2f} ms")

        # 4. FPS
        fps = self.compute_fps(model, dataloader)
        print(f"  FPS: {fps['fps']:.2f}")

        # 5. Memory usage
        memory = self.measure_memory_usage(model, dataloader, device)
        print(f"  GPU memory: {memory['gpu_memory_mb']:.2f} MB")
        print(f"  CPU memory: {memory['cpu_memory_mb']:.2f} MB")

        return {
            'model_name': model_name,
            'parameters': params,
            'model_size': size,
            'timing': timing,
            'fps': fps,
            'memory': memory,
            'device': str(device)
        }


class PerformanceMetrics:
    """
    Compute classification and segmentation performance metrics.

    Metrics:
    - Classification: Accuracy, Precision, Recall, F1, AUC
    - Segmentation: Dice, IoU, Precision, Recall
    - Per-class metrics
    - Confusion matrices
    """

    def __init__(self):
        self.num_classes = 8
        self.class_names = ['cyst', 'growth', 'inflammation', 'lesion',
                           'nodules', 'normal', 'polyp', 'swelling']

    def compute_classification_metrics(
        self,
        y_true: torch.Tensor,
        y_pred: torch.Tensor,
        y_proba: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        Compute classification metrics.

        Args:
            y_true: Ground truth labels (N,)
            y_pred: Predicted labels (N,)
            y_proba: Prediction probabilities (N, num_classes) for AUC

        Returns:
            Dictionary with classification metrics
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            confusion_matrix, roc_auc_score, classification_report
        )

        # Convert to numpy
        y_true_np = y_true.cpu().numpy() if isinstance(y_true, torch.Tensor) else y_true
        y_pred_np = y_pred.cpu().numpy() if isinstance(y_pred, torch.Tensor) else y_pred

        # Basic metrics
        accuracy = accuracy_score(y_true_np, y_pred_np)
        precision = precision_score(y_true_np, y_pred_np, average='weighted', zero_division=0)
        recall = recall_score(y_true_np, y_pred_np, average='weighted', zero_division=0)
        f1 = f1_score(y_true_np, y_pred_np, average='weighted', zero_division=0)

        # Confusion matrix
        conf_matrix = confusion_matrix(y_true_np, y_pred_np)

        # Per-class metrics
        per_class_precision = precision_score(y_true_np, y_pred_np, average=None, zero_division=0)
        per_class_recall = recall_score(y_true_np, y_pred_np, average=None, zero_division=0)
        per_class_f1 = f1_score(y_true_np, y_pred_np, average=None, zero_division=0)

        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'confusion_matrix': conf_matrix.tolist(),
            'per_class': {
                'precision': per_class_precision.tolist(),
                'recall': per_class_recall.tolist(),
                'f1': per_class_f1.tolist(),
                'classes': self.class_names
            }
        }

        # AUC (requires probabilities)
        if y_proba is not None:
            try:
                y_proba_np = y_proba.cpu().numpy() if isinstance(y_proba, torch.Tensor) else y_proba

                # One-hot encode true labels
                y_true_onehot = np.zeros_like(y_proba_np)
                y_true_onehot[np.arange(len(y_true_np)), y_true_np] = 1

                # Compute macro AUC
                auc_macro = roc_auc_score(y_true_onehot, y_proba_np, average='macro', multi_class='ovr')
                metrics['auc_macro'] = float(auc_macro)

                # Per-class AUC
                auc_per_class = []
                for i in range(self.num_classes):
                    try:
                        auc_i = roc_auc_score(y_true_onehot[:, i], y_proba_np[:, i])
                        auc_per_class.append(float(auc_i))
                    except:
                        auc_per_class.append(0.0)

                metrics['per_class']['auc'] = auc_per_class
            except Exception as e:
                print(f"Warning: Could not compute AUC: {e}")
                metrics['auc_macro'] = None
                metrics['per_class']['auc'] = [None] * self.num_classes

        return metrics

    def compute_segmentation_metrics(
        self,
        y_true: torch.Tensor,
        y_pred: torch.Tensor,
        threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Compute segmentation metrics.

        Args:
            y_true: Ground truth masks (N, 1, H, W) or (N, H, W)
            y_pred: Predicted masks (N, 1, H, W) or (N, H, W)
            threshold: Threshold for binary conversion

        Returns:
            Dictionary with segmentation metrics
        """
        from sklearn.metrics import precision_score, recall_score, f1_score

        # Remove channel dimension if present
        if y_true.dim() == 4:
            y_true = y_true.squeeze(1)
        if y_pred.dim() == 4:
            y_pred = y_pred.squeeze(1)

        # Convert to numpy
        y_true_np = y_true.cpu().numpy() if isinstance(y_true, torch.Tensor) else y_true
        y_pred_np = y_pred.cpu().numpy() if isinstance(y_pred, torch.Tensor) else y_pred

        # Binarize predictions
        y_pred_binary = (y_pred_np > threshold).astype(np.uint8)
        y_true_binary = (y_true_np > threshold).astype(np.uint8)

        # Flatten
        y_true_flat = y_true_binary.flatten()
        y_pred_flat = y_pred_binary.flatten()

        # Dice coefficient
        intersection = np.sum(y_true_flat * y_pred_flat)
        dice = (2. * intersection) / (np.sum(y_true_flat) + np.sum(y_pred_flat) + 1e-8)

        # IoU (Jaccard index)
        union = np.sum(y_true_flat) + np.sum(y_pred_flat) - intersection
        iou = intersection / (union + 1e-8)

        # Precision, Recall, F1
        precision = precision_score(y_true_flat, y_pred_flat, zero_division=0)
        recall = recall_score(y_true_flat, y_pred_flat, zero_division=0)
        f1_seg = f1_score(y_true_flat, y_pred_flat, zero_division=0)

        return {
            'dice': float(dice),
            'iou': float(iou),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1_seg)
        }

    def compute_all_metrics(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device
    ) -> Dict[str, Any]:
        """
        Compute all classification and segmentation metrics for a model.

        Args:
            model: PyTorch model
            dataloader: Data loader with (images, masks, labels)
            device: Device to run on

        Returns:
            Dictionary with all computed metrics
        """
        model.eval()
        all_cls_preds = []
        all_cls_labels = []
        all_cls_proba = []
        all_seg_preds = []
        all_seg_labels = []

        with torch.no_grad():
            for batch in dataloader:
                if len(batch) == 3:
                    images, masks, labels = batch
                elif len(batch) == 2:
                    images, labels = batch
                    masks = None
                else:
                    images = batch[0]
                    labels = None
                    masks = None

                images = images.to(device)

                # Forward pass
                outputs = model(images)

                # Extract classification
                if 'classification' in outputs or 'logits' in outputs:
                    cls_output = outputs.get('classification', outputs.get('logits'))
                    cls_preds = cls_output.argmax(dim=1)
                    cls_proba = torch.softmax(cls_output, dim=1)

                    all_cls_preds.append(cls_preds.cpu())
                    all_cls_proba.append(cls_proba.cpu())

                    if labels is not None:
                        all_cls_labels.append(labels.cpu())

                # Extract segmentation
                if 'segmentation' in outputs and masks is not None:
                    seg_output = outputs['segmentation']
                    all_seg_preds.append(seg_output.cpu())
                    all_seg_labels.append(masks.cpu())

        results = {}

        # Classification metrics
        if all_cls_preds and all_cls_labels:
            cls_preds = torch.cat(all_cls_preds)
            cls_labels = torch.cat(all_cls_labels)
            cls_proba = torch.cat(all_cls_proba) if all_cls_proba else None

            cls_metrics = self.compute_classification_metrics(
                cls_labels, cls_preds, cls_proba
            )
            results['classification'] = cls_metrics

            print(f"  Classification - Acc: {cls_metrics['accuracy']:.4f}, "
                  f"F1: {cls_metrics['f1']:.4f}")

        # Segmentation metrics
        if all_seg_preds and all_seg_labels:
            seg_preds = torch.cat(all_seg_preds)
            seg_labels = torch.cat(all_seg_labels)

            # Resize predictions to match labels if needed
            if seg_preds.shape[-2:] != seg_labels.shape[-2:]:
                seg_preds = torch.nn.functional.interpolate(
                    seg_preds, size=seg_labels.shape[-2:],
                    mode='bilinear', align_corners=False
                )

            seg_metrics = self.compute_segmentation_metrics(seg_labels, seg_preds)
            results['segmentation'] = seg_metrics

            print(f"  Segmentation - Dice: {seg_metrics['dice']:.4f}, "
                  f"IoU: {seg_metrics['iou']:.4f}")

        return results


class EfficiencyAnalyzer:
    """
    Analyze efficiency-accuracy trade-off.

    Computes:
    - Efficiency scores (performance / resource cost)
    - Pareto frontier analysis
    - Resource budget comparisons
    """

    def compute_efficiency_score(
        self,
        performance_metrics: Dict[str, float],
        resource_metrics: Dict[str, float],
        metric_weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """
        Compute efficiency scores.

        Args:
            performance_metrics: Dict with performance metrics (accuracy, dice, etc.)
            resource_metrics: Dict with resource metrics (params, memory, time, etc.)
            metric_weights: Optional weights for different metrics

        Returns:
            Dictionary with efficiency scores
        """
        if metric_weights is None:
            metric_weights = {
                'accuracy': 0.4,
                'dice': 0.3,
                'f1': 0.3
            }

        # Compute weighted performance score
        perf_score = 0
        for metric, weight in metric_weights.items():
            if metric in performance_metrics:
                perf_score += weight * performance_metrics[metric]

        # Resource cost (inverse - lower is better)
        param_cost = resource_metrics.get('parameters', 1) / 1e6  # Normalize to millions
        memory_cost = resource_metrics.get('gpu_memory_mb', 1) / 1000  # Normalize to GB
        time_cost = resource_metrics.get('inference_time_ms', 1) / 1000  # Normalize to seconds

        resource_cost = (param_cost + memory_cost + time_cost) / 3

        # Efficiency score
        efficiency = perf_score / (resource_cost + 1e-8)

        return {
            'performance_score': perf_score,
            'resource_cost': resource_cost,
            'efficiency_score': efficiency,
            'params_score': 1 / (param_cost + 1e-8),
            'memory_score': 1 / (memory_cost + 1e-8),
            'time_score': 1 / (time_cost + 1e-8)
        }


class ComprehensiveEvaluator:
    """
    Main evaluator combining resource profiling, performance metrics, and efficiency analysis.

    Usage:
        evaluator = ComprehensiveEvaluator()
        results = evaluator.evaluate_model(model, test_dataloader, "Model Name")
    """

    def __init__(self):
        self.resource_profiler = ResourceProfiler()
        self.performance_metrics = PerformanceMetrics()
        self.efficiency_analyzer = EfficiencyAnalyzer()
        self.results = defaultdict(dict)

    def evaluate_model(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        model_name: str,
        device: Optional[torch.device] = None
    ) -> Dict[str, Any]:
        """
        Complete evaluation of a model.

        Args:
            model: PyTorch model to evaluate
            dataloader: Test data loader
            model_name: Name of the model
            device: Device to use (auto-detect if None)

        Returns:
            Dictionary with complete evaluation results
        """
        print(f"\n{'='*60}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*60}")

        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Attempt to move model to requested device. If PyTorch wasn't
        # built with CUDA support constructing or initializing CUDA will
        # raise an AssertionError (lazy init). Catch that and fall back
        # to CPU so evaluation can proceed on machines without CUDA.
        try:
            model = model.to(device)
        except AssertionError as e:
            # Common message when torch isn't compiled with CUDA
            if 'Torch not compiled with CUDA enabled' in str(e) or 'CUDA' in str(e):
                print(f"  WARNING: requested device {device} unavailable: {e}. Falling back to CPU.")
                device = torch.device('cpu')
                model = model.to(device)
            else:
                raise

        # 1. Resource profiling
        print("\n[1/3] Profiling Resources...")
        resource_results = self.resource_profiler.profile_model_resources(
            model, dataloader, model_name
        )

        # 2. Performance metrics
        print("\n[2/3] Computing Performance Metrics...")
        performance_results = self.performance_metrics.compute_all_metrics(
            model, dataloader, device
        )

        # 3. Efficiency analysis
        print("\n[3/3] Analyzing Efficiency...")
        perf_metrics = {}
        if 'classification' in performance_results:
            perf_metrics['accuracy'] = performance_results['classification']['accuracy']
            perf_metrics['f1'] = performance_results['classification']['f1']
        if 'segmentation' in performance_results:
            perf_metrics['dice'] = performance_results['segmentation']['dice']

        resource_metrics = {
            'parameters': resource_results['parameters']['total'],
            'gpu_memory_mb': resource_results['memory']['gpu_memory_mb'],
            'inference_time_ms': resource_results['timing']['mean_ms']
        }

        efficiency_results = self.efficiency_analyzer.compute_efficiency_score(
            perf_metrics, resource_metrics
        )

        print(f"  Efficiency Score: {efficiency_results['efficiency_score']:.4f}")

        # Combine results
        results = {
            'model_name': model_name,
            'resources': resource_results,
            'performance': performance_results,
            'efficiency': efficiency_results
        }

        self.results[model_name] = results

        return results

    def save_results(self, save_dir: str = 'evaluation/results'):
        """
        Save all evaluation results to JSON files.

        Args:
            save_dir: Directory to save results
        """
        os.makedirs(save_dir, exist_ok=True)

        # Save complete results
        with open(f'{save_dir}/complete_results.json', 'w') as f:
            json.dump(dict(self.results), f, indent=2)

        # Save summary for comparison
        summary = self._create_summary()
        with open(f'{save_dir}/summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\n✓ Results saved to {save_dir}/")

    def _create_summary(self) -> Dict[str, Any]:
        """Create summary of all evaluated models."""
        summary = {}

        for model_name, results in self.results.items():
            summary[model_name] = {
                'resources': {
                    'parameters': results['resources']['parameters']['total_readable'],
                    'model_size_mb': f"{results['resources']['model_size']['size_mb']:.2f}",
                    'inference_time_ms': f"{results['resources']['timing']['mean_ms']:.2f}",
                    'fps': f"{results['resources']['fps']['fps']:.2f}",
                    'gpu_memory_mb': f"{results['resources']['memory']['gpu_memory_mb']:.2f}"
                },
                'performance': {},
                'efficiency': {
                    'score': f"{results['efficiency']['efficiency_score']:.4f}"
                }
            }

            if 'classification' in results['performance']:
                summary[model_name]['performance']['classification'] = {
                    'accuracy': f"{results['performance']['classification']['accuracy']:.4f}",
                    'f1': f"{results['performance']['classification']['f1']:.4f}"
                }

            if 'segmentation' in results['performance']:
                summary[model_name]['performance']['segmentation'] = {
                    'dice': f"{results['performance']['segmentation']['dice']:.4f}",
                    'iou': f"{results['performance']['segmentation']['iou']:.4f}"
                }

        return summary


if __name__ == "__main__":
    """Test the evaluator framework."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    print("Comprehensive Evaluator Framework Test")
    print("=" * 60)

    # Create dummy model and data
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 16, 3)
            self.cls = nn.Linear(16, 8)
            self.seg = nn.Conv2d(16, 1, 1)

        def forward(self, x):
            x = self.conv(x)
            x = x.mean(dim=[2, 3])  # Global pooling
            return {
                'classification': self.cls(x),
                'segmentation': torch.sigmoid(self.seg(torch.randn(x.shape[0], 16, 64, 64)))
            }

    model = DummyModel()
    evaluator = ComprehensiveEvaluator()

    # Create dummy data
    images = torch.randn(10, 3, 256, 256)
    labels = torch.randint(0, 8, (10,))
    masks = torch.randint(0, 2, (10, 1, 256, 256)).float()

    dataset = list(zip(images, masks, labels))
    dataloader = DataLoader(dataset, batch_size=2)

    # Evaluate
    results = evaluator.evaluate_model(model, dataloader, "Dummy Model")

    print("\n✓ Evaluator framework test complete!")
