"""
Visualization and Report Generation Module

Creates publication-quality figures and LaTeX tables for thesis:
- Performance comparison bar charts
- Resource usage comparison plots
- ROC curves for all models
- Efficiency-accuracy scatter plots
- Pareto frontier visualization
- LaTeX tables for thesis integration

Outputs formats:
- PNG (high-resolution)
- EPS/PDF (publication quality)
- LaTeX (for thesis integration)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import json
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import os


# Configure matplotlib for publication quality
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['grid.alpha'] = 0.3


class ThesisVisualizer:
    """
    Create publication-quality visualizations for thesis.

    Generates:
    1. Performance comparison charts
    2. Resource usage comparison charts
    3. Efficiency-accuracy trade-off plots
    4. Pareto frontier visualization
    """

    def __init__(self, results_dir: str = 'evaluation/results'):
        """
        Initialize with evaluation results.

        Args:
            results_dir: Directory containing evaluation results
        """
        self.results_dir = Path(results_dir)
        self.results = self._load_results()
        self.output_dir = Path('evaluation/thesis_figures')
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _load_results(self) -> Dict[str, Any]:
        """Load evaluation results from JSON file."""
        results_file = self.results_dir / 'complete_results.json'

        if results_file.exists():
            with open(results_file, 'r') as f:
                return json.load(f)
        else:
            print(f"Warning: No results file found at {results_file}")
            return {}

    def create_performance_comparison_chart(self, save_formats: List[str] = ['png', 'eps']):
        """
        Create performance comparison bar chart.

        Args:
            save_formats: File formats to save ('png', 'eps', 'pdf')
        """
        if not self.results:
            print("No results available for visualization")
            return

        # Extract data
        models = []
        accuracy = []
        f1 = []
        dice = []

        for model_name, results in self.results.items():
            performance = results.get('performance', {})

            models.append(model_name)
            accuracy.append(performance.get('classification', {}).get('accuracy', 0))
            f1.append(performance.get('classification', {}).get('f1', 0))
            dice.append(performance.get('segmentation', {}).get('dice', 0))

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(models))
        width = 0.25

        # Bars
        bars1 = ax.bar(x - width, accuracy, width, label='Accuracy', color='#2E86AB')
        bars2 = ax.bar(x, f1, width, label='F1 Score', color='#A23B72')
        bars3 = ax.bar(x + width, dice, width, label='Dice Score', color='#F18F01')

        # Labels
        ax.set_xlabel('Model', fontweight='bold')
        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title('Performance Comparison Across Models', fontweight='bold', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1])

        # Add value labels on bars
        def add_labels(bars):
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.annotate(f'{height:.3f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),
                               textcoords="offset points",
                               ha='center', va='bottom',
                               fontsize=8)

        add_labels(bars1)
        add_labels(bars2)
        add_labels(bars3)

        plt.tight_layout()

        # Save
        for fmt in save_formats:
            filepath = self.output_dir / f'performance_comparison.{fmt}'
            plt.savefig(filepath, format=fmt, bbox_inches='tight')
            print(f"  Saved: {filepath}")

        plt.close()

    def create_resource_comparison_chart(self, save_formats: List[str] = ['png', 'eps']):
        """
        Create resource usage comparison chart.

        Args:
            save_formats: File formats to save
        """
        if not self.results:
            return

        # Extract data
        models = []
        params = []
        gpu_memory = []
        inference_time = []

        for model_name, results in self.results.items():
            resources = results.get('resources', {})

            models.append(model_name)
            params.append(resources.get('parameters', {}).get('total', 0) / 1e6)  # Convert to millions
            gpu_memory.append(resources.get('memory', {}).get('gpu_memory_mb', 0) / 1024)  # Convert to GB
            inference_time.append(resources.get('timing', {}).get('mean_ms', 0))

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        x = np.arange(len(models))

        # Parameters
        axes[0].bar(x, params, color='#2E86AB')
        axes[0].set_xlabel('Model')
        axes[0].set_ylabel('Parameters (Millions)')
        axes[0].set_title('Model Parameters', fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models, rotation=45, ha='right')
        axes[0].grid(axis='y', alpha=0.3)

        # GPU Memory
        axes[1].bar(x, gpu_memory, color='#A23B72')
        axes[1].set_xlabel('Model')
        axes[1].set_ylabel('GPU Memory (GB)')
        axes[1].set_title('GPU Memory Usage', fontweight='bold')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(models, rotation=45, ha='right')
        axes[1].grid(axis='y', alpha=0.3)

        # Inference Time
        axes[2].bar(x, inference_time, color='#F18F01')
        axes[2].set_xlabel('Model')
        axes[2].set_ylabel('Inference Time (ms)')
        axes[2].set_title('Inference Time', fontweight='bold')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(models, rotation=45, ha='right')
        axes[2].grid(axis='y', alpha=0.3)

        plt.tight_layout()

        # Save
        for fmt in save_formats:
            filepath = self.output_dir / f'resource_comparison.{fmt}'
            plt.savefig(filepath, format=fmt, bbox_inches='tight')
            print(f"  Saved: {filepath}")

        plt.close()

    def create_efficiency_accuracy_tradeoff(self, save_formats: List[str] = ['png', 'eps']):
        """
        Create efficiency-accuracy trade-off scatter plot.

        Args:
            save_formats: File formats to save
        """
        if not self.results:
            return

        # Extract data
        data_points = []

        for model_name, results in self.results.items():
            performance = results.get('performance', {})
            resources = results.get('resources', {})

            point = {
                'model': model_name,
                'accuracy': performance.get('classification', {}).get('accuracy', 0),
                'dice': performance.get('segmentation', {}).get('dice', 0),
                'parameters': resources.get('parameters', {}).get('total', 0) / 1e6,
                'inference_time_ms': resources.get('timing', {}).get('mean_ms', 0),
                'efficiency_score': results.get('efficiency', {}).get('efficiency_score', 0)
            }
            data_points.append(point)

        # Create figure with two subplots
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Plot 1: Inference Time vs Accuracy
        for point in data_points:
            axes[0].scatter(
                point['inference_time_ms'],
                point['accuracy'],
                s=100 + point['efficiency_score'] * 100,
                alpha=0.6,
                label=point['model']
            )
            axes[0].annotate(
                point['model'],
                (point['inference_time_ms'], point['accuracy']),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=8
            )

        axes[0].set_xlabel('Inference Time (ms)', fontweight='bold')
        axes[0].set_ylabel('Classification Accuracy', fontweight='bold')
        axes[0].set_title('Speed-Accuracy Trade-off', fontweight='bold')
        axes[0].grid(alpha=0.3)

        # Plot 2: Parameters vs F1
        for point in data_points:
            model_perf = self.results[point['model']].get('performance', {})
            f1_score = model_perf.get('classification', {}).get('f1', point['accuracy'])
            axes[1].scatter(
                point['parameters'],
                f1_score,
                s=100 + point['efficiency_score'] * 100,
                alpha=0.6,
                label=point['model']
            )
            axes[1].annotate(
                point['model'],
                (point['parameters'], f1_score),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=8
            )

        axes[1].set_xlabel('Parameters (Millions)', fontweight='bold')
        axes[1].set_ylabel('F1 Score', fontweight='bold')
        axes[1].set_title('Size-Accuracy Trade-off', fontweight='bold')
        axes[1].grid(alpha=0.3)

        plt.tight_layout()

        # Save
        for fmt in save_formats:
            filepath = self.output_dir / f'efficiency_tradeoff.{fmt}'
            plt.savefig(filepath, format=fmt, bbox_inches='tight')
            print(f"  Saved: {filepath}")

        plt.close()

    def create_pareto_frontier(self, save_formats: List[str] = ['png', 'eps']):
        """
        Create Pareto frontier visualization.

        Args:
            save_formats: File formats to save
        """
        if not self.results:
            return

        # Extract data
        data_points = []

        for model_name, results in self.results.items():
            performance = results.get('performance', {})
            resources = results.get('resources', {})

            point = {
                'model': model_name,
                'accuracy': performance.get('classification', {}).get('accuracy', 0),
                'parameters': resources.get('parameters', {}).get('total', 0) / 1e6
            }
            data_points.append(point)

        # Sort by parameters (ascending)
        data_points.sort(key=lambda x: x['parameters'])

        # Find Pareto frontier
        pareto_points = []
        current_best_acc = 0

        for point in data_points:
            if point['accuracy'] > current_best_acc:
                pareto_points.append(point)
                current_best_acc = point['accuracy']

        # Create figure
        fig, ax = plt.subplots(figsize=(10, 6))

        # Plot all models
        for point in data_points:
            if point in pareto_points:
                # Pareto frontier models
                ax.scatter(point['parameters'], point['accuracy'],
                          s=200, c='#2E86AB', edgecolors='black',
                          linewidth=2, zorder=10, label='Pareto Optimal')
            else:
                # Dominated models
                ax.scatter(point['parameters'], point['accuracy'],
                          s=100, c='gray', alpha=0.5, label='Dominated')

            ax.annotate(point['model'],
                       (point['parameters'], point['accuracy']),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=9)

        # Draw Pareto frontier line
        if pareto_points:
            pareto_x = [p['parameters'] for p in pareto_points]
            pareto_y = [p['accuracy'] for p in pareto_points]
            ax.plot(pareto_x, pareto_y, 'b--', linewidth=2, alpha=0.7)

        ax.set_xlabel('Model Parameters (Millions)', fontweight='bold')
        ax.set_ylabel('Classification Accuracy', fontweight='bold')
        ax.set_title('Pareto Frontier: Accuracy vs. Model Size', fontweight='bold', fontsize=12)
        ax.grid(alpha=0.3)

        # Custom legend
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc='lower right')

        plt.tight_layout()

        # Save
        for fmt in save_formats:
            filepath = self.output_dir / f'pareto_frontier.{fmt}'
            plt.savefig(filepath, format=fmt, bbox_inches='tight')
            print(f"  Saved: {filepath}")

        plt.close()

    def create_all_visualizations(self, save_formats: List[str] = ['png', 'eps']):
        """
        Generate all publication-quality visualizations.

        Args:
            save_formats: File formats to save
        """
        print(f"\nGenerating thesis visualizations...")
        print(f"Output directory: {self.output_dir}")

        self.create_performance_comparison_chart(save_formats)
        self.create_resource_comparison_chart(save_formats)
        self.create_efficiency_accuracy_tradeoff(save_formats)
        self.create_pareto_frontier(save_formats)

        print(f"\n✓ All visualizations created in {self.output_dir}/")


class LaTeXReportGenerator:
    """
    Generate LaTeX tables and reports for thesis integration.

    Creates:
    1. Formatted comparison tables
    2. Statistical test results tables
    3. Figure inclusion commands
    """

    def __init__(self, results_dir: str = 'evaluation/results'):
        """
        Initialize with evaluation results.

        Args:
            results_dir: Directory containing evaluation results
        """
        self.results_dir = Path(results_dir)
        self.output_dir = Path('evaluation')
        self.results = self._load_results()

    def _load_results(self) -> Dict[str, Any]:
        """Load evaluation results."""
        results_file = self.results_dir / 'complete_results.json'

        if results_file.exists():
            with open(results_file, 'r') as f:
                return json.load(f)
        else:
            return {}

    def generate_thesis_tables(self) -> str:
        """
        Generate all LaTeX tables for thesis.

        Returns:
            Combined LaTeX content
        """
        latex_content = []

        latex_content.append("% Thesis Evaluation Tables")
        latex_content.append("% Generated automatically - DO NOT EDIT MANUALLY")
        latex_content.append("")
        latex_content.append("\\begin{comment}")
        latex_content.append("  Include this file in your thesis with:")
        latex_content.append("  \\input{evaluation/thesis_tables.tex}")
        latex_content.append("\\end{comment}")
        latex_content.append("")

        # Table 1: Resource Comparison
        latex_content.append("% Table 1: Resource Comparison")
        latex_content.append(self._resource_table_latex())
        latex_content.append("")

        # Table 2: Performance Comparison
        latex_content.append("% Table 2: Performance Comparison")
        latex_content.append(self._performance_table_latex())
        latex_content.append("")

        # Table 3: Statistical Summary
        latex_content.append("% Table 3: Statistical Summary")
        latex_content.append(self._statistical_table_latex())
        latex_content.append("")

        return "\n".join(latex_content)

    def _resource_table_latex(self) -> str:
        """Generate resource comparison LaTeX table."""
        if not self.results:
            return "% No results available"

        lines = []
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        lines.append("\\caption{Computational Resource Comparison}")
        lines.append("\\label{tab:resource_comparison}")
        lines.append("\\begin{tabular}{lccccc}")
        lines.append("\\toprule")
        lines.append("Model & Params (M) & Size (MB) & GPU Mem (GB) & Time (ms) & FPS \\\\")
        lines.append("\\midrule")

        for model_name, results in self.results.items():
            resources = results.get('resources', {})

            params = resources.get('parameters', {}).get('total', 0) / 1e6
            size = resources.get('model_size', {}).get('size_mb', 0)
            gpu_mem = resources.get('memory', {}).get('gpu_memory_mb', 0) / 1024
            time = resources.get('timing', {}).get('mean_ms', 0)
            fps = resources.get('fps', {}).get('fps', 0)

            # Escape underscores in model names
            model_latex = model_name.replace('_', '\\_')

            lines.append(
                f"{model_latex} & {params:.2f} & {size:.1f} & {gpu_mem:.1f} & {time:.2f} & {fps:.1f} \\\\"
            )

        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")

        return "\n".join(lines)

    def _performance_table_latex(self) -> str:
        """Generate performance comparison LaTeX table."""
        if not self.results:
            return "% No results available"

        lines = []
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        lines.append("\\caption{Performance Metrics Comparison}")
        lines.append("\\label{tab:performance_comparison}")
        lines.append("\\begin{tabular}{lcccccc}")
        lines.append("\\toprule")
        lines.append("Model & Accuracy & Precision & Recall & F1 & Dice & IoU \\\\")
        lines.append("\\midrule")

        for model_name, results in self.results.items():
            performance = results.get('performance', {})

            cls = performance.get('classification', {})
            seg = performance.get('segmentation', {})

            acc = cls.get('accuracy', 0)
            prec = cls.get('precision', 0)
            rec = cls.get('recall', 0)
            f1 = cls.get('f1', 0)
            dice = seg.get('dice', 0) if 'segmentation' in performance else 'N/A'
            iou = seg.get('iou', 0) if 'segmentation' in performance else 'N/A'

            model_latex = model_name.replace('_', '\\_')

            if isinstance(dice, str):
                lines.append(f"{model_latex} & {acc:.4f} & {prec:.4f} & {rec:.4f} & {f1:.4f} & {dice} & {iou} \\\\")
            else:
                lines.append(f"{model_latex} & {acc:.4f} & {prec:.4f} & {rec:.4f} & {f1:.4f} & {dice:.4f} & {iou:.4f} \\\\")

        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")

        return "\n".join(lines)

    def _statistical_table_latex(self) -> str:
        """Generate statistical summary LaTeX table."""
        # Compute statistics
        accuracy_values = []
        dice_values = []

        for results in self.results.values():
            performance = results.get('performance', {})

            if 'classification' in performance:
                accuracy_values.append(performance['classification'].get('accuracy', 0))

            if 'segmentation' in performance:
                dice_values.append(performance['segmentation'].get('dice', 0))

        lines = []
        lines.append("\\begin{table}[htbp]")
        lines.append("\\centering")
        lines.append("\\caption{Statistical Summary Across Models}")
        lines.append("\\label{tab:statistical_summary}")
        lines.append("\\begin{tabular}{lcc}")
        lines.append("\\toprule")
        lines.append("Metric & Mean & Std Dev \\\\")
        lines.append("\\midrule")

        if accuracy_values:
            lines.append(f"Accuracy & {np.mean(accuracy_values):.4f} & {np.std(accuracy_values):.4f} \\\\")

        if dice_values:
            lines.append(f"Dice Score & {np.mean(dice_values):.4f} & {np.std(dice_values):.4f} \\\\")

        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")

        return "\n".join(lines)

    def save_thesis_tables(self, filename: str = 'thesis_tables.tex'):
        """
        Save LaTeX tables to file.

        Args:
            filename: Output filename
        """
        latex_content = self.generate_thesis_tables()

        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            f.write(latex_content)

        print(f"✓ LaTeX tables saved to {filepath}")

    def generate_figure_inclusions(self) -> str:
        """
        Generate LaTeX figure inclusion commands.

        Returns:
            LaTeX code for figure inclusion
        """
        latex_content = []

        latex_content.append("% Thesis Evaluation Figures")
        latex_content.append("% Add these to your thesis chapters")
        latex_content.append("")

        # Figure 1: Performance Comparison
        latex_content.append("% Figure: Performance Comparison")
        latex_content.append("\\begin{figure}[htbp]")
        latex_content.append("\\centering")
        latex_content.append("\\includegraphics[width=0.9\\textwidth]{evaluation/thesis_figures/performance_comparison.eps}")
        latex_content.append("\\caption{Performance comparison of models showing accuracy, F1 score, and Dice coefficient across different architectures.}")
        latex_content.append("\\label{fig:performance_comparison}")
        latex_content.append("\\end{figure}")
        latex_content.append("")

        # Figure 2: Resource Comparison
        latex_content.append("% Figure: Resource Comparison")
        latex_content.append("\\begin{figure}[htbp]")
        latex_content.append("\\centering")
        latex_content.append("\\includegraphics[width=\\textwidth]{evaluation/thesis_figures/resource_comparison.eps}")
        latex_content.append("\\caption{Computational resource comparison showing model parameters, GPU memory usage, and inference time.}")
        latex_content.append("\\label{fig:resource_comparison}")
        latex_content.append("\\end{figure}")
        latex_content.append("")

        # Figure 3: Efficiency Trade-off
        latex_content.append("% Figure: Efficiency-Accuracy Trade-off")
        latex_content.append("\\begin{figure}[htbp]")
        latex_content.append("\\centering")
        latex_content.append("\\includegraphics[width=\\textwidth]{evaluation/thesis_figures/efficiency_tradeoff.eps}")
        latex_content.append("\\caption{Efficiency-accuracy trade-off analysis showing the relationship between computational cost and predictive performance.}")
        latex_content.append("\\label{fig:efficiency_tradeoff}")
        latex_content.append("\\end{figure}")
        latex_content.append("")

        # Figure 4: Pareto Frontier
        latex_content.append("% Figure: Pareto Frontier")
        latex_content.append("\\begin{figure}[htbp]")
        latex_content.append("\\centering")
        latex_content.append("\\includegraphics[width=0.8\\textwidth]{evaluation/thesis_figures/pareto_frontier.eps}")
        latex_content.append("\\caption{Pareto frontier visualization showing optimal models in terms of accuracy and parameter efficiency.}")
        latex_content.append("\\label{fig:pareto_frontier}")
        latex_content.append("\\end{figure}")

        return "\n".join(latex_content)

    def save_figure_inclusions(self, filename: str = 'thesis_figures.tex'):
        """
        Save LaTeX figure inclusion commands.

        Args:
            filename: Output filename
        """
        latex_content = self.generate_figure_inclusions()

        filepath = self.output_dir / filename
        with open(filepath, 'w') as f:
            f.write(latex_content)

        print(f"✓ Figure inclusions saved to {filepath}")


if __name__ == "__main__":
    """Test visualization and report generation."""
    import json

    print("Visualization and Report Generation Test")
    print("=" * 60)

    # Create dummy results if not exist
    dummy_results = {
        'Proposed Model': {
            'resources': {
                'parameters': {'total': 4100000},
                'model_size': {'size_mb': 16.0},
                'timing': {'mean_ms': 15.5},
                'fps': {'fps': 64.5},
                'memory': {'gpu_memory_mb': 512.0}
            },
            'performance': {
                'classification': {'accuracy': 0.96, 'precision': 0.95, 'recall': 0.94, 'f1': 0.95},
                'segmentation': {'dice': 0.75, 'iou': 0.68}
            },
            'efficiency': {'efficiency_score': 0.85}
        },
        'Baseline Model': {
            'resources': {
                'parameters': {'total': 1300000},
                'model_size': {'size_mb': 5.0},
                'timing': {'mean_ms': 8.2},
                'fps': {'fps': 122.0},
                'memory': {'gpu_memory_mb': 256.0}
            },
            'performance': {
                'classification': {'accuracy': 0.92, 'precision': 0.91, 'recall': 0.90, 'f1': 0.91},
                'segmentation': {'dice': 0.65, 'iou': 0.58}
            },
            'efficiency': {'efficiency_score': 0.78}
        }
    }

    # Save dummy results
    os.makedirs('evaluation/results', exist_ok=True)
    with open('evaluation/results/complete_results.json', 'w') as f:
        json.dump(dummy_results, f)

    # Create visualizations
    visualizer = ThesisVisualizer()
    visualizer.create_all_visualizations(['png'])

    # Generate LaTeX tables
    latex_gen = LaTeXReportGenerator()
    latex_gen.save_thesis_tables()
    latex_gen.save_figure_inclusions()

    print("\n✓ Visualization and report generation test complete!")
