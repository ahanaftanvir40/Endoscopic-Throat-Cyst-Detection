"""
Comparative Analysis Module for Model Evaluation Results

Generates comparison tables and analyzes trade-offs between models:
1. Resource comparison tables (parameters, memory, time)
2. Performance comparison tables (accuracy, F1, Dice, AUC)
3. Efficiency-accuracy trade-off analysis
4. Statistical comparisons

Produces thesis-ready outputs in multiple formats (LaTeX, Markdown, JSON).
"""

import json
import numpy as np
from typing import Dict, List, Any, Optional
from pathlib import Path
import os


class ComparativeAnalysis:
    """
    Generate comparative analysis tables and trade-off analysis.

    Takes evaluation results from multiple models and generates:
    - Comparison tables for thesis
    - Trade-off analysis
    - Statistical summaries
    """

    def __init__(self, results_dir: str = 'evaluation/results'):
        """
        Initialize with evaluation results.

        Args:
            results_dir: Directory containing evaluation results JSON files
        """
        self.results_dir = Path(results_dir)
        self.results = self._load_results()
        self.models = list(self.results.keys())

    def _load_results(self) -> Dict[str, Any]:
        """Load evaluation results from JSON file."""
        results_file = self.results_dir / 'complete_results.json'

        if results_file.exists():
            with open(results_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            print(f"Warning: No results file found at {results_file}")
            return {}

    def generate_resource_comparison_table(
        self,
        format: str = 'markdown'
    ) -> str:
        """
        Generate resource comparison table.

        Args:
            format: 'markdown', 'latex', or 'csv'

        Returns:
            Formatted table as string
        """
        if not self.results:
            return "No results available for comparison"

        # Extract resource metrics
        table_data = []

        for model_name, results in self.results.items():
            resources = results.get('resources', {})

            row = {
                'model': model_name,
                'parameters': resources.get('parameters', {}).get('total_readable', 'N/A'),
                'params_millions': resources.get('parameters', {}).get('total', 0) / 1e6,
                'model_size_mb': f"{resources.get('model_size', {}).get('size_mb', 0):.2f}",
                'gpu_memory_mb': f"{resources.get('memory', {}).get('gpu_memory_mb', 0):.2f}",
                'inference_time_ms': f"{resources.get('timing', {}).get('mean_ms', 0):.2f}",
                'fps': f"{resources.get('fps', {}).get('fps', 0):.2f}",
                'real_time': '✓' if resources.get('fps', {}).get('fps', 0) > 15 else '✗'
            }
            table_data.append(row)

        # Sort by parameter count
        table_data.sort(key=lambda x: x['params_millions'])

        # Format output
        if format == 'markdown':
            return self._format_markdown_table(table_data)
        elif format == 'latex':
            return self._format_latex_table(table_data, 'resource')
        elif format == 'csv':
            return self._format_csv_table(table_data)
        else:
            raise ValueError(f"Unknown format: {format}")

    def generate_performance_comparison_table(
        self,
        format: str = 'markdown'
    ) -> str:
        """
        Generate performance comparison table.

        Args:
            format: 'markdown', 'latex', or 'csv'

        Returns:
            Formatted table as string
        """
        if not self.results:
            return "No results available for comparison"

        # Extract performance metrics
        table_data = []

        for model_name, results in self.results.items():
            performance = results.get('performance', {})

            row = {
                'model': model_name,
                'accuracy': 'N/A',
                'precision': 'N/A',
                'recall': 'N/A',
                'f1': 'N/A',
                'auc': 'N/A',
                'dice': 'N/A',
                'iou': 'N/A'
            }

            # Classification metrics
            if 'classification' in performance:
                cls = performance['classification']
                row['accuracy'] = f"{cls.get('accuracy', 0):.4f}"
                row['precision'] = f"{cls.get('precision', 0):.4f}"
                row['recall'] = f"{cls.get('recall', 0):.4f}"
                row['f1'] = f"{cls.get('f1', 0):.4f}"
                if 'auc_macro' in cls and cls['auc_macro'] is not None:
                    row['auc'] = f"{cls['auc_macro']:.4f}"

            # Segmentation metrics
            if 'segmentation' in performance:
                seg = performance['segmentation']
                row['dice'] = f"{seg.get('dice', 0):.4f}"
                row['iou'] = f"{seg.get('iou', 0):.4f}"

            table_data.append(row)

        # Sort by accuracy (descending)
        table_data.sort(
            key=lambda x: float(x['accuracy']) if x['accuracy'] != 'N/A' else 0,
            reverse=True
        )

        # Format output
        if format == 'markdown':
            return self._format_markdown_table(table_data)
        elif format == 'latex':
            return self._format_latex_table(table_data, 'performance')
        elif format == 'csv':
            return self._format_csv_table(table_data)
        else:
            raise ValueError(f"Unknown format: {format}")

    def generate_efficiency_comparison_table(
        self,
        format: str = 'markdown'
    ) -> str:
        """
        Generate efficiency-accuracy trade-off table.

        Args:
            format: 'markdown', 'latex', or 'csv'

        Returns:
            Formatted table as string
        """
        if not self.results:
            return "No results available for comparison"

        # Extract efficiency metrics
        table_data = []

        for model_name, results in self.results.items():
            efficiency = results.get('efficiency', {})
            performance = results.get('performance', {})
            resources = results.get('resources', {})

            row = {
                'model': model_name,
                'efficiency_score': f"{efficiency.get('efficiency_score', 0):.4f}",
                'performance_score': f"{efficiency.get('performance_score', 0):.4f}",
                'resource_cost': f"{efficiency.get('resource_cost', 0):.4f}",
                'params_score': f"{efficiency.get('params_score', 0):.4f}",
                'memory_score': f"{efficiency.get('memory_score', 0):.4f}",
                'time_score': f"{efficiency.get('time_score', 0):.4f}"
            }
            table_data.append(row)

        # Sort by efficiency score (descending)
        table_data.sort(
            key=lambda x: float(x['efficiency_score']),
            reverse=True
        )

        # Format output
        if format == 'markdown':
            return self._format_markdown_table(table_data)
        elif format == 'latex':
            return self._format_latex_table(table_data, 'efficiency')
        elif format == 'csv':
            return self._format_csv_table(table_data)
        else:
            raise ValueError(f"Unknown format: {format}")

    def analyze_trade_offs(self) -> Dict[str, Any]:
        """
        Analyze efficiency-accuracy trade-offs between models.

        Returns:
            Dictionary with trade-off analysis
        """
        if not self.results:
            return {}

        analysis = {
            'pareto_frontier': [],
            'best_by_metric': {},
            'trade_off_insights': []
        }

        # Collect data points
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
                'gpu_memory_mb': resources.get('memory', {}).get('gpu_memory_mb', 0),
                'fps': resources.get('fps', {}).get('fps', 0)
            }
            data_points.append(point)

        # Find best models by metric
        metrics = ['accuracy', 'dice', 'parameters', 'inference_time_ms', 'gpu_memory_mb', 'fps']

        for metric in metrics:
            if metric == 'parameters' or metric == 'inference_time_ms' or metric == 'gpu_memory_mb':
                # Lower is better
                best = min(data_points, key=lambda x: x.get(metric, float('inf')))
            else:
                # Higher is better
                best = max(data_points, key=lambda x: x.get(metric, 0))

            analysis['best_by_metric'][metric] = {
                'model': best['model'],
                'value': best[metric]
            }

        # Pareto frontier (accuracy vs parameters)
        # Sort by parameters (ascending)
        sorted_by_params = sorted(data_points, key=lambda x: x['parameters'])

        current_best_acc = 0
        for point in sorted_by_params:
            if point['accuracy'] > current_best_acc:
                current_best_acc = point['accuracy']
                analysis['pareto_frontier'].append(point['model'])

        # Trade-off insights
        analysis['trade_off_insights'] = [
            f"Best accuracy: {analysis['best_by_metric']['accuracy']['model']} "
            f"({analysis['best_by_metric']['accuracy']['value']:.4f})",

            f"Lightest model: {analysis['best_by_metric']['parameters']['model']} "
            f"({analysis['best_by_metric']['parameters']['value']:.2f}M params)",

            f"Fastest inference: {analysis['best_by_metric']['inference_time_ms']['model']} "
            f"({analysis['best_by_metric']['inference_time_ms']['value']:.2f} ms)",

            f"Best segmentation: {analysis['best_by_metric']['dice']['model']} "
            f"(Dice: {analysis['best_by_metric']['dice']['value']:.4f})",

            f"Pareto frontier models: {', '.join(analysis['pareto_frontier'])}"
        ]

        return analysis

    def compute_statistical_summary(self) -> Dict[str, Any]:
        """
        Compute statistical summary across all models.

        Returns:
            Dictionary with statistical summaries
        """
        if not self.results:
            return {}

        summary = {
            'num_models': len(self.results),
            'classification_metrics': {},
            'segmentation_metrics': {},
            'resource_metrics': {}
        }

        # Collect metric values
        accuracy_values = []
        dice_values = []
        param_values = []
        time_values = []

        for model_name, results in self.results.items():
            performance = results.get('performance', {})
            resources = results.get('resources', {})

            # Classification
            if 'classification' in performance:
                accuracy_values.append(performance['classification'].get('accuracy', 0))

            # Segmentation
            if 'segmentation' in performance:
                dice_values.append(performance['segmentation'].get('dice', 0))

            # Resources
            param_values.append(resources.get('parameters', {}).get('total', 0) / 1e6)
            time_values.append(resources.get('timing', {}).get('mean_ms', 0))

        # Compute statistics
        if accuracy_values:
            summary['classification_metrics'] = {
                'accuracy': {
                    'mean': float(np.mean(accuracy_values)),
                    'std': float(np.std(accuracy_values)),
                    'min': float(np.min(accuracy_values)),
                    'max': float(np.max(accuracy_values)),
                    'median': float(np.median(accuracy_values))
                }
            }

        if dice_values:
            summary['segmentation_metrics'] = {
                'dice': {
                    'mean': float(np.mean(dice_values)),
                    'std': float(np.std(dice_values)),
                    'min': float(np.min(dice_values)),
                    'max': float(np.max(dice_values)),
                    'median': float(np.median(dice_values))
                }
            }

        if param_values:
            summary['resource_metrics'] = {
                'parameters_m': {
                    'mean': float(np.mean(param_values)),
                    'std': float(np.std(param_values)),
                    'min': float(np.min(param_values)),
                    'max': float(np.max(param_values))
                },
                'inference_time_ms': {
                    'mean': float(np.mean(time_values)),
                    'std': float(np.std(time_values)),
                    'min': float(np.min(time_values)),
                    'max': float(np.max(time_values))
                }
            }

        return summary

    # ============================================
    # Formatting Methods
    # ============================================

    def _format_markdown_table(self, table_data: List[Dict]) -> str:
        """Format table as Markdown."""
        if not table_data:
            return "No data to display"

        # Headers
        headers = list(table_data[0].keys())
        headers_readable = [h.replace('_', ' ').title() for h in headers]

        # Build table
        lines = []
        lines.append("| " + " | ".join(headers_readable) + " |")
        lines.append("|" + "|".join(["---" for _ in headers]) + "|")

        for row in table_data:
            lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

        return "\n".join(lines)

    def _format_latex_table(self, table_data: List[Dict], table_type: str) -> str:
        """Format table as LaTeX."""
        if not table_data:
            return "% No data to display"

        headers = list(table_data[0].keys())
        num_cols = len(headers)

        lines = []

        if table_type == 'resource':
            lines.append("\\begin{table}[htbp]")
            lines.append("\\centering")
            lines.append("\\caption{Resource Comparison of Models}")
            lines.append("\\label{tab:resource_comparison}")
            lines.append("\\begin{tabular}{" + "l" + "r" * (num_cols - 1) + "}")
        elif table_type == 'performance':
            lines.append("\\begin{table}[htbp]")
            lines.append("\\centering")
            lines.append("\\caption{Performance Comparison of Models}")
            lines.append("\\label{tab:performance_comparison}")
            lines.append("\\begin{tabular}{" + "l" + "r" * (num_cols - 1) + "}")
        elif table_type == 'efficiency':
            lines.append("\\begin{table}[htbp]")
            lines.append("\\centering")
            lines.append("\\caption{Efficiency Comparison of Models}")
            lines.append("\\label{tab:efficiency_comparison}")
            lines.append("\\begin{tabular}{" + "l" + "r" * (num_cols - 1) + "}")

        # Header
        lines.append("\\toprule")
        headers_latex = [h.replace('_', ' ').title() for h in headers]
        lines.append(" & ".join(headers_latex) + " \\\\")
        lines.append("\\midrule")

        # Data rows
        for row in table_data:
            row_values = []
            for h in headers:
                val = str(row[h])
                # Format numeric values
                if h != 'model':
                    try:
                        float_val = float(val)
                        if float_val.is_integer():
                            row_values.append(f"{int(float_val)}")
                        else:
                            row_values.append(f"{float_val:.2f}")
                    except:
                        row_values.append(val)
                else:
                    # Model name - escape special characters
                    val_escaped = val.replace('_', '\\_')
                    row_values.append(val_escaped)

            lines.append(" & ".join(row_values) + " \\\\")

        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")

        return "\n".join(lines)

    def _format_csv_table(self, table_data: List[Dict]) -> str:
        """Format table as CSV."""
        if not table_data:
            return "No data to display"

        headers = list(table_data[0].keys())
        lines = []

        # Header
        lines.append(",".join(headers))

        # Data rows
        for row in table_data:
            lines.append(",".join(str(row[h]) for h in headers))

        return "\n".join(lines)

    def generate_all_tables(self, output_dir: str = 'evaluation/results'):
        """
        Generate all comparison tables in multiple formats.

        Args:
            output_dir: Directory to save tables
        """
        os.makedirs(output_dir, exist_ok=True)

        # Generate tables in different formats
        formats = ['markdown', 'latex', 'csv']

        for fmt in formats:
            # Resource comparison
            resource_table = self.generate_resource_comparison_table(format=fmt)
            self._save_table(resource_table, output_dir, f'resource_comparison.{fmt}')

            # Performance comparison
            performance_table = self.generate_performance_comparison_table(format=fmt)
            self._save_table(performance_table, output_dir, f'performance_comparison.{fmt}')

            # Efficiency comparison
            efficiency_table = self.generate_efficiency_comparison_table(format=fmt)
            self._save_table(efficiency_table, output_dir, f'efficiency_comparison.{fmt}')

        print(f"\n✓ All comparison tables generated in {output_dir}/")

    def _save_table(self, table: str, output_dir: str, filename: str):
        """Save table to file."""
        filepath = Path(output_dir) / filename

        if filename.endswith('.md'):
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(table)
        elif filename.endswith('.tex'):
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(table)
        elif filename.endswith('.csv'):
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(table)

    def generate_summary_report(self, output_dir: str = 'evaluation/results') -> str:
        """
        Generate comprehensive summary report.

        Args:
            output_dir: Directory to save report

        Returns:
            Summary report as Markdown string
        """
        os.makedirs(output_dir, exist_ok=True)

        # Trade-off analysis
        trade_offs = self.analyze_trade_offs()

        # Statistical summary
        stats = self.compute_statistical_summary()

        # Build report
        report_lines = []

        report_lines.append("# Comprehensive Model Evaluation Summary")
        report_lines.append("")
        report_lines.append(f"**Number of Models Evaluated:** {len(self.results)}")
        report_lines.append("")
        report_lines.append("## Models Compared")
        report_lines.append("")
        for i, model in enumerate(self.models, 1):
            report_lines.append(f"{i}. {model}")
        report_lines.append("")

        report_lines.append("## Resource Comparison")
        report_lines.append("")
        report_lines.append(self.generate_resource_comparison_table())
        report_lines.append("")

        report_lines.append("## Performance Comparison")
        report_lines.append("")
        report_lines.append(self.generate_performance_comparison_table())
        report_lines.append("")

        report_lines.append("## Efficiency Comparison")
        report_lines.append("")
        report_lines.append(self.generate_efficiency_comparison_table())
        report_lines.append("")

        report_lines.append("## Trade-off Analysis")
        report_lines.append("")
        for insight in trade_offs.get('trade_off_insights', []):
            report_lines.append(f"- {insight}")
        report_lines.append("")

        if stats:
            report_lines.append("## Statistical Summary")
            report_lines.append("")

            if 'classification_metrics' in stats:
                cls = stats['classification_metrics'].get('accuracy', {})
                report_lines.append("### Classification Accuracy")
                report_lines.append(f"- Mean: {cls.get('mean', 0):.4f} ± {cls.get('std', 0):.4f}")
                report_lines.append(f"- Range: [{cls.get('min', 0):.4f}, {cls.get('max', 0):.4f}]")
                report_lines.append("")

            if 'segmentation_metrics' in stats:
                seg = stats['segmentation_metrics'].get('dice', {})
                report_lines.append("### Segmentation Dice Score")
                report_lines.append(f"- Mean: {seg.get('mean', 0):.4f} ± {seg.get('std', 0):.4f}")
                report_lines.append(f"- Range: [{seg.get('min', 0):.4f}, {seg.get('max', 0):.4f}]")
                report_lines.append("")

        report = "\n".join(report_lines)

        # Save report
        report_path = Path(output_dir) / 'SUMMARY_REPORT.md'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"✓ Summary report saved to {report_path}")

        return report


if __name__ == "__main__":
    """Test comparative analysis."""
    import json

    print("Comparative Analysis Module Test")
    print("=" * 60)

    # Create dummy results
    dummy_results = {
        'Proposed Model': {
            'resources': {
                'parameters': {'total': 4100000, 'total_readable': '4,100,000'},
                'model_size': {'size_mb': 16.0},
                'timing': {'mean_ms': 15.5},
                'fps': {'fps': 64.5},
                'memory': {'gpu_memory_mb': 512.0}
            },
            'performance': {
                'classification': {'accuracy': 0.96, 'f1': 0.95},
                'segmentation': {'dice': 0.75, 'iou': 0.68}
            },
            'efficiency': {'efficiency_score': 0.85}
        },
        'Baseline Model': {
            'resources': {
                'parameters': {'total': 1300000, 'total_readable': '1,300,000'},
                'model_size': {'size_mb': 5.0},
                'timing': {'mean_ms': 8.2},
                'fps': {'fps': 122.0},
                'memory': {'gpu_memory_mb': 256.0}
            },
            'performance': {
                'classification': {'accuracy': 0.92, 'f1': 0.91},
                'segmentation': {'dice': 0.65, 'iou': 0.58}
            },
            'efficiency': {'efficiency_score': 0.78}
        }
    }

    # Save dummy results
    os.makedirs('evaluation/results', exist_ok=True)
    with open('evaluation/results/complete_results.json', 'w', encoding='utf-8') as f:
        json.dump(dummy_results, f)

    # Run analysis
    analysis = ComparativeAnalysis()

    print("\n1. Resource Comparison Table:")
    print(analysis.generate_resource_comparison_table())

    print("\n2. Performance Comparison Table:")
    print(analysis.generate_performance_comparison_table())

    print("\n3. Trade-off Analysis:")
    trade_offs = analysis.analyze_trade_offs()
    for insight in trade_offs.get('trade_off_insights', []):
        print(f"  - {insight}")

    print("\n✓ Comparative analysis module test complete!")
