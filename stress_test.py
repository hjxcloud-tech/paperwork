"""
Stress testing module for financial risk management project.
Analyzes extreme market periods and compares with normal conditions.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
from config import STRESS_TEST_START, STRESS_TEST_END, FIGURES_DIR, TABLES_DIR, COLOR_PRIMARY, COLOR_SECONDARY, COLOR_TERTIARY, FIG_SIZE, DPI, FONT_TITLE, FONT_AXIS, FONT_TICKS, KPMG_BLUE, KPMG_GREEN, KPMG_GRAY, LINE_WIDTH, GRID_ALPHA, LEGEND_FONT_SIZE, MAJOR_EVENTS

logger = logging.getLogger(__name__)

def identify_stress_period(data, start_date=None, end_date=None):
    """
    Identify stress period for analysis.

    Args:
        data (pd.DataFrame): Data with datetime index
        start_date (str, optional): Start date of stress period. Defaults to config.STRESS_TEST_START.
        end_date (str, optional): End date of stress period. Defaults to config.STRESS_TEST_END.

    Returns:
        dict: Dictionary with stress period data
    """
    try:
        if start_date is None:
            start_date = STRESS_TEST_START
        if end_date is None:
            end_date = STRESS_TEST_END

        logger.info(f"Identifying stress period: {start_date} to {end_date}")

        # Convert to datetime
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        # Extract stress period
        stress_mask = (data.index >= start_dt) & (data.index <= end_dt)
        stress_data = data[stress_mask]

        if len(stress_data) == 0:
            raise ValueError(f"No data found for stress period {start_date} to {end_date}")

        # Extract normal period (same length as stress period, but from different time)
        # Use period before stress for comparison
        normal_start = stress_data.index[0] - pd.Timedelta(days=len(stress_data) * 2)
        normal_end = stress_data.index[0] - pd.Timedelta(days=1)
        normal_mask = (data.index >= normal_start) & (data.index <= normal_end)
        normal_data = data[normal_mask]

        logger.info(f"Stress period: {len(stress_data)} observations")
        logger.info(f"Normal period: {len(normal_data)} observations")

        return {
            'stress_data': stress_data,
            'normal_data': normal_data,
            'stress_start': start_dt,
            'stress_end': end_dt,
            'normal_start': normal_start,
            'normal_end': normal_end
        }

    except Exception as e:
        logger.error(f"Error identifying stress period: {str(e)}")
        raise

def calculate_max_drawdown(returns):
    """
    Calculate maximum drawdown from return series.

    Args:
        returns (pd.Series): Return series

    Returns:
        dict: Dictionary with drawdown analysis
    """
    try:
        # Calculate cumulative returns
        cumulative = (1 + returns).cumprod()

        # Calculate running maximum
        running_max = cumulative.expanding().max()

        # Calculate drawdown
        drawdown = (cumulative - running_max) / running_max

        # Find maximum drawdown
        max_drawdown = drawdown.min()
        max_drawdown_date = drawdown.idxmin()
        peak_date = cumulative[:max_drawdown_date].idxmax()
        recovery_date = None

        # Find recovery date if within data range
        if max_drawdown_date < cumulative.index[-1]:
            recovery_series = cumulative[max_drawdown_date:]
            recovery_mask = recovery_series >= cumulative.loc[peak_date]
            if recovery_mask.any():
                recovery_date = recovery_series[recovery_mask].index[0]

        result = {
            'max_drawdown': max_drawdown,
            'max_drawdown_date': max_drawdown_date,
            'peak_date': peak_date,
            'recovery_date': recovery_date,
            'drawdown_duration': None,
            'drawdown_series': drawdown
        }

        if recovery_date:
            result['drawdown_duration'] = (recovery_date - peak_date).days

        logger.info(f"Maximum drawdown: {max_drawdown:.2%}")
        return result

    except Exception as e:
        logger.error(f"Error calculating max drawdown: {str(e)}")
        raise

def calculate_stress_metrics(data, period_name):
    """
    Calculate comprehensive stress metrics for a period.

    Args:
        data (pd.DataFrame): Data for the period
        period_name (str): Name of the period (e.g., 'stress', 'normal')

    Returns:
        dict: Dictionary with stress metrics
    """
    try:
        logger.info(f"Calculating stress metrics for {period_name} period")

        metrics = {}

        # Basic statistics for each factor
        for column in data.columns:
            series = data[column]
            metrics[f'{column}_mean'] = series.mean()
            metrics[f'{column}_std'] = series.std()
            metrics[f'{column}_min'] = series.min()
            metrics[f'{column}_max'] = series.max()
            metrics[f'{column}_skew'] = series.skew()
            metrics[f'{column}_kurt'] = series.kurtosis()

        # Volatility metrics (annualized)
        for column in data.columns:
            daily_vol = data[column].std()
            annualized_vol = daily_vol * np.sqrt(252)
            metrics[f'{column}_annualized_vol'] = annualized_vol

        # Correlation matrix
        corr_matrix = data.corr()
        metrics['correlation_matrix'] = corr_matrix

        # Extreme correlations
        if len(data.columns) >= 2:
            # Get all pairwise correlations
            corr_values = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)]
            metrics['max_correlation'] = corr_values.max()
            metrics['min_correlation'] = corr_values.min()
            metrics['avg_correlation'] = corr_values.mean()

        # Tail risk metrics (VaR and ES at 95% and 99%)
        for column in data.columns:
            returns = data[column]
            sorted_returns = np.sort(returns)

            # 95% VaR and ES
            var_95_index = int(np.floor(len(sorted_returns) * 0.05))
            var_95 = -sorted_returns[var_95_index]
            es_95 = -np.mean(sorted_returns[:var_95_index + 1])

            # 99% VaR and ES
            var_99_index = int(np.floor(len(sorted_returns) * 0.01))
            var_99 = -sorted_returns[var_99_index]
            es_99 = -np.mean(sorted_returns[:var_99_index + 1])

            metrics[f'{column}_var_95'] = var_95
            metrics[f'{column}_es_95'] = es_95
            metrics[f'{column}_var_99'] = var_99
            metrics[f'{column}_es_99'] = es_99

        logger.info(f"Stress metrics calculated for {period_name} period")
        return metrics

    except Exception as e:
        logger.error(f"Error calculating stress metrics: {str(e)}")
        raise

def compare_periods(stress_metrics, normal_metrics):
    """
    Compare stress period metrics with normal period metrics.

    Args:
        stress_metrics (dict): Metrics for stress period
        normal_metrics (dict): Metrics for normal period

    Returns:
        dict: Dictionary with comparison results
    """
    try:
        logger.info("Comparing stress and normal periods")

        comparison = {}

        # Compare key metrics
        key_metrics = ['mean', 'std', 'annualized_vol', 'var_95', 'es_95', 'var_99', 'es_99']

        for factor in ['SP500', 'UST_10Y', 'UST_2Y', 'HY_Spread']:
            for metric in key_metrics:
                stress_key = f'{factor}_{metric}'
                normal_key = f'{factor}_{metric}'

                if stress_key in stress_metrics and normal_key in normal_metrics:
                    stress_value = stress_metrics[stress_key]
                    normal_value = normal_metrics[normal_key]

                    if normal_value != 0:
                        ratio = stress_value / normal_value
                        difference = stress_value - normal_value
                    else:
                        ratio = np.nan
                        difference = stress_value

                    comparison[f'{factor}_{metric}_ratio'] = ratio
                    comparison[f'{factor}_{metric}_diff'] = difference
                    comparison[f'{factor}_{metric}_stress'] = stress_value
                    comparison[f'{factor}_{metric}_normal'] = normal_value

        # Compare correlations
        if 'correlation_matrix' in stress_metrics and 'correlation_matrix' in normal_metrics:
            stress_corr = stress_metrics['correlation_matrix']
            normal_corr = normal_metrics['correlation_matrix']

            # Calculate correlation differences
            corr_diff = stress_corr - normal_corr
            comparison['correlation_difference'] = corr_diff
            comparison['max_correlation_change'] = corr_diff.values[np.triu_indices_from(corr_diff.values, k=1)].max()
            comparison['min_correlation_change'] = corr_diff.values[np.triu_indices_from(corr_diff.values, k=1)].min()

        logger.info("Period comparison completed")
        return comparison

    except Exception as e:
        logger.error(f"Error comparing periods: {str(e)}")
        raise

def plot_stress_period_analysis(stress_data, normal_data, save_path=None):
    """
    Plot stress period analysis with comparison to normal period.

    Args:
        stress_data (pd.DataFrame): Stress period data
        normal_data (pd.DataFrame): Normal period data
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating stress period analysis chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/stress_test_analysis.png"

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')

        # Create figure with subplots
        n_factors = len(stress_data.columns)
        fig, axes = plt.subplots(n_factors, 2, figsize=(14, 4 * n_factors))

        if n_factors == 1:
            axes = axes.reshape(1, -1)

        colors = [COLOR_PRIMARY, COLOR_SECONDARY, COLOR_TERTIARY, '#4a7cce']

        for i, factor in enumerate(stress_data.columns):
            # Plot 1: Time series comparison
            ax1 = axes[i, 0]

            # Normal period
            ax1.plot(normal_data.index, normal_data[factor] * 100,
                    color=colors[i], alpha=0.5, linewidth=1,
                    label=f'Normal Period')

            # Stress period
            ax1.plot(stress_data.index, stress_data[factor] * 100,
                    color=colors[i], linewidth=2,
                    label=f'Stress Period')

            # Add vertical line at stress start
            stress_start = stress_data.index[0]
            ax1.axvline(x=stress_start, color='red', linestyle='--',
                       alpha=0.7, linewidth=1)

            ax1.set_title(f'{factor} Returns', fontsize=FONT_TITLE - 2,
                         fontweight='bold', color=colors[i])
            ax1.set_xlabel('Date', fontsize=FONT_AXIS)
            ax1.set_ylabel('Return (%)', fontsize=FONT_AXIS)
            ax1.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=FONT_TICKS, frameon=True)

            # Plot 2: Distribution comparison
            ax2 = axes[i, 1]

            # Histograms
            ax2.hist(normal_data[factor] * 100, bins=30, alpha=0.5,
                    color=colors[i], edgecolor='black', linewidth=0.5,
                    density=True, label='Normal Period')

            ax2.hist(stress_data[factor] * 100, bins=30, alpha=0.5,
                    color='red', edgecolor='black', linewidth=0.5,
                    density=True, label='Stress Period')

            # Add vertical lines for means
            normal_mean = normal_data[factor].mean() * 100
            stress_mean = stress_data[factor].mean() * 100

            ax2.axvline(x=normal_mean, color=colors[i], linestyle='-',
                       linewidth=2, label=f'Normal Mean: {normal_mean:.2f}%')
            ax2.axvline(x=stress_mean, color='red', linestyle='-',
                       linewidth=2, label=f'Stress Mean: {stress_mean:.2f}%')

            ax2.set_title(f'{factor} Distribution Comparison',
                         fontsize=FONT_TITLE - 2, fontweight='bold', color=colors[i])
            ax2.set_xlabel('Return (%)', fontsize=FONT_AXIS)
            ax2.set_ylabel('Density', fontsize=FONT_AXIS)
            ax2.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=FONT_TICKS, frameon=True)

        # Add overall title
        stress_start = stress_data.index[0].strftime('%Y-%m-%d')
        stress_end = stress_data.index[-1].strftime('%Y-%m-%d')
        title = f'Stress Test Analysis: {stress_start} to {stress_end} (Lehman Brothers Collapse)'
        fig.suptitle(title, fontsize=FONT_TITLE + 2, fontweight='bold',
                    color=COLOR_PRIMARY, y=1.02)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Stress test analysis chart saved to {save_path}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting stress period analysis: {str(e)}")
        raise

def plot_metric_comparison(comparison_results, save_path=None):
    """
    Plot comparison of key metrics between stress and normal periods.

    Args:
        comparison_results (dict): Results from compare_periods
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating metric comparison chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/stress_metric_comparison.png"

        # Extract key metrics for comparison
        factors = ['SP500', 'UST_10Y', 'UST_2Y', 'HY_Spread']
        metrics_to_plot = ['annualized_vol', 'var_99', 'es_99']

        # Prepare data for plotting
        plot_data = {}
        for factor in factors:
            for metric in metrics_to_plot:
                stress_key = f'{factor}_{metric}_stress'
                normal_key = f'{factor}_{metric}_normal'

                if stress_key in comparison_results and normal_key in comparison_results:
                    key = f'{factor}_{metric}'
                    plot_data[key] = {
                        'stress': comparison_results[stress_key],
                        'normal': comparison_results[normal_key],
                        'ratio': comparison_results.get(f'{factor}_{metric}_ratio', np.nan)
                    }

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Plot 1: Bar chart of stress vs normal
        ax1 = axes[0, 0]
        x = np.arange(len(plot_data))
        width = 0.35

        stress_values = [data['stress'] for data in plot_data.values()]
        normal_values = [data['normal'] for data in plot_data.values()]

        bars1 = ax1.bar(x - width/2, stress_values, width,
                       label='Stress Period', color='red', alpha=0.8)
        bars2 = ax1.bar(x + width/2, normal_values, width,
                       label='Normal Period', color=COLOR_PRIMARY, alpha=0.8)

        ax1.set_xlabel('Metric', fontsize=FONT_AXIS)
        ax1.set_ylabel('Value', fontsize=FONT_AXIS)
        ax1.set_title('Stress vs Normal: Key Risk Metrics',
                     fontsize=FONT_TITLE - 2, fontweight='bold', color=COLOR_PRIMARY)
        ax1.set_xticks(x)
        ax1.set_xticklabels(list(plot_data.keys()), rotation=45, ha='right', fontsize=FONT_TICKS - 2)
        ax1.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.legend(fontsize=FONT_TICKS, frameon=True)

        # Plot 2: Ratio of stress/normal
        ax2 = axes[0, 1]
        ratios = [data['ratio'] for data in plot_data.values()]
        bars3 = ax2.bar(x, ratios, color=COLOR_SECONDARY, alpha=0.8)

        # Add horizontal line at 1.0
        ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.7)

        # Color bars based on ratio
        for bar, ratio in zip(bars3, ratios):
            if ratio > 2.0:
                bar.set_color('red')
            elif ratio > 1.5:
                bar.set_color('orange')

        ax2.set_xlabel('Metric', fontsize=FONT_AXIS)
        ax2.set_ylabel('Stress/Normal Ratio', fontsize=FONT_AXIS)
        ax2.set_title('Stress/Normal Ratio (Values >1 indicate stress amplification)',
                     fontsize=FONT_TITLE - 2, fontweight='bold', color=COLOR_PRIMARY)
        ax2.set_xticks(x)
        ax2.set_xticklabels(list(plot_data.keys()), rotation=45, ha='right', fontsize=FONT_TICKS - 2)
        ax2.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax2.grid(True, alpha=0.3, axis='y')

        # Plot 3: Heatmap of metric changes
        ax3 = axes[1, 0]
        # Prepare data for heatmap
        heatmap_data = []
        for factor in factors:
            row = []
            for metric in metrics_to_plot:
                key = f'{factor}_{metric}'
                if key in plot_data:
                    row.append(plot_data[key]['ratio'])
                else:
                    row.append(np.nan)
            heatmap_data.append(row)

        im = ax3.imshow(heatmap_data, cmap='RdBu_r', aspect='auto',
                       vmin=0.5, vmax=3.0)

        # Add text annotations
        for i in range(len(factors)):
            for j in range(len(metrics_to_plot)):
                if not np.isnan(heatmap_data[i][j]):
                    text = ax3.text(j, i, f'{heatmap_data[i][j]:.2f}',
                                   ha="center", va="center", color="black",
                                   fontsize=FONT_TICKS - 2, fontweight='bold')

        ax3.set_xticks(range(len(metrics_to_plot)))
        ax3.set_xticklabels(metrics_to_plot, fontsize=FONT_TICKS)
        ax3.set_yticks(range(len(factors)))
        ax3.set_yticklabels(factors, fontsize=FONT_TICKS)
        ax3.set_title('Stress/Normal Ratio Heatmap',
                     fontsize=FONT_TITLE - 2, fontweight='bold', color=COLOR_PRIMARY)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax3)
        cbar.ax.tick_params(labelsize=FONT_TICKS)

        # Plot 4: Text summary
        ax4 = axes[1, 1]
        ax4.axis('off')

        # Calculate summary statistics
        max_ratio = max([r for r in ratios if not np.isnan(r)])
        min_ratio = min([r for r in ratios if not np.isnan(r)])
        avg_ratio = np.nanmean(ratios)

        summary_text = f'Stress Test Summary:\n\n'
        summary_text += f'• Maximum amplification: {max_ratio:.2f}x\n'
        summary_text += f'• Minimum amplification: {min_ratio:.2f}x\n'
        summary_text += f'• Average amplification: {avg_ratio:.2f}x\n\n'

        # Find most affected metrics
        high_impact = [(list(plot_data.keys())[i], ratios[i])
                      for i in range(len(ratios)) if ratios[i] > 2.0]
        if high_impact:
            summary_text += 'High Impact Metrics (>2x):\n'
            for metric, ratio in high_impact:
                summary_text += f'  • {metric}: {ratio:.2f}x\n'
        else:
            summary_text += 'No metrics exceeded 2x amplification\n'

        ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        # Add overall title
        fig.suptitle('Stress Test: Metric Comparison Analysis',
                    fontsize=FONT_TITLE + 2, fontweight='bold',
                    color=COLOR_PRIMARY, y=1.02)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Metric comparison chart saved to {save_path}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting metric comparison: {str(e)}")
        raise

def generate_stress_test_summary(factor_data):
    """
    Generate comprehensive stress test summary.

    Args:
        factor_data (pd.DataFrame): Factor returns dataframe

    Returns:
        dict: Dictionary containing all analysis results
    """
    try:
        logger.info("Generating stress test summary")

        results = {}

        # Identify stress and normal periods
        results['periods'] = identify_stress_period(factor_data)

        # Calculate stress metrics
        results['stress_metrics'] = calculate_stress_metrics(
            results['periods']['stress_data'], 'stress'
        )

        # Calculate normal metrics
        results['normal_metrics'] = calculate_stress_metrics(
            results['periods']['normal_data'], 'normal'
        )

        # Compare periods
        results['comparison'] = compare_periods(
            results['stress_metrics'], results['normal_metrics']
        )

        # Calculate max drawdown for stress period
        results['stress_max_drawdown'] = calculate_max_drawdown(
            results['periods']['stress_data']['SP500']
        )

        # Calculate max drawdown for normal period
        results['normal_max_drawdown'] = calculate_max_drawdown(
            results['periods']['normal_data']['SP500']
        )

        logger.info("Stress test summary generated successfully")
        return results

    except Exception as e:
        logger.error(f"Error generating stress test summary: {str(e)}")
        raise

def save_stress_test_results(results, output_path=None):
    """
    Save stress test results to CSV files.

    Args:
        results (dict): Results dictionary from generate_stress_test_summary
        output_path (str, optional): Base path for output files
    """
    try:
        if output_path is None:
            output_path = TABLES_DIR

        # Save stress period data
        stress_file = f"{output_path}/stress_period_data.csv"
        results['periods']['stress_data'].to_csv(stress_file)
        logger.info(f"Stress period data saved to {stress_file}")

        # Save normal period data
        normal_file = f"{output_path}/normal_period_data.csv"
        results['periods']['normal_data'].to_csv(normal_file)
        logger.info(f"Normal period data saved to {normal_file}")

        # Save stress metrics
        stress_metrics_file = f"{output_path}/stress_period_metrics.csv"
        # Filter out correlation matrix from metrics for CSV
        stress_metrics_simple = {k: v for k, v in results['stress_metrics'].items()
                                if not isinstance(v, pd.DataFrame)}
        pd.DataFrame([stress_metrics_simple]).to_csv(stress_metrics_file, index=False)
        logger.info(f"Stress period metrics saved to {stress_metrics_file}")

        # Save normal metrics
        normal_metrics_file = f"{output_path}/normal_period_metrics.csv"
        normal_metrics_simple = {k: v for k, v in results['normal_metrics'].items()
                                if not isinstance(v, pd.DataFrame)}
        pd.DataFrame([normal_metrics_simple]).to_csv(normal_metrics_file, index=False)
        logger.info(f"Normal period metrics saved to {normal_metrics_file}")

        # Save comparison results
        comparison_file = f"{output_path}/stress_normal_comparison.csv"
        # Filter out DataFrame from comparison
        comparison_simple = {k: v for k, v in results['comparison'].items()
                            if not isinstance(v, pd.DataFrame)}
        pd.DataFrame([comparison_simple]).to_csv(comparison_file, index=False)
        logger.info(f"Stress-normal comparison saved to {comparison_file}")

        # Save correlation matrices
        if 'correlation_matrix' in results['stress_metrics']:
            stress_corr_file = f"{output_path}/stress_period_correlation.csv"
            results['stress_metrics']['correlation_matrix'].to_csv(stress_corr_file)
            logger.info(f"Stress period correlation matrix saved to {stress_corr_file}")

        if 'correlation_matrix' in results['normal_metrics']:
            normal_corr_file = f"{output_path}/normal_period_correlation.csv"
            results['normal_metrics']['correlation_matrix'].to_csv(normal_corr_file)
            logger.info(f"Normal period correlation matrix saved to {normal_corr_file}")

    except Exception as e:
        logger.error(f"Error saving stress test results: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the stress test module
    import logging
    logging.basicConfig(level=logging.INFO)

    # Create sample data for testing
    np.random.seed(42)
    dates = pd.date_range('2005-01-01', periods=1000, freq='B')
    test_data = pd.DataFrame({
        'SP500': np.random.randn(1000) * 0.01,
        'UST_2Y': np.random.randn(1000) * 0.005,
        'UST_10Y': np.random.randn(1000) * 0.004,
        'HY_Spread': np.random.randn(1000) * 0.003
    }, index=dates)

    print("Testing stress test module...")
    results = generate_stress_test_summary(test_data)

    print("Stress period dates:")
    print(f"  Start: {results['periods']['stress_start']}")
    print(f"  End: {results['periods']['stress_end']}")
    print(f"  Observations: {len(results['periods']['stress_data'])}")

    print("\nNormal period dates:")
    print(f"  Start: {results['periods']['normal_start']}")
    print(f"  End: {results['periods']['normal_end']}")
    print(f"  Observations: {len(results['periods']['normal_data'])}")

    print("\nSP500 Max Drawdown (Stress Period):")
    print(f"  Value: {results['stress_max_drawdown']['max_drawdown']:.2%}")
    print(f"  Date: {results['stress_max_drawdown']['max_drawdown_date']}")

    print("\nSP500 Max Drawdown (Normal Period):")
    print(f"  Value: {results['normal_max_drawdown']['max_drawdown']:.2%}")
    print(f"  Date: {results['normal_max_drawdown']['max_drawdown_date']}")

    # Plot analysis
    plot_stress_period_analysis(results['periods']['stress_data'],
                               results['periods']['normal_data'])
    plot_metric_comparison(results['comparison'])
    print("Stress test charts generated successfully")