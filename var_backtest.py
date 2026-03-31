"""
VaR backtesting module for financial risk management project.
Tests the accuracy of VaR estimates by comparing with actual returns.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import logging
from config import BACKTEST_CONFIDENCE, RECENT_WINDOW_YEARS, FIGURES_DIR, TABLES_DIR, COLOR_PRIMARY, COLOR_SECONDARY, FIG_SIZE, DPI, FONT_TITLE, FONT_AXIS, FONT_TICKS, KPMG_BLUE, KPMG_GREEN, KPMG_GRAY, LINE_WIDTH, GRID_ALPHA, LEGEND_FONT_SIZE, MAJOR_EVENTS

logger = logging.getLogger(__name__)

def calculate_var_series(returns, confidence_level=None, window_size=None):
    """
    Calculate rolling VaR series for backtesting.

    Args:
        returns (pd.Series): Return series
        confidence_level (float, optional): Confidence level for VaR. Defaults to config.BACKTEST_CONFIDENCE.
        window_size (int, optional): Rolling window size. Defaults to 2 years (504 trading days).

    Returns:
        pd.Series: Rolling VaR series
    """
    try:
        if confidence_level is None:
            confidence_level = BACKTEST_CONFIDENCE
        if window_size is None:
            window_size = RECENT_WINDOW_YEARS * 252

        logger.info(f"Calculating rolling VaR series with {confidence_level*100:.1f}% confidence, "
                   f"{window_size}-day window")

        # Initialize VaR series
        var_series = pd.Series(index=returns.index, dtype=float)

        # Calculate rolling VaR using historical simulation
        for i in range(window_size, len(returns)):
            window_returns = returns.iloc[i-window_size:i]
            sorted_window = np.sort(window_returns)
            percentile = 1 - confidence_level
            var_index = int(np.floor(len(sorted_window) * percentile))
            var_series.iloc[i] = -sorted_window[var_index]

        logger.info(f"Rolling VaR series calculated. Mean VaR: {var_series.mean():.4%}")
        return var_series

    except Exception as e:
        logger.error(f"Error calculating VaR series: {str(e)}")
        raise

def perform_var_backtest(returns, var_series):
    """
    Perform VaR backtest by comparing actual returns with VaR estimates.

    Args:
        returns (pd.Series): Return series
        var_series (pd.Series): Rolling VaR series

    Returns:
        dict: Dictionary with backtest results
    """
    try:
        logger.info("Performing VaR backtest")

        # Align returns and VaR
        aligned_data = pd.DataFrame({
            'returns': returns,
            'var': var_series
        }).dropna()

        # Identify VaR violations (returns < -VaR)
        violations = aligned_data['returns'] < -aligned_data['var']

        # Calculate backtest statistics
        total_observations = len(aligned_data)
        total_violations = violations.sum()
        violation_rate = total_violations / total_observations
        expected_violation_rate = 1 - BACKTEST_CONFIDENCE

        logger.info(f"Total observations: {total_observations}")
        logger.info(f"VaR violations: {total_violations}")
        logger.info(f"Actual violation rate: {violation_rate:.4%}")
        logger.info(f"Expected violation rate: {expected_violation_rate:.4%}")

        return {
            'returns': aligned_data['returns'],
            'var': aligned_data['var'],
            'violations': violations,
            'total_observations': total_observations,
            'total_violations': total_violations,
            'violation_rate': violation_rate,
            'expected_violation_rate': expected_violation_rate,
            'aligned_data': aligned_data
        }

    except Exception as e:
        logger.error(f"Error performing VaR backtest: {str(e)}")
        raise

def calculate_backtest_statistics(backtest_results):
    """
    Calculate statistical tests for VaR backtest.

    Args:
        backtest_results (dict): Results from perform_var_backtest

    Returns:
        dict: Dictionary with statistical test results
    """
    try:
        logger.info("Calculating backtest statistics")

        n = backtest_results['total_observations']
        x = backtest_results['total_violations']
        p = backtest_results['expected_violation_rate']

        # Binomial test
        binomial_p_value = stats.binomtest(
            k=x, n=n, p=p, alternative='two-sided'
        ).pvalue

        # Normal approximation test (Kupiec test)
        if x > 0 and n - x > 0:
            lr = -2 * np.log(
                ((1 - p) ** (n - x) * p ** x) /
                ((1 - x/n) ** (n - x) * (x/n) ** x)
            )
            kupiec_p_value = 1 - stats.chi2.cdf(lr, 1)
        else:
            lr = np.nan
            kupiec_p_value = np.nan

        # Calculate confidence intervals
        from statsmodels.stats.proportion import proportion_confint
        ci_low, ci_high = proportion_confint(
            count=x, nobs=n, alpha=0.05, method='wilson'
        )

        statistics = {
            'binomial_p_value': binomial_p_value,
            'kupiec_lr_statistic': lr,
            'kupiec_p_value': kupiec_p_value,
            'ci_lower': ci_low,
            'ci_upper': ci_high,
            'test_passed': binomial_p_value > 0.05  # 95% confidence level
        }

        logger.info(f"Binomial test p-value: {binomial_p_value:.4f}")
        logger.info(f"Kupiec test p-value: {kupiec_p_value:.4f}")
        logger.info(f"Violation rate 95% CI: [{ci_low:.4%}, {ci_high:.4%}]")

        return statistics

    except Exception as e:
        logger.error(f"Error calculating backtest statistics: {str(e)}")
        raise

def analyze_violation_clustering(backtest_results):
    """
    Analyze clustering of VaR violations.

    Args:
        backtest_results (dict): Results from perform_var_backtest

    Returns:
        dict: Dictionary with clustering analysis results
    """
    try:
        logger.info("Analyzing violation clustering")

        violations = backtest_results['violations']
        violation_dates = violations[violations].index

        # Calculate time between violations
        if len(violation_dates) > 1:
            time_between = np.diff(violation_dates).astype('timedelta64[D]').astype(int)
            clustering_metrics = {
                'num_violations': len(violation_dates),
                'avg_days_between': time_between.mean(),
                'std_days_between': time_between.std(),
                'min_days_between': time_between.min(),
                'max_days_between': time_between.max(),
                'violation_dates': violation_dates
            }

            # Check for excessive clustering (multiple violations close together)
            close_clusters = sum(time_between <= 5)  # violations within 5 days
            clustering_metrics['close_clusters'] = close_clusters
            clustering_metrics['excessive_clustering'] = close_clusters > len(violation_dates) * 0.3

            logger.info(f"Average days between violations: {time_between.mean():.1f}")
            logger.info(f"Close clusters (≤5 days): {close_clusters}")
        else:
            clustering_metrics = {
                'num_violations': len(violation_dates),
                'avg_days_between': np.nan,
                'violation_dates': violation_dates,
                'no_clustering_analysis': 'Insufficient violations'
            }

        return clustering_metrics

    except Exception as e:
        logger.error(f"Error analyzing violation clustering: {str(e)}")
        raise

def plot_backtest_results(backtest_results, save_path=None):
    """
    Plot VaR backtest results.

    Args:
        backtest_results (dict): Results from perform_var_backtest
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating backtest results chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/var_backtest_results.png"

        # Extract data
        returns = backtest_results['returns']
        var_series = backtest_results['var']
        violations = backtest_results['violations']
        violation_dates = returns.index[violations]

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FIG_SIZE, sharex=True)

        # Plot 1: Returns and VaR - KPMG professional styling
        ax1.plot(returns.index, returns * 100, color='gray', alpha=0.5,
                linewidth=0.5, label='Daily Returns')
        ax1.plot(var_series.index, -var_series * 100, color=KPMG_BLUE,
                linewidth=LINE_WIDTH, label='99% VaR')

        # Highlight violations
        if len(violation_dates) > 0:
            ax1.scatter(violation_dates, returns.loc[violation_dates] * 100,
                       color='red', s=30, zorder=5,
                       label=f'VaR Violations ({len(violation_dates)})')

        ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax1.set_ylabel('Return / VaR (%)', fontsize=FONT_AXIS)
        ax1.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax1.grid(True, alpha=GRID_ALPHA)
        ax1.legend(fontsize=FONT_TICKS, frameon=True)

        # Add major financial event annotations using unified function
        from visualization import add_event_annotations
        event_labels_added = add_event_annotations(
            ax1, returns,
            y_position='alternate'  # Alternate top/bottom for better visibility
        )

        # Plot 2: Cumulative violations - KPMG professional styling
        cumulative_violations = violations.cumsum()
        ax2.plot(cumulative_violations.index, cumulative_violations.values,
                color=KPMG_GREEN, linewidth=LINE_WIDTH, label='Cumulative Violations')

        # Add expected line
        expected_rate = backtest_results['expected_violation_rate']
        expected_cumulative = np.arange(1, len(cumulative_violations) + 1) * expected_rate
        ax2.plot(cumulative_violations.index, expected_cumulative,
                color=KPMG_GRAY, linestyle='--', linewidth=LINE_WIDTH,
                label='Expected Violations')

        ax2.set_xlabel('Date', fontsize=FONT_AXIS)
        ax2.set_ylabel('Cumulative Violations', fontsize=FONT_AXIS)
        ax2.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax2.grid(True, alpha=GRID_ALPHA)
        ax2.legend(fontsize=FONT_TICKS, frameon=True)

        # Add overall title - KPMG professional styling
        violation_rate = backtest_results['violation_rate']
        expected_rate = backtest_results['expected_violation_rate']
        title = f'VaR Backtest Results (Actual: {violation_rate:.2%}, Expected: {expected_rate:.2%})'
        fig.suptitle(title, fontsize=FONT_TITLE, fontweight='bold',
                    color=KPMG_BLUE, y=1.02)

        # Format x-axis
        plt.xticks(rotation=45, fontsize=FONT_TICKS)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Backtest results chart saved to {save_path}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting backtest results: {str(e)}")
        raise

def plot_violation_analysis(backtest_results, statistics_results, save_path=None):
    """
    Plot detailed violation analysis.

    Args:
        backtest_results (dict): Results from perform_var_backtest
        statistics_results (dict): Results from calculate_backtest_statistics
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating violation analysis chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/violation_analysis.png"

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(10, 6))

        # Create bar chart for violation analysis
        categories = ['Actual', 'Expected']
        values = [backtest_results['violation_rate'], backtest_results['expected_violation_rate']]
        colors = [KPMG_BLUE, KPMG_GREEN]

        bars = ax.bar(categories, values, color=colors, alpha=0.8,
                     edgecolor='black', linewidth=1)

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                   f'{value:.3%}', ha='center', va='bottom',
                   fontsize=FONT_TICKS, fontweight='bold')

        # Add confidence interval
        ci_low = statistics_results['ci_lower']
        ci_high = statistics_results['ci_upper']
        ax.errorbar(0, backtest_results['violation_rate'],
                   yerr=[[backtest_results['violation_rate'] - ci_low],
                        [ci_high - backtest_results['violation_rate']]],
                   color='black', capsize=10, capthick=2, linewidth=2,
                   label='95% Confidence Interval')

        # Customize appearance
        ax.set_title('VaR Backtest: Actual vs Expected Violation Rates',
                    fontsize=FONT_TITLE, fontweight='bold', color=KPMG_BLUE, pad=20)
        ax.set_ylabel('Violation Rate', fontsize=FONT_AXIS)
        ax.set_ylim([0, max(values) * 1.5])
        ax.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax.grid(True, alpha=GRID_ALPHA, axis='y')
        ax.legend(fontsize=FONT_TICKS, frameon=True)

        # Add statistical test results
        test_result = "PASS" if statistics_results['test_passed'] else "FAIL"
        test_color = "green" if statistics_results['test_passed'] else "red"
        stats_text = f'Binomial Test: {test_result}\n' \
                    f'p-value: {statistics_results["binomial_p_value"]:.4f}\n' \
                    f'Violations: {backtest_results["total_violations"]}/{backtest_results["total_observations"]}'

        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
               verticalalignment='top', bbox=props)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Violation analysis chart saved to {save_path}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting violation analysis: {str(e)}")
        raise

def generate_backtest_summary(returns):
    """
    Generate comprehensive VaR backtest summary.

    Args:
        returns (pd.Series): Return series (e.g., SP500 returns)

    Returns:
        dict: Dictionary containing all analysis results
    """
    try:
        logger.info("Generating VaR backtest summary")

        results = {}

        # Calculate rolling VaR series
        results['var_series'] = calculate_var_series(returns)

        # Perform backtest
        results['backtest'] = perform_var_backtest(returns, results['var_series'])

        # Calculate statistical tests
        results['statistics'] = calculate_backtest_statistics(results['backtest'])

        # Analyze violation clustering
        results['clustering'] = analyze_violation_clustering(results['backtest'])

        logger.info("VaR backtest summary generated successfully")
        return results

    except Exception as e:
        logger.error(f"Error generating backtest summary: {str(e)}")
        raise

def save_backtest_results(results, output_path=None):
    """
    Save backtest results to CSV files.

    Args:
        results (dict): Results dictionary from generate_backtest_summary
        output_path (str, optional): Base path for output files
    """
    try:
        if output_path is None:
            output_path = TABLES_DIR

        # Save VaR series
        var_series_file = f"{output_path}/var_series_backtest.csv"
        pd.DataFrame({'VaR_99': results['var_series']}).to_csv(var_series_file)
        logger.info(f"VaR series saved to {var_series_file}")

        # Save violation data
        violations_file = f"{output_path}/var_violations.csv"
        violation_data = pd.DataFrame({
            'return': results['backtest']['returns'],
            'var': results['backtest']['var'],
            'violation': results['backtest']['violations']
        })
        violation_data.to_csv(violations_file)
        logger.info(f"Violation data saved to {violations_file}")

        # Save backtest statistics
        stats_file = f"{output_path}/backtest_statistics.csv"
        stats_df = pd.DataFrame([{
            'total_observations': results['backtest']['total_observations'],
            'total_violations': results['backtest']['total_violations'],
            'violation_rate': results['backtest']['violation_rate'],
            'expected_violation_rate': results['backtest']['expected_violation_rate'],
            'binomial_p_value': results['statistics']['binomial_p_value'],
            'kupiec_p_value': results['statistics']['kupiec_p_value'],
            'ci_lower': results['statistics']['ci_lower'],
            'ci_upper': results['statistics']['ci_upper'],
            'test_passed': results['statistics']['test_passed']
        }])
        stats_df.to_csv(stats_file, index=False)
        logger.info(f"Backtest statistics saved to {stats_file}")

    except Exception as e:
        logger.error(f"Error saving backtest results: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the backtest module
    import logging
    logging.basicConfig(level=logging.INFO)

    # Create sample data for testing
    np.random.seed(42)
    dates = pd.date_range('2005-01-01', periods=1000, freq='B')
    test_returns = pd.Series(np.random.randn(1000) * 0.01, index=dates)

    print("Testing VaR backtest module...")
    results = generate_backtest_summary(test_returns)

    print(f"Total observations: {results['backtest']['total_observations']}")
    print(f"VaR violations: {results['backtest']['total_violations']}")
    print(f"Violation rate: {results['backtest']['violation_rate']:.4%}")
    print(f"Expected violation rate: {results['backtest']['expected_violation_rate']:.4%}")
    print(f"Binomial test p-value: {results['statistics']['binomial_p_value']:.4f}")
    print(f"Test passed: {results['statistics']['test_passed']}")

    # Plot backtest results
    plot_backtest_results(results['backtest'])
    plot_violation_analysis(results['backtest'], results['statistics'])
    print("Backtest charts generated successfully")