"""
Tail risk measurement module for financial risk management project.
Calculates VaR and Expected Shortfall using historical simulation method.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
from config import VAR_CONFIDENCE, RECENT_WINDOW_YEARS, FIGURES_DIR, TABLES_DIR, COLOR_PRIMARY, COLOR_SECONDARY, FIG_SIZE, DPI, FONT_TITLE, FONT_AXIS, FONT_TICKS, KPMG_BLUE, KPMG_GREEN, KPMG_GRAY, LINE_WIDTH, GRID_ALPHA, LEGEND_FONT_SIZE, MAJOR_EVENTS

logger = logging.getLogger(__name__)

def calculate_var_historical(returns, confidence_level=None, window_years=None):
    """
    Calculate Value-at-Risk using historical simulation method.

    Args:
        returns (pd.Series): Return series
        confidence_level (float, optional): Confidence level for VaR. Defaults to config.VAR_CONFIDENCE.
        window_years (int, optional): Number of years for historical window. Defaults to config.RECENT_WINDOW_YEARS.

    Returns:
        dict: Dictionary with VaR results
    """
    try:
        if confidence_level is None:
            confidence_level = VAR_CONFIDENCE
        if window_years is None:
            window_years = RECENT_WINDOW_YEARS

        # Calculate window size in trading days
        window_days = window_years * 252
        logger.info(f"Calculating {confidence_level*100:.1f}% VaR using last {window_years} years ({window_days} trading days)")

        # Use most recent data
        recent_returns = returns.iloc[-window_days:]

        # Sort returns in ascending order (worst to best)
        sorted_returns = np.sort(recent_returns)

        # Calculate percentile for VaR
        percentile = 1 - confidence_level
        var_index = int(np.floor(len(sorted_returns) * percentile))

        # Historical VaR (negative of the percentile return)
        historical_var = -sorted_returns[var_index]

        logger.info(f"Historical VaR ({confidence_level*100:.1f}%): {historical_var:.4%}")

        return {
            'var': historical_var,
            'confidence_level': confidence_level,
            'window_years': window_years,
            'window_days': window_days,
            'percentile': percentile,
            'var_index': var_index,
            'returns_used': recent_returns
        }

    except Exception as e:
        logger.error(f"Error calculating VaR: {str(e)}")
        raise

def calculate_expected_shortfall(var_results):
    """
    Calculate Expected Shortfall (Conditional VaR) from VaR results.

    Args:
        var_results (dict): Results from calculate_var_historical

    Returns:
        dict: Dictionary with ES results
    """
    try:
        logger.info("Calculating Expected Shortfall")

        returns = var_results['returns_used']
        var_value = var_results['var']
        var_index = var_results['var_index']

        # Sort returns in ascending order (worst to best)
        sorted_returns = np.sort(returns)

        # Returns beyond VaR (more negative than VaR)
        tail_returns = sorted_returns[:var_index + 1]

        # Expected Shortfall is average of tail returns
        expected_shortfall = -np.mean(tail_returns)

        logger.info(f"Expected Shortfall ({var_results['confidence_level']*100:.1f}%): {expected_shortfall:.4%}")

        return {
            'es': expected_shortfall,
            'var': var_value,
            'confidence_level': var_results['confidence_level'],
            'tail_observations': len(tail_returns),
            'tail_returns': tail_returns
        }

    except Exception as e:
        logger.error(f"Error calculating Expected Shortfall: {str(e)}")
        raise

def calculate_multiple_var_levels(returns, confidence_levels=None):
    """
    Calculate VaR at multiple confidence levels.

    Args:
        returns (pd.Series): Return series
        confidence_levels (list, optional): List of confidence levels. Defaults to [0.95, 0.99].

    Returns:
        pd.DataFrame: DataFrame with VaR at different confidence levels
    """
    try:
        if confidence_levels is None:
            confidence_levels = [0.95, 0.99]

        logger.info(f"Calculating VaR at multiple confidence levels: {confidence_levels}")

        results = []
        recent_returns = returns.iloc[-504:]  # Use 2 years of data

        for confidence in confidence_levels:
            # Sort returns in ascending order (worst to best)
            sorted_returns = np.sort(recent_returns)

            # Calculate percentile for VaR
            percentile = 1 - confidence
            var_index = int(np.floor(len(sorted_returns) * percentile))

            # Historical VaR (negative of the percentile return)
            historical_var = -sorted_returns[var_index]

            # Calculate Expected Shortfall for this confidence level
            tail_returns = sorted_returns[:var_index + 1]
            expected_shortfall = -np.mean(tail_returns)

            results.append({
                'confidence_level': confidence,
                'percentile': percentile,
                'var': historical_var,
                'expected_shortfall': expected_shortfall,
                'tail_observations': len(tail_returns),
                'var_index': var_index
            })

        results_df = pd.DataFrame(results)
        logger.info(f"Multiple VaR levels calculated:\n{results_df[['confidence_level', 'var', 'expected_shortfall']]}")

        return results_df

    except Exception as e:
        logger.error(f"Error calculating multiple VaR levels: {str(e)}")
        raise

def plot_tail_risk_distribution(returns, var_results, es_results, save_path=None):
    """
    Plot return distribution with VaR and ES markers.

    Args:
        returns (pd.Series): Return series
        var_results (dict): VaR results from calculate_var_historical
        es_results (dict): ES results from calculate_expected_shortfall
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating tail risk distribution chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/tail_risk_distribution.png"

        # Use recent returns for plot
        recent_returns = var_results['returns_used']

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

        # Plot 1: Histogram with VaR and ES
        ax1.hist(recent_returns * 100, bins=50, color=KPMG_BLUE,
                alpha=0.7, edgecolor='black', linewidth=0.5,
                density=True)

        # Add vertical lines for VaR and ES
        var_value = var_results['var']
        es_value = es_results['es']

        ax1.axvline(x=-var_value * 100, color='red', linestyle='-', linewidth=2,
                   label=f'VaR ({var_results["confidence_level"]*100:.0f}%): {-var_value*100:.2f}%')
        ax1.axvline(x=-es_value * 100, color='darkred', linestyle='--', linewidth=2,
                   label=f'ES ({var_results["confidence_level"]*100:.0f}%): {-es_value*100:.2f}%')
        ax1.axvline(x=0, color='gray', linestyle=':', linewidth=1, alpha=0.5)

        # Shade tail region
        x_vals = np.linspace(recent_returns.min() * 100, -var_value * 100, 100)
        ax1.fill_between(x_vals, 0, 0.1, color='red', alpha=0.2,
                        label=f'Tail Region ({1-var_results["confidence_level"]:.1%})')

        ax1.set_title('Return Distribution with VaR & ES',
                     fontsize=FONT_TITLE, fontweight='bold', color=KPMG_BLUE)
        ax1.set_xlabel('Daily Return (%)', fontsize=FONT_AXIS)
        ax1.set_ylabel('Density', fontsize=FONT_AXIS)
        ax1.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=FONT_TICKS, frameon=True)

        # Plot 2: Tail distribution (zoomed in)
        tail_returns = es_results['tail_returns'] * 100
        ax2.hist(tail_returns, bins=30, color=KPMG_GREEN,
                alpha=0.7, edgecolor='black', linewidth=0.5,
                density=True)

        # Add lines for VaR and ES in tail
        ax2.axvline(x=-var_value * 100, color='red', linestyle='-', linewidth=2)
        ax2.axvline(x=-es_value * 100, color='darkred', linestyle='--', linewidth=2)

        # Add mean of tail
        tail_mean = np.mean(tail_returns)
        ax2.axvline(x=tail_mean, color='orange', linestyle=':', linewidth=2,
                   label=f'Tail Mean: {tail_mean:.2f}%')

        ax2.set_title('Tail Return Distribution (Zoomed)',
                     fontsize=FONT_TITLE - 2, fontweight='bold', color=KPMG_BLUE)
        ax2.set_xlabel('Daily Return (%)', fontsize=FONT_AXIS)
        ax2.set_ylabel('Density', fontsize=FONT_AXIS)
        ax2.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=FONT_TICKS, frameon=True)

        # Add overall title
        fig.suptitle('Tail Risk Analysis - VaR and Expected Shortfall',
                    fontsize=FONT_TITLE + 2, fontweight='bold', color=KPMG_BLUE, y=1.02)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Tail risk distribution chart saved to {save_path}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting tail risk distribution: {str(e)}")
        raise

def plot_var_evolution(returns, save_path=None):
    """
    Plot evolution of VaR over time using rolling windows.

    Args:
        returns (pd.Series): Return series
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating VaR evolution chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/var_evolution.png"

        # Calculate rolling VaR (using 2-year rolling window)
        window_size = 504  # 2 years in trading days
        confidence_level = 0.99

        rolling_var = pd.Series(index=returns.index, dtype=float)

        for i in range(window_size, len(returns)):
            window_returns = returns.iloc[i-window_size:i]
            sorted_window = np.sort(window_returns)
            percentile = 1 - confidence_level
            var_index = int(np.floor(len(sorted_window) * percentile))
            rolling_var.iloc[i] = -sorted_window[var_index]

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=FIG_SIZE)

        # Plot returns and VaR
        ax.plot(returns.index, returns * 100, color='gray', alpha=0.5,
               linewidth=0.5, label='Daily Returns')
        ax.plot(rolling_var.index, rolling_var * 100, color=KPMG_BLUE,
               linewidth=LINE_WIDTH, label=f'Rolling {confidence_level*100:.0f}% VaR (2-year window)')

        # Fill area below VaR
        ax.fill_between(rolling_var.index, 0, rolling_var * 100,
                       color=KPMG_BLUE, alpha=0.2)

        ax.set_title('Evolution of Value-at-Risk (Rolling 2-year window)',
                    fontsize=FONT_TITLE, fontweight='bold', color=KPMG_BLUE, pad=20)
        ax.set_xlabel('Date', fontsize=FONT_AXIS)
        ax.set_ylabel('Return / VaR (%)', fontsize=FONT_AXIS)
        ax.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=FONT_TICKS, frameon=True)

        # Add major financial event annotations using unified function
        from visualization import add_event_annotations
        event_labels_added = add_event_annotations(
            ax, returns,
            y_position='alternate'  # Alternate top/bottom for better visibility
        )

        # Format x-axis
        plt.xticks(rotation=45, fontsize=FONT_TICKS)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"VaR evolution chart saved to {save_path}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting VaR evolution: {str(e)}")
        raise

def generate_tail_risk_summary(returns):
    """
    Generate comprehensive tail risk analysis summary.

    Args:
        returns (pd.Series): Return series (e.g., SP500 returns)

    Returns:
        dict: Dictionary containing all analysis results
    """
    try:
        logger.info("Generating tail risk analysis summary")

        results = {}

        # Calculate VaR at 99% confidence
        results['var_99'] = calculate_var_historical(returns)

        # Calculate Expected Shortfall
        results['es_99'] = calculate_expected_shortfall(results['var_99'])

        # Calculate VaR at multiple confidence levels
        results['multiple_var'] = calculate_multiple_var_levels(returns)

        # Calculate additional tail statistics
        recent_returns = results['var_99']['returns_used']
        results['tail_stats'] = {
            'skewness': pd.Series(recent_returns).skew(),
            'kurtosis': pd.Series(recent_returns).kurtosis(),
            'max_loss': recent_returns.min(),
            'max_gain': recent_returns.max(),
            'tail_probability': len(results['es_99']['tail_returns']) / len(recent_returns)
        }

        logger.info("Tail risk analysis summary generated successfully")
        return results

    except Exception as e:
        logger.error(f"Error generating tail risk summary: {str(e)}")
        raise

def save_tail_risk_results(results, output_path=None):
    """
    Save tail risk analysis results to CSV files.

    Args:
        results (dict): Results dictionary from generate_tail_risk_summary
        output_path (str, optional): Base path for output files
    """
    try:
        if output_path is None:
            output_path = TABLES_DIR

        # Save VaR and ES results
        var_es_file = f"{output_path}/var_es_results.csv"
        var_es_df = pd.DataFrame({
            'Metric': ['VaR (99%)', 'Expected Shortfall (99%)'],
            'Value': [results['var_99']['var'], results['es_99']['es']],
            'Confidence_Level': [0.99, 0.99],
            'Window_Years': [results['var_99']['window_years'], results['var_99']['window_years']]
        })
        var_es_df.to_csv(var_es_file, index=False)
        logger.info(f"VaR and ES results saved to {var_es_file}")

        # Save multiple VaR levels
        multi_var_file = f"{output_path}/multiple_var_levels.csv"
        results['multiple_var'].to_csv(multi_var_file, index=False)
        logger.info(f"Multiple VaR levels saved to {multi_var_file}")

        # Save tail statistics
        tail_stats_file = f"{output_path}/tail_statistics.csv"
        pd.DataFrame([results['tail_stats']]).to_csv(tail_stats_file, index=False)
        logger.info(f"Tail statistics saved to {tail_stats_file}")

    except Exception as e:
        logger.error(f"Error saving tail risk results: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the tail risk module
    import logging
    logging.basicConfig(level=logging.INFO)

    # Create sample data for testing
    np.random.seed(42)
    dates = pd.date_range('2005-01-01', periods=1000, freq='B')
    test_returns = pd.Series(np.random.randn(1000) * 0.01, index=dates)

    print("Testing tail risk module...")
    results = generate_tail_risk_summary(test_returns)

    print(f"99% VaR: {results['var_99']['var']:.4%}")
    print(f"99% Expected Shortfall: {results['es_99']['es']:.4%}")
    print("\nMultiple VaR levels:")
    print(results['multiple_var'][['confidence_level', 'var', 'expected_shortfall']])
    print("\nTail statistics:")
    for key, value in results['tail_stats'].items():
        print(f"  {key}: {value:.4f}")

    # Plot tail risk distribution
    plot_tail_risk_distribution(test_returns, results['var_99'], results['es_99'])
    plot_var_evolution(test_returns)
    print("Tail risk charts generated successfully")