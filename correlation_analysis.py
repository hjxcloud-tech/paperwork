"""
Rolling correlation analysis module for financial risk management project.
Calculates rolling correlation between stocks and bonds, and analyzes structural changes.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
from config import ROLLING_WINDOW, FIGURES_DIR, TABLES_DIR, COLOR_PRIMARY, COLOR_SECONDARY, FIG_SIZE, DPI, FONT_TITLE, FONT_AXIS, FONT_TICKS, KPMG_BLUE, KPMG_GREEN, KPMG_GRAY, LINE_WIDTH, GRID_ALPHA, LEGEND_FONT_SIZE, MAJOR_EVENTS

logger = logging.getLogger(__name__)

def calculate_rolling_correlation(stock_returns, bond_returns, window=None):
    """
    Calculate rolling correlation between stock and bond returns.

    Args:
        stock_returns (pd.Series): Stock return series (e.g., SP500)
        bond_returns (pd.Series): Bond return series (e.g., US Treasury 10Y)
        window (int, optional): Rolling window size. Defaults to config.ROLLING_WINDOW.

    Returns:
        pd.Series: Rolling correlation series
    """
    try:
        if window is None:
            window = ROLLING_WINDOW

        logger.info(f"Calculating {window}-day rolling correlation")
        logger.info(f"Stock returns shape: {stock_returns.shape}")
        logger.info(f"Bond returns shape: {bond_returns.shape}")

        # Align the series
        aligned_data = pd.DataFrame({
            'stock': stock_returns,
            'bond': bond_returns
        }).dropna()

        # Calculate rolling correlation
        rolling_corr = aligned_data['stock'].rolling(window=window).corr(aligned_data['bond'])

        logger.info(f"Rolling correlation calculation complete. Mean: {rolling_corr.mean():.4f}")
        return rolling_corr

    except Exception as e:
        logger.error(f"Error calculating rolling correlation: {str(e)}")
        raise

def analyze_correlation_regimes(rolling_corr, threshold=0):
    """
    Analyze correlation regimes (positive vs negative correlation periods).

    Args:
        rolling_corr (pd.Series): Rolling correlation series
        threshold (float): Threshold to define regimes (default 0)

    Returns:
        dict: Dictionary with regime analysis results
    """
    try:
        logger.info("Analyzing correlation regimes")

        # Create binary series for positive/negative correlation
        positive_mask = rolling_corr > threshold
        negative_mask = rolling_corr <= threshold

        # Find regime changes
        regime_changes = (positive_mask.astype(int).diff() != 0)
        change_dates = regime_changes[regime_changes].index

        # Extract regimes
        regimes = []
        current_regime = 'positive' if positive_mask.iloc[0] else 'negative'
        start_date = rolling_corr.index[0]

        for change_date in change_dates:
            end_date = change_date - pd.Timedelta(days=1)
            duration = (end_date - start_date).days + 1

            regimes.append({
                'regime': current_regime,
                'start_date': start_date,
                'end_date': end_date,
                'duration_days': duration,
                'avg_correlation': rolling_corr.loc[start_date:end_date].mean(),
                'min_correlation': rolling_corr.loc[start_date:end_date].min(),
                'max_correlation': rolling_corr.loc[start_date:end_date].max()
            })

            # Update for next regime
            start_date = change_date
            current_regime = 'negative' if current_regime == 'positive' else 'positive'

        # Add last regime
        end_date = rolling_corr.index[-1]
        duration = (end_date - start_date).days + 1
        regimes.append({
            'regime': current_regime,
            'start_date': start_date,
            'end_date': end_date,
            'duration_days': duration,
            'avg_correlation': rolling_corr.loc[start_date:end_date].mean(),
            'min_correlation': rolling_corr.loc[start_date:end_date].min(),
            'max_correlation': rolling_corr.loc[start_date:end_date].max()
        })

        regimes_df = pd.DataFrame(regimes)

        # Summary statistics
        summary = {
            'total_periods': len(regimes),
            'positive_periods': len(regimes_df[regimes_df['regime'] == 'positive']),
            'negative_periods': len(regimes_df[regimes_df['regime'] == 'negative']),
            'avg_positive_corr': regimes_df[regimes_df['regime'] == 'positive']['avg_correlation'].mean(),
            'avg_negative_corr': regimes_df[regimes_df['regime'] == 'negative']['avg_correlation'].mean(),
            'longest_positive_duration': regimes_df[regimes_df['regime'] == 'positive']['duration_days'].max(),
            'longest_negative_duration': regimes_df[regimes_df['regime'] == 'negative']['duration_days'].max(),
        }

        logger.info(f"Found {summary['total_periods']} correlation regimes")
        logger.info(f"Positive periods: {summary['positive_periods']}, "
                   f"Negative periods: {summary['negative_periods']}")

        return {
            'regimes': regimes_df,
            'summary': summary
        }

    except Exception as e:
        logger.error(f"Error analyzing correlation regimes: {str(e)}")
        raise

def plot_correlation_trend(rolling_corr, regime_analysis=None, save_path=None):
    """
    Plot rolling correlation trend with professional styling.

    Args:
        rolling_corr (pd.Series): Rolling correlation series
        regime_analysis (dict, optional): Regime analysis results
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating correlation trend chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/rolling_correlation_trend.png"

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=FIG_SIZE)

        # Plot rolling correlation
        ax.plot(rolling_corr.index, rolling_corr.values,
               color=KPMG_BLUE, linewidth=LINE_WIDTH, label='252-day Rolling Correlation')

        # Add zero line
        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.7, linewidth=1)

        # Highlight correlation regimes if provided
        if regime_analysis is not None and len(regime_analysis['regimes']) > 0:
            regimes_df = regime_analysis['regimes']
            for _, regime in regimes_df.iterrows():
                color = 'green' if regime['regime'] == 'positive' else 'red'
                alpha = 0.1 if regime['regime'] == 'positive' else 0.05
                label = 'Positive Correlation Regime' if regime['regime'] == 'positive' and _ == 0 else ''
                if regime['regime'] == 'negative' and _ == regimes_df[regimes_df['regime'] == 'negative'].index[0]:
                    label = 'Negative Correlation Regime'
                ax.axvspan(regime['start_date'], regime['end_date'],
                          alpha=alpha, color=color, label=label)

        # Add major financial event annotations using unified function
        from visualization import add_event_annotations
        event_labels_added = add_event_annotations(
            ax, rolling_corr,
            y_position='alternate'  # Alternate top/bottom for better visibility
        )

        # Customize appearance
        ax.set_title('stock-bond rolling correlation trend (252-day window)',
                    fontsize=FONT_TITLE, fontweight='bold', color=KPMG_BLUE, pad=20)
        ax.set_xlabel('Date', fontsize=FONT_AXIS)
        ax.set_ylabel('Correlation Coefficient', fontsize=FONT_AXIS)
        ax.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax.grid(True, alpha=GRID_ALPHA)

        # Add legend
        ax.legend(loc='best', fontsize=LEGEND_FONT_SIZE, frameon=True)

        # Format x-axis
        plt.xticks(rotation=45, fontsize=FONT_TICKS)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Correlation trend chart saved to {save_path}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting correlation trend: {str(e)}")
        raise

def plot_correlation_distribution(rolling_corr, save_path=None):
    """
    Plot distribution of rolling correlation coefficients.

    Args:
        rolling_corr (pd.Series): Rolling correlation series
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating correlation distribution chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/correlation_distribution.png"

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=(8, 6))

        # Plot histogram
        ax.hist(rolling_corr.dropna(), bins=50, color=KPMG_BLUE,
               alpha=0.7, edgecolor='black', linewidth=0.5)

        # Add vertical lines for statistics
        mean_corr = rolling_corr.mean()
        median_corr = rolling_corr.median()
        ax.axvline(x=mean_corr, color='red', linestyle='-', linewidth=2,
                  label=f'Mean: {mean_corr:.3f}')
        ax.axvline(x=median_corr, color='green', linestyle='--', linewidth=2,
                  label=f'Median: {median_corr:.3f}')
        ax.axvline(x=0, color='gray', linestyle=':', linewidth=1, alpha=0.5)

        # Customize appearance
        ax.set_title('Distribution of Stock-Bond Rolling Correlations',
                    fontsize=FONT_TITLE, fontweight='bold', color=KPMG_BLUE, pad=20)
        ax.set_xlabel('Correlation Coefficient', fontsize=FONT_AXIS)
        ax.set_ylabel('Frequency', fontsize=FONT_AXIS)
        ax.tick_params(axis='both', which='major', labelsize=FONT_TICKS)
        ax.grid(True, alpha=GRID_ALPHA)
        ax.legend(fontsize=FONT_TICKS, frameon=True)

        # Add text box with statistics
        stats_text = f'Observations: {len(rolling_corr.dropna()):,}\n' \
                    f'Mean: {mean_corr:.3f}\n' \
                    f'Median: {median_corr:.3f}\n' \
                    f'Std Dev: {rolling_corr.std():.3f}\n' \
                    f'Min: {rolling_corr.min():.3f}\n' \
                    f'Max: {rolling_corr.max():.3f}'

        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=9,
               verticalalignment='top', bbox=props)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Correlation distribution chart saved to {save_path}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting correlation distribution: {str(e)}")
        raise

def generate_correlation_summary(stock_returns, bond_returns):
    """
    Generate comprehensive correlation analysis summary.

    Args:
        stock_returns (pd.Series): Stock return series
        bond_returns (pd.Series): Bond return series

    Returns:
        dict: Dictionary containing all analysis results
    """
    try:
        logger.info("Generating correlation analysis summary")

        results = {}

        # Calculate rolling correlation
        results['rolling_correlation'] = calculate_rolling_correlation(stock_returns, bond_returns)

        # Analyze correlation regimes
        results['regime_analysis'] = analyze_correlation_regimes(results['rolling_correlation'])

        # Calculate summary statistics
        results['summary_stats'] = results['rolling_correlation'].describe()

        # Calculate full-sample correlation
        aligned_data = pd.DataFrame({'stock': stock_returns, 'bond': bond_returns}).dropna()
        results['full_sample_correlation'] = aligned_data['stock'].corr(aligned_data['bond'])

        logger.info(f"Full-sample correlation: {results['full_sample_correlation']:.4f}")
        logger.info("Correlation analysis summary generated successfully")

        return results

    except Exception as e:
        logger.error(f"Error generating correlation summary: {str(e)}")
        raise

def save_correlation_results(results, output_path=None):
    """
    Save correlation analysis results to CSV files.

    Args:
        results (dict): Results dictionary from generate_correlation_summary
        output_path (str, optional): Base path for output files
    """
    try:
        if output_path is None:
            output_path = TABLES_DIR

        # Save rolling correlation series
        corr_file = f"{output_path}/rolling_correlation_series.csv"
        results['rolling_correlation'].to_csv(corr_file, header=['Rolling_Correlation'])
        logger.info(f"Rolling correlation series saved to {corr_file}")

        # Save regime analysis
        if len(results['regime_analysis']['regimes']) > 0:
            regimes_file = f"{output_path}/correlation_regimes.csv"
            results['regime_analysis']['regimes'].to_csv(regimes_file, index=False)
            logger.info(f"Correlation regimes saved to {regimes_file}")

        # Save summary statistics
        stats_file = f"{output_path}/correlation_summary_stats.csv"
        pd.DataFrame({
            'Full_Sample_Correlation': [results['full_sample_correlation']],
            'Mean_Rolling_Correlation': [results['rolling_correlation'].mean()],
            'Std_Rolling_Correlation': [results['rolling_correlation'].std()],
            'Min_Rolling_Correlation': [results['rolling_correlation'].min()],
            'Max_Rolling_correlation': [results['rolling_correlation'].max()]
        }).to_csv(stats_file, index=False)
        logger.info(f"Correlation summary statistics saved to {stats_file}")

    except Exception as e:
        logger.error(f"Error saving correlation results: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the correlation analysis module
    import logging
    logging.basicConfig(level=logging.INFO)

    # Create sample data for testing
    np.random.seed(42)
    dates = pd.date_range('2005-01-01', periods=1000, freq='B')

    # Create correlated returns
    stock_returns = pd.Series(np.random.randn(1000) * 0.01, index=dates)
    # Bond returns with some correlation to stocks
    bond_returns = pd.Series(stock_returns * 0.3 + np.random.randn(1000) * 0.005, index=dates)

    print("Testing correlation analysis module...")
    results = generate_correlation_summary(stock_returns, bond_returns)

    print(f"Full-sample correlation: {results['full_sample_correlation']:.4f}")
    print("\nRolling correlation (first 10 values):")
    print(results['rolling_correlation'].head(10))
    print("\nRolling correlation statistics:")
    print(results['summary_stats'])
    print("\nRegime analysis summary:")
    print(results['regime_analysis']['summary'])

    # Plot correlation trend
    plot_correlation_trend(results['rolling_correlation'], results['regime_analysis'])
    plot_correlation_distribution(results['rolling_correlation'])
    print("Correlation charts generated successfully")