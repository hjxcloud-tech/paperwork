"""
EWMA volatility analysis module for financial risk management project.
Calculates dynamic volatility using EWMA model and generates trend charts.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
from config import EWMA_LAMBDA, FIGURES_DIR, TABLES_DIR, COLOR_PRIMARY, COLOR_SECONDARY, FIG_SIZE, DPI, FONT_TITLE, FONT_AXIS, FONT_TICKS, KPMG_BLUE, KPMG_GREEN, KPMG_GRAY, LINE_WIDTH, GRID_ALPHA, LEGEND_FONT_SIZE, MAJOR_EVENTS

logger = logging.getLogger(__name__)

def calculate_ewma_volatility(returns, lambda_param=None):
    """
    Calculate EWMA volatility series.

    Args:
        returns (pd.Series): Daily return series
        lambda_param (float, optional): EWMA decay factor. Defaults to config.EWMA_LAMBDA.

    Returns:
        pd.Series: EWMA volatility series
    """
    try:
        if lambda_param is None:
            lambda_param = EWMA_LAMBDA

        logger.info(f"Calculating EWMA volatility with lambda={lambda_param}")
        logger.info(f"Input returns shape: {returns.shape}")

        # Initialize volatility array
        volatility = np.zeros_like(returns)
        returns_squared = returns ** 2

        # Use sample variance for first observation
        volatility[0] = np.sqrt(returns_squared.mean())

        # Recursive EWMA calculation
        for t in range(1, len(returns)):
            volatility[t] = np.sqrt(
                lambda_param * volatility[t-1]**2 + (1 - lambda_param) * returns_squared[t-1]
            )

        # Create pandas series with same index
        volatility_series = pd.Series(volatility, index=returns.index)

        logger.info(f"EWMA volatility calculation complete. Mean: {volatility_series.mean():.6f}")
        return volatility_series

    except Exception as e:
        logger.error(f"Error calculating EWMA volatility: {str(e)}")
        raise

def annualize_volatility(daily_vol, trading_days=252):
    """
    Annualize daily volatility.

    Args:
        daily_vol (pd.Series): Daily volatility series
        trading_days (int): Number of trading days in a year

    Returns:
        pd.Series: Annualized volatility series
    """
    try:
        annualized_vol = daily_vol * np.sqrt(trading_days)
        return annualized_vol
    except Exception as e:
        logger.error(f"Error annualizing volatility: {str(e)}")
        raise

def identify_high_volatility_periods(volatility_series, threshold_factor=1.5):
    """
    Identify periods of high volatility.

    Args:
        volatility_series (pd.Series): Volatility series
        threshold_factor (float): Multiple of median volatility to consider as high

    Returns:
        pd.DataFrame: DataFrame with high volatility periods
    """
    try:
        median_vol = volatility_series.median()
        threshold = median_vol * threshold_factor

        # Create boolean mask for high volatility
        high_vol_mask = volatility_series > threshold

        # Find contiguous high volatility periods
        periods = []
        in_period = False
        start_date = None

        for date, is_high in high_vol_mask.items():
            if is_high and not in_period:
                in_period = True
                start_date = date
            elif not is_high and in_period:
                in_period = False
                end_date = date - pd.Timedelta(days=1)
                periods.append({
                    'start_date': start_date,
                    'end_date': end_date,
                    'duration_days': (end_date - start_date).days + 1,
                    'avg_volatility': volatility_series.loc[start_date:end_date].mean(),
                    'max_volatility': volatility_series.loc[start_date:end_date].max()
                })

        # Handle case where period continues to end
        if in_period:
            end_date = volatility_series.index[-1]
            periods.append({
                'start_date': start_date,
                'end_date': end_date,
                'duration_days': (end_date - start_date).days + 1,
                'avg_volatility': volatility_series.loc[start_date:end_date].mean(),
                'max_volatility': volatility_series.loc[start_date:end_date].max()
            })

        periods_df = pd.DataFrame(periods)
        logger.info(f"Found {len(periods)} high volatility periods")
        if len(periods) > 0:
            logger.info(f"High volatility periods:\n{periods_df}")

        return periods_df

    except Exception as e:
        logger.error(f"Error identifying high volatility periods: {str(e)}")
        raise

def plot_volatility_trend(daily_vol, annualized_vol, high_vol_periods=None, save_path=None):
    """
    Plot volatility trend with professional styling.

    Args:
        daily_vol (pd.Series): Daily volatility series
        annualized_vol (pd.Series): Annualized volatility series
        high_vol_periods (pd.DataFrame, optional): High volatility periods
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating volatility trend chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/ewma_volatility_trend.png"

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=FIG_SIZE)

        # Plot annualized volatility
        ax.plot(annualized_vol.index, annualized_vol.values, color=KPMG_BLUE, linewidth=LINE_WIDTH, label='Annualized Volatility')
        ax.set_xlabel('Date', fontsize=FONT_AXIS)
        ax.set_ylabel('Annualized Volatility', fontsize=FONT_AXIS, color=KPMG_BLUE)
        ax.tick_params(axis='y', labelcolor=KPMG_BLUE)
        ax.grid(True, alpha=GRID_ALPHA)

        # Highlight high volatility periods if provided
        if high_vol_periods is not None and len(high_vol_periods) > 0:
            for _, period in high_vol_periods.iterrows():
                ax.axvspan(period['start_date'], period['end_date'],
                          alpha=0.2, color='red', label='High Vol Period' if _ == 0 else "")

        # Add major financial event annotations using unified function
        from visualization import add_event_annotations
        event_labels_added = add_event_annotations(
            ax, annualized_vol,
            y_position='alternate'  # Alternate top/bottom for better visibility
        )

        # Add title
        ax.set_title('EWMA Annualized Volatility Trend Analysis', fontsize=FONT_TITLE,
                    fontweight='bold', color=KPMG_BLUE, pad=20)

        # Add legend
        ax.legend(loc='best', fontsize=LEGEND_FONT_SIZE, frameon=True)

        # Format x-axis
        plt.xticks(rotation=45, fontsize=FONT_TICKS)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Volatility trend chart saved to {save_path}")
        logger.info(f"Added event annotations: {', '.join(event_labels_added)}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting volatility trend: {str(e)}")
        raise

def generate_volatility_summary(returns):
    """
    Generate comprehensive volatility analysis summary.

    Args:
        returns (pd.Series): Return series (e.g., SP500 returns)

    Returns:
        dict: Dictionary containing all analysis results
    """
    try:
        logger.info("Generating volatility analysis summary")

        results = {}

        # Calculate EWMA volatility
        results['daily_ewma_vol'] = calculate_ewma_volatility(returns)

        # Annualize volatility
        results['annualized_ewma_vol'] = annualize_volatility(results['daily_ewma_vol'])

        # Identify high volatility periods
        results['high_vol_periods'] = identify_high_volatility_periods(results['daily_ewma_vol'])

        # Calculate summary statistics
        results['summary_stats'] = pd.DataFrame({
            'Daily_Volatility': results['daily_ewma_vol'].describe(),
            'Annualized_Volatility': results['annualized_ewma_vol'].describe()
        })

        logger.info("Volatility analysis summary generated successfully")
        return results

    except Exception as e:
        logger.error(f"Error generating volatility summary: {str(e)}")
        raise

def plot_recent_volatility_trend(daily_vol, annualized_vol, years=2,
                                high_vol_periods=None, save_path=None):
    """
    Generate volatility trend chart for the most recent N years.

    Args:
        daily_vol (pd.Series): Daily volatility series
        annualized_vol (pd.Series): Annualized volatility series
        years (int): Number of recent years to display (default: 2)
        high_vol_periods (pd.DataFrame, optional): High volatility periods
        save_path (str, optional): Path to save figure

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info(f"Generating recent {years}-year volatility trend chart")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/recent_ewma_volatility_trend.png"

        # Calculate date range for recent years
        end_date = daily_vol.index[-1]
        start_date = end_date - pd.DateOffset(years=years)

        # Filter data for recent period
        recent_mask = (daily_vol.index >= start_date) & (daily_vol.index <= end_date)
        recent_daily_vol = daily_vol[recent_mask]
        recent_annualized_vol = annualized_vol[recent_mask]

        logger.info(f"Recent {years}-year period: {start_date.date()} to {end_date.date()}")
        logger.info(f"Recent data points: {len(recent_daily_vol)}")

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=FIG_SIZE)

        # Plot annualized volatility
        ax.plot(recent_annualized_vol.index, recent_annualized_vol.values,
                color=KPMG_BLUE, linewidth=LINE_WIDTH, label='Annualized Volatility')
        ax.set_xlabel('Date', fontsize=FONT_AXIS)
        ax.set_ylabel('Annualized Volatility', fontsize=FONT_AXIS, color=KPMG_BLUE)
        ax.tick_params(axis='y', labelcolor=KPMG_BLUE)
        ax.grid(True, alpha=GRID_ALPHA)

        # Highlight high volatility periods if provided
        if high_vol_periods is not None and len(high_vol_periods) > 0:
            # Filter high volatility periods within recent range
            recent_high_vol = high_vol_periods[
                (high_vol_periods['end_date'] >= start_date) &
                (high_vol_periods['start_date'] <= end_date)
            ]

            for _, period in recent_high_vol.iterrows():
                # Adjust period dates to fit within recent range
                period_start = max(period['start_date'], start_date)
                period_end = min(period['end_date'], end_date)

                ax.axvspan(period_start, period_end,
                          alpha=0.2, color='red', label='High Vol Period' if _ == 0 else "")

        # Add major financial event annotations using unified function
        from visualization import add_event_annotations
        event_labels_added = add_event_annotations(
            ax, recent_annualized_vol,
            y_position='alternate'  # Alternate top/bottom for better visibility
        )

        # Add title
        ax.set_title(f'Recent {years}-Year EWMA Annualized Volatility Trend',
                    fontsize=FONT_TITLE, fontweight='bold', color=KPMG_BLUE, pad=20)

        # Add legend
        ax.legend(loc='best', fontsize=LEGEND_FONT_SIZE, frameon=True)

        # Format x-axis
        plt.xticks(rotation=45, fontsize=FONT_TICKS)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Recent {years}-year volatility trend chart saved to {save_path}")
        logger.info(f"Added event annotations: {', '.join(event_labels_added)}")

        return fig

    except Exception as e:
        logger.error(f"Error plotting recent volatility trend: {str(e)}")
        raise

def save_volatility_results(results, output_path=None):
    """
    Save volatility analysis results to CSV files.

    Args:
        results (dict): Results dictionary from generate_volatility_summary
        output_path (str, optional): Base path for output files
    """
    try:
        if output_path is None:
            output_path = TABLES_DIR

        # Save volatility series
        vol_file = f"{output_path}/ewma_volatility_series.csv"
        vol_df = pd.DataFrame({
            'Daily_Volatility': results['daily_ewma_vol'],
            'Annualized_Volatility': results['annualized_ewma_vol']
        })
        vol_df.to_csv(vol_file)
        logger.info(f"Volatility series saved to {vol_file}")

        # Save high volatility periods
        if len(results['high_vol_periods']) > 0:
            periods_file = f"{output_path}/high_volatility_periods.csv"
            results['high_vol_periods'].to_csv(periods_file, index=False)
            logger.info(f"High volatility periods saved to {periods_file}")

        # Save summary statistics
        stats_file = f"{output_path}/volatility_summary_stats.csv"
        results['summary_stats'].to_csv(stats_file)
        logger.info(f"Volatility summary statistics saved to {stats_file}")

    except Exception as e:
        logger.error(f"Error saving volatility results: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the volatility analysis module
    import logging
    logging.basicConfig(level=logging.INFO)

    # Create sample data for testing
    np.random.seed(42)
    dates = pd.date_range('2005-01-01', periods=1000, freq='B')
    test_returns = pd.Series(np.random.randn(1000) * 0.01, index=dates)

    print("Testing volatility analysis module...")
    results = generate_volatility_summary(test_returns)

    print("Daily EWMA volatility (first 10 values):")
    print(results['daily_ewma_vol'].head(10))
    print("\nAnnualized EWMA volatility (first 10 values):")
    print(results['annualized_ewma_vol'].head(10))
    print("\nHigh volatility periods:")
    print(results['high_vol_periods'])
    print("\nSummary statistics:")
    print(results['summary_stats'])

    # Plot volatility trend
    plot_volatility_trend(results['daily_ewma_vol'], results['annualized_ewma_vol'],
                         results['high_vol_periods'])
    print("Volatility trend chart generated successfully")