"""
Factor analysis module for financial risk management project.
Calculates correlation matrix, volatilities, and generates heatmap.
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import logging
from config import FIGURES_DIR, TABLES_DIR, COLOR_PRIMARY, FIG_SIZE, DPI, FONT_TITLE, FONT_AXIS, FONT_TICKS, KPMG_BLUE, KPMG_GREEN, KPMG_GRAY, LINE_WIDTH, GRID_ALPHA, LEGEND_FONT_SIZE

logger = logging.getLogger(__name__)

def calculate_correlation_matrix(factor_data):
    """
    Calculate correlation matrix for factor returns.

    Args:
        factor_data (pd.DataFrame): Factor returns dataframe

    Returns:
        pd.DataFrame: Correlation matrix
    """
    try:
        logger.info("Calculating correlation matrix")
        corr_matrix = factor_data.corr()
        logger.info(f"Correlation matrix:\n{corr_matrix}")
        return corr_matrix
    except Exception as e:
        logger.error(f"Error calculating correlation matrix: {str(e)}")
        raise

def calculate_volatilities(factor_data, annualization_factor=252):
    """
    Calculate annualized volatilities for each factor.

    Args:
        factor_data (pd.DataFrame): Factor returns dataframe
        annualization_factor (int): Days to annualize (252 trading days)

    Returns:
        pd.Series: Annualized volatilities
    """
    try:
        logger.info("Calculating annualized volatilities")
        daily_vol = factor_data.std()
        annualized_vol = daily_vol * np.sqrt(annualization_factor)

        # Convert to percentage
        annualized_vol_pct = annualized_vol * 100

        logger.info(f"Daily volatilities:\n{daily_vol}")
        logger.info(f"Annualized volatilities (%):\n{annualized_vol_pct}")

        return annualized_vol_pct
    except Exception as e:
        logger.error(f"Error calculating volatilities: {str(e)}")
        raise

def plot_correlation_heatmap(corr_matrix, save_path=None):
    """
    Plot correlation heatmap with professional styling.

    Args:
        corr_matrix (pd.DataFrame): Correlation matrix
        save_path (str, optional): Path to save figure. If None, uses default.

    Returns:
        matplotlib.figure.Figure: The figure object
    """
    try:
        logger.info("Generating correlation heatmap")

        if save_path is None:
            save_path = f"{FIGURES_DIR}/factor_correlation_matrix.png"

        # Set style
        plt.style.use('seaborn-v0_8-whitegrid')
        fig, ax = plt.subplots(figsize=FIG_SIZE)

        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".3f",
                   cmap="coolwarm", center=0, square=True,
                   cbar_kws={"shrink": 0.8}, ax=ax)

        # Customize appearance - KPMG professional styling
        ax.set_title("Factor Correlation Matrix", fontsize=FONT_TITLE,
                    fontweight='bold', color=KPMG_BLUE, pad=20)
        ax.tick_params(axis='both', which='major', labelsize=FONT_TICKS)

        # Adjust layout
        plt.tight_layout()

        # Save figure
        fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Heatmap saved to {save_path}")

        return fig
    except Exception as e:
        logger.error(f"Error plotting correlation heatmap: {str(e)}")
        raise

def generate_factor_summary(factor_data):
    """
    Generate comprehensive factor analysis summary.

    Args:
        factor_data (pd.DataFrame): Factor returns dataframe

    Returns:
        dict: Dictionary containing all analysis results
    """
    try:
        logger.info("Generating factor analysis summary")

        results = {}

        # Basic statistics
        results['descriptive_stats'] = factor_data.describe()

        # Correlation matrix
        results['correlation_matrix'] = calculate_correlation_matrix(factor_data)

        # Volatilities
        results['annualized_volatilities'] = calculate_volatilities(factor_data)

        # Additional metrics
        results['skewness'] = factor_data.skew()
        results['kurtosis'] = factor_data.kurtosis()

        logger.info("Factor analysis summary generated successfully")
        return results
    except Exception as e:
        logger.error(f"Error generating factor summary: {str(e)}")
        raise

def save_factor_results(results, output_path=None):
    """
    Save factor analysis results to CSV files.

    Args:
        results (dict): Results dictionary from generate_factor_summary
        output_path (str, optional): Base path for output files
    """
    try:
        if output_path is None:
            output_path = TABLES_DIR

        # Save correlation matrix
        corr_file = f"{output_path}/factor_correlation_matrix.csv"
        results['correlation_matrix'].to_csv(corr_file)
        logger.info(f"Correlation matrix saved to {corr_file}")

        # Save volatilities
        vol_file = f"{output_path}/factor_volatilities.csv"
        results['annualized_volatilities'].to_csv(vol_file, header=['Annualized_Volatility_%'])
        logger.info(f"Volatilities saved to {vol_file}")

        # Save descriptive stats
        stats_file = f"{output_path}/factor_descriptive_stats.csv"
        results['descriptive_stats'].to_csv(stats_file)
        logger.info(f"Descriptive statistics saved to {stats_file}")

    except Exception as e:
        logger.error(f"Error saving factor results: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the factor analysis module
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

    print("Testing factor analysis module...")
    results = generate_factor_summary(test_data)
    print("Correlation matrix:")
    print(results['correlation_matrix'])
    print("\nAnnualized volatilities (%):")
    print(results['annualized_volatilities'])

    # Plot heatmap
    plot_correlation_heatmap(results['correlation_matrix'])
    print("Heatmap generated successfully")