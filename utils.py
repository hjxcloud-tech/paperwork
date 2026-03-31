"""
Utility functions for financial risk management project.
"""

import pandas as pd
import numpy as np
import logging
import sys
import traceback
from datetime import datetime, timedelta
from config import LOG_FILE

def setup_logging(log_level=logging.INFO):
    """
    Set up logging configuration.

    Args:
        log_level: Logging level (default: logging.INFO)

    Returns:
        logging.Logger: Configured logger
    """
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(log_level)

    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler
    try:
        file_handler = logging.FileHandler(LOG_FILE, mode='w')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"Warning: Could not set up file logging: {e}")

    return logger

def calculate_trading_days(start_date, end_date):
    """
    Calculate number of trading days between two dates (approximate).

    Args:
        start_date (datetime): Start date
        end_date (datetime): End date

    Returns:
        int: Approximate number of trading days
    """
    # Count weekdays (Mon-Fri)
    days = np.busday_count(start_date.date(), end_date.date())
    return int(days)

def calculate_annualization_factor(trading_days=252):
    """
    Calculate annualization factor for volatility.

    Args:
        trading_days (int): Number of trading days in a year

    Returns:
        float: Annualization factor
    """
    return np.sqrt(trading_days)

def format_percentage(value, decimals=2):
    """
    Format value as percentage string.

    Args:
        value (float): Value to format
        decimals (int): Number of decimal places

    Returns:
        str: Formatted percentage string
    """
    return f"{value * 100:.{decimals}f}%"

def format_bps(value, decimals=0):
    """
    Format value as basis points string.

    Args:
        value (float): Value to format
        decimals (int): Number of decimal places

    Returns:
        str: Formatted basis points string
    """
    return f"{value * 10000:.{decimals}f} bps"

def calculate_sharpe_ratio(returns, risk_free_rate=0.0, annualization_factor=252):
    """
    Calculate Sharpe ratio.

    Args:
        returns (pd.Series): Return series
        risk_free_rate (float): Annual risk-free rate
        annualization_factor (int): Annualization factor

    Returns:
        float: Sharpe ratio
    """
    excess_returns = returns - risk_free_rate / annualization_factor
    sharpe = np.sqrt(annualization_factor) * excess_returns.mean() / returns.std()
    return sharpe

def calculate_sortino_ratio(returns, risk_free_rate=0.0, annualization_factor=252):
    """
    Calculate Sortino ratio.

    Args:
        returns (pd.Series): Return series
        risk_free_rate (float): Annual risk-free rate
        annualization_factor (int): Annualization factor

    Returns:
        float: Sortino ratio
    """
    excess_returns = returns - risk_free_rate / annualization_factor
    downside_returns = returns[returns < 0]
    if len(downside_returns) == 0:
        return np.nan
    downside_deviation = downside_returns.std()
    sortino = np.sqrt(annualization_factor) * excess_returns.mean() / downside_deviation
    return sortino

def calculate_calmar_ratio(returns, max_drawdown):
    """
    Calculate Calmar ratio.

    Args:
        returns (pd.Series): Return series
        max_drawdown (float): Maximum drawdown

    Returns:
        float: Calmar ratio
    """
    if max_drawdown == 0:
        return np.nan
    annual_return = returns.mean() * 252
    calmar = annual_return / abs(max_drawdown)
    return calmar

def winsorize_series(series, lower_percentile=1, upper_percentile=99):
    """
    Winsorize a series by capping extreme values.

    Args:
        series (pd.Series): Series to winsorize
        lower_percentile (float): Lower percentile for winsorizing
        upper_percentile (float): Upper percentile for winsorizing

    Returns:
        pd.Series: Winsorized series
    """
    lower_bound = np.percentile(series.dropna(), lower_percentile)
    upper_bound = np.percentile(series.dropna(), upper_percentile)

    winsorized = series.clip(lower=lower_bound, upper=upper_bound)
    return winsorized

def check_stationarity(series, max_lags=None):
    """
    Check stationarity of a time series using Augmented Dickey-Fuller test.

    Args:
        series (pd.Series): Time series to test
        max_lags (int, optional): Maximum lags for ADF test

    Returns:
        dict: Dictionary with test results
    """
    try:
        from statsmodels.tsa.stattools import adfuller

        result = adfuller(series.dropna(), maxlag=max_lags)

        return {
            'adf_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < 0.05
        }
    except ImportError:
        print("Warning: statsmodels not installed. Skipping stationarity test.")
        return None

def calculate_autocorrelation(series, lags=10):
    """
    Calculate autocorrelation for a series.

    Args:
        series (pd.Series): Time series
        lags (int): Number of lags to calculate

    Returns:
        pd.Series: Autocorrelation values for each lag
    """
    autocorr = pd.Series([series.autocorr(lag=i) for i in range(1, lags + 1)])
    autocorr.index = pd.RangeIndex(1, lags + 1)
    autocorr.index.name = 'Lag'
    return autocorr

def calculate_rolling_statistics(series, window=252, statistics=None):
    """
    Calculate multiple rolling statistics for a series.

    Args:
        series (pd.Series): Time series
        window (int): Rolling window size
        statistics (list): List of statistics to calculate

    Returns:
        pd.DataFrame: DataFrame with rolling statistics
    """
    if statistics is None:
        statistics = ['mean', 'std', 'min', 'max', 'skew', 'kurt']

    results = {}

    for stat in statistics:
        if stat == 'mean':
            results[f'rolling_{window}_{stat}'] = series.rolling(window=window).mean()
        elif stat == 'std':
            results[f'rolling_{window}_{stat}'] = series.rolling(window=window).std()
        elif stat == 'min':
            results[f'rolling_{window}_{stat}'] = series.rolling(window=window).min()
        elif stat == 'max':
            results[f'rolling_{window}_{stat}'] = series.rolling(window=window).max()
        elif stat == 'skew':
            results[f'rolling_{window}_{stat}'] = series.rolling(window=window).skew()
        elif stat == 'kurt':
            results[f'rolling_{window}_{stat}'] = series.rolling(window=window).kurt()

    return pd.DataFrame(results)

def handle_nan_values(df, method='forward_fill', threshold=0.1):
    """
    Handle NaN values in a DataFrame.

    Args:
        df (pd.DataFrame): DataFrame with potential NaN values
        method (str): Method for handling NaN values ('forward_fill', 'backward_fill', 'drop', 'interpolate')
        threshold (float): Maximum percentage of NaN values allowed before dropping column

    Returns:
        pd.DataFrame: DataFrame with NaN values handled
    """
    df_clean = df.copy()

    # Check for columns with too many NaN values
    nan_percentage = df_clean.isna().mean()
    columns_to_drop = nan_percentage[nan_percentage > threshold].index.tolist()

    if columns_to_drop:
        print(f"Warning: Dropping columns with >{threshold*100}% NaN values: {columns_to_drop}")
        df_clean = df_clean.drop(columns=columns_to_drop)

    # Handle remaining NaN values
    if method == 'forward_fill':
        df_clean = df_clean.ffill()
    elif method == 'backward_fill':
        df_clean = df_clean.bfill()
    elif method == 'drop':
        df_clean = df_clean.dropna()
    elif method == 'interpolate':
        df_clean = df_clean.interpolate(method='linear')

    # Drop any remaining NaN values
    df_clean = df_clean.dropna()

    return df_clean

def calculate_returns_from_prices(prices, method='log'):
    """
    Calculate returns from price series.

    Args:
        prices (pd.Series): Price series
        method (str): Return calculation method ('log' or 'simple')

    Returns:
        pd.Series: Return series
    """
    if method == 'log':
        returns = np.log(prices / prices.shift(1))
    elif method == 'simple':
        returns = prices.pct_change()
    else:
        raise ValueError("Method must be 'log' or 'simple'")

    return returns

def calculate_rolling_beta(stock_returns, market_returns, window=252):
    """
    Calculate rolling beta of stock relative to market.

    Args:
        stock_returns (pd.Series): Stock return series
        market_returns (pd.Series): Market return series
        window (int): Rolling window size

    Returns:
        pd.Series: Rolling beta series
    """
    # Align returns
    aligned_data = pd.DataFrame({
        'stock': stock_returns,
        'market': market_returns
    }).dropna()

    # Calculate rolling covariance and variance
    rolling_cov = aligned_data['stock'].rolling(window=window).cov(aligned_data['market'])
    rolling_var = aligned_data['market'].rolling(window=window).var()

    # Calculate rolling beta
    rolling_beta = rolling_cov / rolling_var

    return rolling_beta

def generate_report_summary(results_dict):
    """
    Generate a text summary from results dictionary.

    Args:
        results_dict (dict): Dictionary with analysis results

    Returns:
        str: Formatted summary text
    """
    summary_lines = []
    summary_lines.append("=" * 80)
    summary_lines.append("FINANCIAL RISK ANALYSIS REPORT SUMMARY")
    summary_lines.append("=" * 80)
    summary_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary_lines.append("")

    for section, results in results_dict.items():
        summary_lines.append(f"{section.upper()}")
        summary_lines.append("-" * 40)

        if isinstance(results, dict):
            for key, value in results.items():
                if isinstance(value, (int, float)):
                    # Format numbers appropriately
                    if abs(value) < 0.01:
                        formatted_value = f"{value:.6f}"
                    elif abs(value) < 1:
                        formatted_value = f"{value:.4f}"
                    else:
                        formatted_value = f"{value:.2f}"

                    # Add percentage sign for certain metrics
                    if any(term in key.lower() for term in ['return', 'volatility', 'var', 'es', 'drawdown']):
                        if not any(term in key.lower() for term in ['ratio', 'correlation', 'beta']):
                            formatted_value = f"{value*100:.2f}%" if abs(value) < 1 else f"{value:.2f}%"

                    summary_lines.append(f"  {key}: {formatted_value}")
                elif isinstance(value, str):
                    summary_lines.append(f"  {key}: {value}")
                elif isinstance(value, pd.DataFrame):
                    summary_lines.append(f"  {key}: DataFrame with shape {value.shape}")
                elif isinstance(value, pd.Series):
                    summary_lines.append(f"  {key}: Series with {len(value)} values")
        elif isinstance(results, str):
            summary_lines.append(f"  {results}")
        elif isinstance(results, (pd.DataFrame, pd.Series)):
            summary_lines.append(f"  Shape: {results.shape}")

        summary_lines.append("")

    summary_lines.append("=" * 80)

    return "\n".join(summary_lines)

def save_summary_report(summary_text, filepath=None):
    """
    Save summary report to file.

    Args:
        summary_text (str): Summary text
        filepath (str, optional): Path to save file

    Returns:
        str: Path to saved file
    """
    if filepath is None:
        from config import REPORTS_DIR
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = f"{REPORTS_DIR}/analysis_summary_{timestamp}.txt"

    with open(filepath, 'w') as f:
        f.write(summary_text)

    print(f"Summary report saved to: {filepath}")
    return filepath

def check_python_version():
    """
    Check Python version and warn if below recommended version.

    Returns:
        bool: True if Python version is acceptable
    """
    import sys

    major, minor = sys.version_info[:2]

    if major < 3 or (major == 3 and minor < 8):
        print(f"Warning: Python {major}.{minor} detected. Recommended: Python 3.8+")
        return False

    return True

def check_package_versions():
    """
    Check installed package versions.

    Returns:
        dict: Dictionary with package version information
    """
    packages = ['pandas', 'numpy', 'matplotlib', 'seaborn', 'scipy']
    versions = {}

    for package in packages:
        try:
            module = __import__(package)
            versions[package] = getattr(module, '__version__', 'Unknown')
        except ImportError:
            versions[package] = 'Not installed'

    return versions

if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")

    # Create test data
    dates = pd.date_range('2023-01-01', periods=100, freq='B')
    test_series = pd.Series(np.random.randn(100).cumsum(), index=dates)

    # Test functions
    print(f"Trading days: {calculate_trading_days(dates[0], dates[-1])}")
    print(f"Annualization factor: {calculate_annualization_factor():.4f}")
    print(f"Format percentage: {format_percentage(0.123456)}")
    print(f"Format bps: {format_bps(0.0123)}")

    returns = test_series.pct_change().dropna()
    print(f"Sharpe ratio: {calculate_sharpe_ratio(returns):.4f}")

    # Test winsorize
    winsorized = winsorize_series(test_series)
    print(f"Original range: {test_series.min():.4f} to {test_series.max():.4f}")
    print(f"Winsorized range: {winsorized.min():.4f} to {winsorized.max():.4f}")

    # Test rolling statistics
    rolling_stats = calculate_rolling_statistics(returns, window=20)
    print(f"Rolling statistics shape: {rolling_stats.shape}")

    # Test summary generation
    test_results = {
        'basic_stats': {
            'mean_return': 0.0005,
            'volatility': 0.0123,
            'sharpe_ratio': 0.45
        },
        'risk_metrics': {
            'var_95': 0.0234,
            'expected_shortfall_95': 0.0345
        }
    }

    summary = generate_report_summary(test_results)
    print("\nGenerated summary:")
    print(summary[:500] + "...")