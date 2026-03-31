"""
Data loading module for financial risk management project.
Loads Excel data, converts dates, calculates returns, and performs quality checks.
"""

import pandas as pd
import numpy as np
import logging
from config import DATA_FILE, DATA_SHEET

# Set up logging
logger = logging.getLogger(__name__)

def load_data():
    """
    Load and preprocess financial data from Excel file.

    Returns:
        pd.DataFrame: Processed dataframe with datetime index and returns
    """
    try:
        logger.info(f"Loading data from {DATA_FILE}, sheet: {DATA_SHEET}")
        df = pd.read_excel(DATA_FILE, sheet_name=DATA_SHEET)

        # Check required columns
        required_cols = ['Date', 'SP500_Price_Index', 'US_Treasury_2Y_Yield',
                        'US_Treasury_10Y_Yield', 'US_HighYield_Spread']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Convert date from YYYYMMDD format to datetime
        df['Date'] = pd.to_datetime(df['Date'], format='%Y%m%d')
        df.set_index('Date', inplace=True)

        # Sort by date
        df.sort_index(inplace=True)

        # Data quality checks
        logger.info(f"Data shape: {df.shape}")
        logger.info(f"Date range: {df.index.min()} to {df.index.max()}")

        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.any():
            logger.warning(f"Missing values found:\n{missing_counts[missing_counts > 0]}")
            # Forward fill for yield and spread data
            df[['US_Treasury_2Y_Yield', 'US_Treasury_10Y_Yield', 'US_HighYield_Spread']] = \
                df[['US_Treasury_2Y_Yield', 'US_Treasury_10Y_Yield', 'US_HighYield_Spread']].ffill()
            # For price index, we can't forward fill - remove rows with NaN
            df.dropna(subset=['SP500_Price_Index'], inplace=True)

        # Calculate returns and changes
        df['SP500_Return'] = np.log(df['SP500_Price_Index'] / df['SP500_Price_Index'].shift(1))  # log returns
        df['UST_2Y_Change'] = df['US_Treasury_2Y_Yield'] - df['US_Treasury_2Y_Yield'].shift(1)   # absolute change
        df['UST_10Y_Change'] = df['US_Treasury_10Y_Yield'] - df['US_Treasury_10Y_Yield'].shift(1) # absolute change
        df['HY_Spread_Change'] = df['US_HighYield_Spread'] - df['US_HighYield_Spread'].shift(1)  # absolute change

        # Remove first row with NaN returns
        df.dropna(inplace=True)

        logger.info(f"Data loaded successfully. Final shape: {df.shape}")
        logger.info(f"Sample data:\n{df.head()}")

        return df

    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise

def get_factor_data(df):
    """
    Extract factor return data for analysis.

    Args:
        df (pd.DataFrame): Processed dataframe from load_data()

    Returns:
        pd.DataFrame: Factor returns dataframe
    """
    factor_cols = {
        'SP500': 'SP500_Return',
        'UST_2Y': 'UST_2Y_Change',
        'UST_10Y': 'UST_10Y_Change',
        'HY_Spread': 'HY_Spread_Change'
    }

    factor_data = pd.DataFrame()
    for factor_name, col_name in factor_cols.items():
        factor_data[factor_name] = df[col_name]

    return factor_data

if __name__ == "__main__":
    # Test the data loading
    import logging
    logging.basicConfig(level=logging.INFO)
    df = load_data()
    print(f"Data loaded: {df.shape}")
    print(df.head())
    factor_data = get_factor_data(df)
    print(f"Factor data shape: {factor_data.shape}")