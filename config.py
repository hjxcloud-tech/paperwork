"""
Configuration file for financial risk management project.
"""

import os

# Base paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = PROJECT_ROOT
CODE_DIR = os.path.join(PROJECT_ROOT, "code")
RESULT_DIR = os.path.join(PROJECT_ROOT, "result")

# Data file
DATA_FILE = os.path.join(DATA_DIR, "Personal_Project_Data.xlsx")
DATA_SHEET = "Daily"

# Result subdirectories
ANALYSIS_RESULTS_DIR = os.path.join(RESULT_DIR, "analysis_results")
FIGURES_DIR = os.path.join(ANALYSIS_RESULTS_DIR, "figures")
TABLES_DIR = os.path.join(ANALYSIS_RESULTS_DIR, "tables")
REPORTS_DIR = os.path.join(ANALYSIS_RESULTS_DIR, "reports")

# Consolidated output
EXCEL_OUTPUT_FILE = os.path.join(RESULT_DIR, "consolidated_results.xlsx")
LOG_FILE = os.path.join(RESULT_DIR, "risk_analysis.log")

# Analysis parameters
EWMA_LAMBDA = 0.94
ROLLING_WINDOW = 252  # trading days in a year
ROLLING_WINDOW_2YEAR = 504  # trading days in 2 years
VAR_CONFIDENCE = 0.99
BACKTEST_CONFIDENCE = 0.99
RECENT_WINDOW_YEARS = 2  # years for tail risk and backtest
RECENT_WINDOW_YEARS_3YEAR = 3  # 3 years for enhanced analysis
COMPARISON_WINDOWS = [2, 3]  # years for comparison analysis
STRESS_TEST_START = "2008-09-15"
STRESS_TEST_END = "2008-11-15"

# Visualization settings
PLOT_STYLE = "seaborn-v0_8-whitegrid"
COLOR_PRIMARY = "#1f3b73"  # dark blue
COLOR_SECONDARY = "#2c4d9c"
COLOR_TERTIARY = "#3a5fc4"
FIG_SIZE = (10, 6)  # inches
DPI = 300
FONT_TITLE = 14
FONT_AXIS = 12
FONT_TICKS = 10

# KPMG professional styling
KPMG_BLUE = "#00338D"
KPMG_GREEN = "#00A3A1"
KPMG_GRAY = "#6D6E71"
LINE_WIDTH = 1.5
GRID_ALPHA = 0.3
LEGEND_FONT_SIZE = 10

# Major financial events for timeline annotations
MAJOR_EVENTS = {
    "Subprime Crisis": "2008-01-01",
    "Lehman Bankruptcy": "2008-09-15",
    "Global Financial Crisis Peak": "2008-10-09",
    "European Debt Crisis": "2010-05-02",
    "US Fed Taper Tantrum": "2013-06-19",
    "Chinese Stock Market Crash": "2015-06-01",
    "Fed Rate Hike & Balance Sheet Reduction": "2018-01-01",
    "US Treasury Yield Curve Inversion": "2019-08-14",
    "COVID-19 Pandemic Declared": "2020-03-11",
    "High Inflation & Rate Hikes": "2022-03-01",
    "Trade War": "2025-04-01"
}

# Unified event short name mapping for consistent annotations
EVENT_SHORT_NAMES = {
    "Subprime Crisis": "Subprime",
    "Lehman Brothers Bankruptcy": "Lehman",
    "Global Financial Crisis Peak": "GFC Peak",
    "European Debt Crisis": "Euro Crisis",
    "US Fed Taper Tantrum": "Taper Tantrum",
    "Chinese Stock Market Crash": "China Crash",
    "Fed Rate Hike & Balance Sheet Reduction": "Fed Hikes",
    "US Treasury Yield Curve Inversion": "Yield Inv.",
    "COVID-19 Pandemic Declared": "COVID-19",
    "High Inflation & Rate Hikes": "High Inflation",
    "AI Bubble Fears & Trade War": "AI Bubble"
}

# Event annotation style configuration for consistent, visible annotations
EVENT_LINE_COLOR = "#FF0000"  # Red for better visibility
EVENT_LINE_WIDTH = 1.5
EVENT_LINE_ALPHA = 0.9
EVENT_TEXT_COLOR = "#00338D"  # KPMG deep blue
EVENT_TEXT_SIZE = 9
EVENT_BOX_ALPHA = 0.9

# Create directories if they don't exist
for directory in [RESULT_DIR, ANALYSIS_RESULTS_DIR, FIGURES_DIR, TABLES_DIR, REPORTS_DIR]:
    os.makedirs(directory, exist_ok=True)