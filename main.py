"""
Main execution module for financial risk management project.
Coordinates all analysis modules and generates final outputs.
"""

import pandas as pd
import numpy as np
import logging
import traceback
import sys
import time
from datetime import datetime

# Import project modules
from config import LOG_FILE, EXCEL_OUTPUT_FILE, FIGURES_DIR
from utils import setup_logging, generate_report_summary, save_summary_report
from data_loader import load_data, get_factor_data
from factor_analysis import generate_factor_summary, plot_correlation_heatmap, save_factor_results
from volatility_analysis import generate_volatility_summary, plot_volatility_trend, save_volatility_results
from correlation_analysis import generate_correlation_summary, plot_correlation_trend, save_correlation_results
from tail_risk import generate_tail_risk_summary, plot_tail_risk_distribution, save_tail_risk_results
from var_backtest import generate_backtest_summary, plot_backtest_results, save_backtest_results
from tail_risk_enhanced import generate_enhanced_tail_risk_summary, plot_tail_risk_comparison, save_enhanced_tail_risk_results
from var_backtest_enhanced import generate_enhanced_backtest_summary, plot_backtest_comparison, save_enhanced_backtest_results
from stress_test import generate_stress_test_summary, plot_stress_period_analysis, save_stress_test_results
from excel_exporter import export_all_results
from visualization import set_plot_style

logger = logging.getLogger(__name__)

def run_data_loading():
    """
    Run data loading and preprocessing.

    Returns:
        tuple: (raw_data, factor_data) DataFrames
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 1: DATA LOADING AND PREPROCESSING")
        logger.info("=" * 80)

        # Load data
        raw_data = load_data()

        # Extract factor data
        factor_data = get_factor_data(raw_data)

        logger.info(f"Raw data shape: {raw_data.shape}")
        logger.info(f"Factor data shape: {factor_data.shape}")
        logger.info(f"Factor data columns: {list(factor_data.columns)}")

        # Save sample data for verification
        sample_file = f"{FIGURES_DIR}/data_sample.csv"
        factor_data.head(100).to_csv(sample_file)
        logger.info(f"Data sample saved to {sample_file}")

        return raw_data, factor_data

    except Exception as e:
        logger.error(f"Data loading failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_factor_analysis(factor_data):
    """
    Run factor analysis.

    Args:
        factor_data (pd.DataFrame): Factor returns data

    Returns:
        dict: Factor analysis results
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 2: FACTOR ANALYSIS")
        logger.info("=" * 80)

        # Generate factor analysis summary
        factor_results = generate_factor_summary(factor_data)

        # Plot correlation heatmap
        plot_correlation_heatmap(factor_results['correlation_matrix'])

        # Save results
        save_factor_results(factor_results)

        logger.info("Factor analysis completed successfully")
        return factor_results

    except Exception as e:
        logger.error(f"Factor analysis failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_volatility_analysis(factor_data):
    """
    Run volatility analysis.

    Args:
        factor_data (pd.DataFrame): Factor returns data

    Returns:
        dict: Volatility analysis results
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 3: VOLATILITY ANALYSIS (EWMA)")
        logger.info("=" * 80)

        # Use SP500 returns for volatility analysis
        sp500_returns = factor_data['SP500']

        # Generate volatility analysis summary
        volatility_results = generate_volatility_summary(sp500_returns)

        # Plot volatility trend
        plot_volatility_trend(
            volatility_results['daily_ewma_vol'],
            volatility_results['annualized_ewma_vol'],
            volatility_results['high_vol_periods']
        )

        # Save results
        save_volatility_results(volatility_results)

        logger.info("Volatility analysis completed successfully")
        return volatility_results

    except Exception as e:
        logger.error(f"Volatility analysis failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_correlation_analysis(factor_data):
    """
    Run correlation analysis.

    Args:
        factor_data (pd.DataFrame): Factor returns data

    Returns:
        dict: Correlation analysis results
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 4: CORRELATION ANALYSIS (ROLLING)")
        logger.info("=" * 80)

        # Use SP500 and UST_10Y for correlation analysis
        sp500_returns = factor_data['SP500']
        ust10y_returns = factor_data['UST_10Y']

        # Generate correlation analysis summary
        correlation_results = generate_correlation_summary(sp500_returns, ust10y_returns)

        # Plot correlation trend
        plot_correlation_trend(
            correlation_results['rolling_correlation'],
            correlation_results['regime_analysis']
        )

        # Save results
        save_correlation_results(correlation_results)

        logger.info("Correlation analysis completed successfully")
        return correlation_results

    except Exception as e:
        logger.error(f"Correlation analysis failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_tail_risk_analysis(factor_data):
    """
    Run tail risk analysis.

    Args:
        factor_data (pd.DataFrame): Factor returns data

    Returns:
        dict: Tail risk results
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 5: TAIL RISK ANALYSIS (VaR & ES)")
        logger.info("=" * 80)

        # Use SP500 returns for tail risk analysis
        sp500_returns = factor_data['SP500']

        # Generate tail risk summary
        tail_risk_results = generate_tail_risk_summary(sp500_returns)

        # Plot tail risk distribution
        plot_tail_risk_distribution(
            sp500_returns,
            tail_risk_results['var_99'],
            tail_risk_results['es_99']
        )

        # Save results
        save_tail_risk_results(tail_risk_results)

        logger.info("Tail risk analysis completed successfully")
        return tail_risk_results

    except Exception as e:
        logger.error(f"Tail risk analysis failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_var_backtest(factor_data):
    """
    Run VaR backtest.

    Args:
        factor_data (pd.DataFrame): Factor returns data

    Returns:
        dict: Backtest results
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 6: VaR BACKTEST")
        logger.info("=" * 80)

        # Use SP500 returns for backtest
        sp500_returns = factor_data['SP500']

        # Generate backtest summary
        backtest_results = generate_backtest_summary(sp500_returns)

        # Plot backtest results
        plot_backtest_results(backtest_results['backtest'])

        # Save results
        save_backtest_results(backtest_results)

        logger.info("VaR backtest completed successfully")
        return backtest_results

    except Exception as e:
        logger.error(f"VaR backtest failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_enhanced_tail_risk_analysis(factor_data):
    """
    Run enhanced tail risk analysis with multiple window comparisons.

    Args:
        factor_data (pd.DataFrame): Factor returns data

    Returns:
        dict: Enhanced tail risk results with 2-year and 3-year window comparisons
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 6b: ENHANCED TAIL RISK ANALYSIS (2Y & 3Y Windows)")
        logger.info("=" * 80)

        # Use SP500 returns for enhanced tail risk analysis
        sp500_returns = factor_data['SP500']

        # Generate enhanced tail risk summary
        enhanced_tail_risk_results = generate_enhanced_tail_risk_summary(sp500_returns)

        # Plot tail risk comparison
        plot_tail_risk_comparison(enhanced_tail_risk_results)

        # Save enhanced results
        save_enhanced_tail_risk_results(enhanced_tail_risk_results)

        logger.info("Enhanced tail risk analysis completed successfully")
        return enhanced_tail_risk_results

    except Exception as e:
        logger.error(f"Enhanced tail risk analysis failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_enhanced_var_backtest(factor_data):
    """
    Run enhanced VaR backtest with multiple window comparisons.

    Args:
        factor_data (pd.DataFrame): Factor returns data

    Returns:
        dict: Enhanced backtest results with 2-year and 3-year window comparisons
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 6c: ENHANCED VaR BACKTEST (2Y & 3Y Windows)")
        logger.info("=" * 80)

        # Use SP500 returns for enhanced backtest
        sp500_returns = factor_data['SP500']

        # Generate enhanced backtest summary
        enhanced_backtest_results = generate_enhanced_backtest_summary(sp500_returns)

        # Plot backtest comparison
        plot_backtest_comparison(enhanced_backtest_results, enhanced_backtest_results.get('comparison', {}))

        # Save enhanced results
        save_enhanced_backtest_results(enhanced_backtest_results)

        logger.info("Enhanced VaR backtest completed successfully")
        return enhanced_backtest_results

    except Exception as e:
        logger.error(f"Enhanced VaR backtest failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_stress_test(factor_data):
    """
    Run stress test analysis.

    Args:
        factor_data (pd.DataFrame): Factor returns data

    Returns:
        dict: Stress test results
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 7: STRESS TEST ANALYSIS")
        logger.info("=" * 80)

        # Generate stress test summary
        stress_test_results = generate_stress_test_summary(factor_data)

        # Plot stress period analysis
        plot_stress_period_analysis(
            stress_test_results['periods']['stress_data'],
            stress_test_results['periods']['normal_data']
        )

        # Save results
        save_stress_test_results(stress_test_results)

        logger.info("Stress test analysis completed successfully")
        return stress_test_results

    except Exception as e:
        logger.error(f"Stress test analysis failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def run_excel_export(factor_data, all_results):
    """
    Export all results to Excel.

    Args:
        factor_data (pd.DataFrame): Factor returns data
        all_results (dict): Dictionary with all analysis results

    Returns:
        str: Path to exported Excel file
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 8: EXCEL EXPORT")
        logger.info("=" * 80)

        # Extract individual results
        factor_results = all_results.get('factor_analysis', {})
        volatility_results = all_results.get('volatility_analysis', {})
        correlation_results = all_results.get('correlation_analysis', {})
        tail_risk_results = all_results.get('tail_risk_analysis', {})
        backtest_results = all_results.get('var_backtest', {})
        stress_test_results = all_results.get('stress_test', {})

        # Export to Excel
        excel_file = export_all_results(
            factor_data, factor_results,
            volatility_results, correlation_results,
            tail_risk_results, backtest_results,
            stress_test_results
        )

        logger.info(f"All results exported to {excel_file}")
        return excel_file

    except Exception as e:
        logger.error(f"Excel export failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def generate_final_report(all_results, execution_time):
    """
    Generate final execution report.

    Args:
        all_results (dict): Dictionary with all analysis results
        execution_time (float): Total execution time in seconds

    Returns:
        str: Path to saved report file
    """
    try:
        logger.info("=" * 80)
        logger.info("STEP 9: FINAL REPORT GENERATION")
        logger.info("=" * 80)

        # Prepare report data
        report_data = {
            'execution_summary': {
                'start_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'execution_time_seconds': execution_time,
                'execution_time_minutes': execution_time / 60,
                'modules_completed': len(all_results)
            },
            'key_findings': {
                'data_loaded': 'Yes' if 'raw_data' in all_results else 'No',
                'analyses_completed': list(all_results.keys())
            }
        }

        # Generate summary text
        summary_text = generate_report_summary(report_data)

        # Add execution details
        summary_text += f"\n\nEXECUTION DETAILS:\n"
        summary_text += f"{'='*40}\n"
        summary_text += f"Total execution time: {execution_time:.2f} seconds ({execution_time/60:.2f} minutes)\n"
        summary_text += f"Log file: {LOG_FILE}\n"
        summary_text += f"Excel output: {EXCEL_OUTPUT_FILE}\n"
        summary_text += f"Figures directory: {FIGURES_DIR}\n"

        # Add module completion status
        summary_text += f"\nMODULE COMPLETION STATUS:\n"
        summary_text += f"{'='*40}\n"
        for module_name in all_results.keys():
            summary_text += f"✓ {module_name}\n"

        # Save report
        report_file = save_summary_report(summary_text)

        logger.info(f"Final report generated: {report_file}")
        return report_file

    except Exception as e:
        logger.error(f"Report generation failed: {str(e)}")
        logger.error(traceback.format_exc())
        raise

def main():
    """
    Main execution function.
    """
    start_time = time.time()

    try:
        # Setup logging
        setup_logging(logging.INFO)
        logger.info("=" * 80)
        logger.info("FINANCIAL RISK MANAGEMENT ANALYSIS")
        logger.info("=" * 80)
        logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Log file: {LOG_FILE}")

        # Set plot style
        set_plot_style()
        logger.info("Plot style configured")

        # Dictionary to store all results
        all_results = {}

        # Step 1: Data loading
        raw_data, factor_data = run_data_loading()
        all_results['raw_data'] = raw_data
        all_results['factor_data'] = factor_data

        # Step 2: Factor analysis
        factor_results = run_factor_analysis(factor_data)
        all_results['factor_analysis'] = factor_results

        # Step 3: Volatility analysis
        volatility_results = run_volatility_analysis(factor_data)
        all_results['volatility_analysis'] = volatility_results

        # Step 4: Correlation analysis
        correlation_results = run_correlation_analysis(factor_data)
        all_results['correlation_analysis'] = correlation_results

        # Step 5: Tail risk analysis
        tail_risk_results = run_tail_risk_analysis(factor_data)
        all_results['tail_risk_analysis'] = tail_risk_results

        # Step 6: VaR backtest
        backtest_results = run_var_backtest(factor_data)
        all_results['var_backtest'] = backtest_results

        # Step 7: Stress test
        stress_test_results = run_stress_test(factor_data)
        all_results['stress_test'] = stress_test_results

        # Step 8: Excel export
        excel_file = run_excel_export(factor_data, all_results)
        all_results['excel_output'] = excel_file

        # Calculate execution time
        execution_time = time.time() - start_time

        # Step 9: Final report
        report_file = generate_final_report(all_results, execution_time)
        all_results['final_report'] = report_file

        # Success message
        logger.info("=" * 80)
        logger.info("ANALYSIS COMPLETED SUCCESSFULLY!")
        logger.info("=" * 80)
        logger.info(f"Total execution time: {execution_time:.2f} seconds")
        logger.info(f"Excel output: {excel_file}")
        logger.info(f"Final report: {report_file}")
        logger.info(f"Log file: {LOG_FILE}")

        print("\n" + "=" * 80)
        print("FINANCIAL RISK MANAGEMENT ANALYSIS COMPLETED")
        print("=" * 80)
        print(f"✓ Execution time: {execution_time:.2f} seconds ({execution_time/60:.2f} minutes)")
        print(f"✓ Excel results: {excel_file}")
        print(f"✓ Analysis report: {report_file}")
        print(f"✓ Log file: {LOG_FILE}")
        print(f"✓ Figures saved to: {FIGURES_DIR}")
        print("=" * 80)

        return True

    except Exception as e:
        execution_time = time.time() - start_time
        logger.error("=" * 80)
        logger.error("ANALYSIS FAILED!")
        logger.error("=" * 80)
        logger.error(f"Error: {str(e)}")
        logger.error(f"Execution time before failure: {execution_time:.2f} seconds")
        logger.error(traceback.format_exc())

        print("\n" + "=" * 80)
        print("ANALYSIS FAILED!")
        print("=" * 80)
        print(f"Error: {str(e)}")
        print(f"See log file for details: {LOG_FILE}")
        print("=" * 80)

        return False

def run_test_mode():
    """
    Run in test mode with smaller dataset.
    """
    try:
        print("Running in test mode...")

        # Create test data
        dates = pd.date_range('2020-01-01', periods=500, freq='B')
        test_factor_data = pd.DataFrame({
            'SP500': np.random.randn(500) * 0.01,
            'UST_2Y': np.random.randn(500) * 0.005,
            'UST_10Y': np.random.randn(500) * 0.004,
            'HY_Spread': np.random.randn(500) * 0.003
        }, index=dates)

        print(f"Test data created: {test_factor_data.shape}")

        # Run analyses on test data
        print("\n1. Running factor analysis...")
        factor_results = generate_factor_summary(test_factor_data)
        print(f"   Correlation matrix shape: {factor_results['correlation_matrix'].shape}")

        print("\n2. Running volatility analysis...")
        volatility_results = generate_volatility_summary(test_factor_data['SP500'])
        print(f"   Daily volatility calculated")

        print("\n3. Running correlation analysis...")
        correlation_results = generate_correlation_summary(
            test_factor_data['SP500'], test_factor_data['UST_10Y']
        )
        print(f"   Rolling correlation calculated")

        print("\n4. Running tail risk analysis...")
        tail_risk_results = generate_tail_risk_summary(test_factor_data['SP500'])
        print(f"   99% VaR: {tail_risk_results['var_99']['var']:.4%}")

        print("\n5. Running backtest...")
        backtest_results = generate_backtest_summary(test_factor_data['SP500'])
        print(f"   Violation rate: {backtest_results['backtest']['violation_rate']:.4%}")

        print("\n6. Running stress test...")
        stress_test_results = generate_stress_test_summary(test_factor_data)
        print(f"   Stress period identified")

        print("\n" + "=" * 80)
        print("TEST MODE COMPLETED SUCCESSFULLY!")
        print("All modules are functioning correctly.")
        print("=" * 80)

        return True

    except Exception as e:
        print(f"\nTest mode failed: {str(e)}")
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Parse command line arguments
    import argparse

    parser = argparse.ArgumentParser(description='Financial Risk Management Analysis')
    parser.add_argument('--test', action='store_true',
                       help='Run in test mode with sample data')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')

    args = parser.parse_args()

    # Set logging level
    log_level = logging.DEBUG if args.verbose else logging.INFO

    if args.test:
        # Run test mode
        success = run_test_mode()
        sys.exit(0 if success else 1)
    else:
        # Run full analysis
        setup_logging(log_level)
        success = main()
        sys.exit(0 if success else 1)