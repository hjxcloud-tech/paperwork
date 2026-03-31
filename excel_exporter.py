"""
Excel export module for financial risk management project.
Exports all analysis results to a consolidated Excel workbook.
"""

import pandas as pd
import numpy as np
import logging
import os
from datetime import datetime
from config import EXCEL_OUTPUT_FILE, FIGURES_DIR, COLOR_PRIMARY

logger = logging.getLogger(__name__)

def create_excel_workbook():
    """
    Create a new Excel workbook with default formatting.

    Returns:
        pd.ExcelWriter: Excel writer object
    """
    try:
        logger.info(f"Creating Excel workbook: {EXCEL_OUTPUT_FILE}")

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(EXCEL_OUTPUT_FILE), exist_ok=True)

        # Create Excel writer with openpyxl engine
        writer = pd.ExcelWriter(EXCEL_OUTPUT_FILE, engine='openpyxl')

        return writer

    except Exception as e:
        logger.error(f"Error creating Excel workbook: {str(e)}")
        raise

def add_summary_sheet(writer, factor_data, factor_analysis_results,
                     volatility_results, correlation_results,
                     tail_risk_results, backtest_results, stress_test_results):
    """
    Add summary sheet with key metrics.

    Args:
        writer (pd.ExcelWriter): Excel writer object
        factor_data (pd.DataFrame): Factor returns data
        factor_analysis_results (dict): Factor analysis results
        volatility_results (dict): Volatility analysis results
        correlation_results (dict): Correlation analysis results
        tail_risk_results (dict): Tail risk results
        backtest_results (dict): Backtest results
        stress_test_results (dict): Stress test results
    """
    try:
        logger.info("Adding summary sheet")

        # Create summary dataframe
        summary_data = []

        # 1. Basic Data Information
        summary_data.append(["DATA INFORMATION", ""])
        summary_data.append(["Start Date", factor_data.index[0].strftime('%Y-%m-%d')])
        summary_data.append(["End Date", factor_data.index[-1].strftime('%Y-%m-%d')])
        summary_data.append(["Total Observations", len(factor_data)])
        summary_data.append(["Factors", "SP500, UST_2Y, UST_10Y, HY_Spread"])
        summary_data.append(["", ""])

        # 2. Factor Analysis Summary
        summary_data.append(["FACTOR ANALYSIS", ""])
        if 'annualized_volatilities' in factor_analysis_results:
            for factor, vol in factor_analysis_results['annualized_volatilities'].items():
                summary_data.append([f"{factor} Annualized Volatility", f"{vol:.2f}%"])
        summary_data.append(["", ""])

        # 3. Volatility Analysis Summary
        summary_data.append(["VOLATILITY ANALYSIS", ""])
        if 'summary_stats' in volatility_results:
            stats = volatility_results['summary_stats']
            summary_data.append(["Average Daily Volatility", f"{stats.loc['mean', 'Daily_Volatility']:.4%}"])
            summary_data.append(["Average Annualized Volatility", f"{stats.loc['mean', 'Annualized_Volatility']:.2f}%"])
        summary_data.append(["EWMA Lambda", "0.94"])
        summary_data.append(["", ""])

        # 4. Correlation Analysis Summary
        summary_data.append(["CORRELATION ANALYSIS", ""])
        if 'full_sample_correlation' in correlation_results:
            summary_data.append(["Full Sample Stock-Bond Correlation",
                               f"{correlation_results['full_sample_correlation']:.4f}"])
        if 'summary' in correlation_results.get('regime_analysis', {}):
            regime_summary = correlation_results['regime_analysis']['summary']
            summary_data.append(["Positive Correlation Periods", regime_summary['positive_periods']])
            summary_data.append(["Negative Correlation Periods", regime_summary['negative_periods']])
        summary_data.append(["", ""])

        # 5. Tail Risk Summary
        summary_data.append(["TAIL RISK ANALYSIS", ""])
        if 'var_99' in tail_risk_results:
            var_result = tail_risk_results['var_99']
            es_result = tail_risk_results['es_99']
            summary_data.append(["99% VaR (1-day)", f"{var_result['var']:.4%}"])
            summary_data.append(["99% Expected Shortfall", f"{es_result['es']:.4%}"])
            summary_data.append(["Historical Window", f"{var_result['window_years']} years"])
        summary_data.append(["", ""])

        # 6. Backtest Summary
        summary_data.append(["VaR BACKTEST RESULTS", ""])
        if 'backtest' in backtest_results:
            backtest = backtest_results['backtest']
            stats = backtest_results['statistics']
            summary_data.append(["Total Observations", backtest['total_observations']])
            summary_data.append(["VaR Violations", backtest['total_violations']])
            summary_data.append(["Actual Violation Rate", f"{backtest['violation_rate']:.4%}"])
            summary_data.append(["Expected Violation Rate", f"{backtest['expected_violation_rate']:.4%}"])
            summary_data.append(["Binomial Test p-value", f"{stats['binomial_p_value']:.4f}"])
            summary_data.append(["Test Result", "PASS" if stats['test_passed'] else "FAIL"])
        summary_data.append(["", ""])

        # 7. Stress Test Summary
        summary_data.append(["STRESS TEST ANALYSIS", ""])
        if 'periods' in stress_test_results:
            periods = stress_test_results['periods']
            summary_data.append(["Stress Period", f"{periods['stress_start'].strftime('%Y-%m-%d')} to {periods['stress_end'].strftime('%Y-%m-%d')}"])
            summary_data.append(["Normal Period", f"{periods['normal_start'].strftime('%Y-%m-%d')} to {periods['normal_end'].strftime('%Y-%m-%d')}"])

        if 'stress_max_drawdown' in stress_test_results:
            stress_dd = stress_test_results['stress_max_drawdown']
            normal_dd = stress_test_results['normal_max_drawdown']
            summary_data.append(["Stress Period Max Drawdown", f"{stress_dd['max_drawdown']:.2%}"])
            summary_data.append(["Normal Period Max Drawdown", f"{normal_dd['max_drawdown']:.2%}"])

        summary_data.append(["", ""])
        summary_data.append(["Report Generated", datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
        summary_data.append(["Project", "Financial Risk Management Analysis"])

        # Convert to DataFrame
        summary_df = pd.DataFrame(summary_data, columns=["Metric", "Value"])

        # Write to Excel
        summary_df.to_excel(writer, sheet_name='Summary', index=False)

        # Auto-adjust column widths
        worksheet = writer.sheets['Summary']
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width

        logger.info("Summary sheet added successfully")

    except Exception as e:
        logger.error(f"Error adding summary sheet: {str(e)}")
        raise

def add_factor_analysis_sheet(writer, factor_analysis_results):
    """
    Add factor analysis sheet.

    Args:
        writer (pd.ExcelWriter): Excel writer object
        factor_analysis_results (dict): Factor analysis results
    """
    try:
        logger.info("Adding factor analysis sheet")

        # Create a new workbook if needed
        if writer.sheets is None:
            writer.book = writer.book or pd.ExcelWriter(EXCEL_OUTPUT_FILE, engine='openpyxl').book

        # 1. Correlation Matrix
        if 'correlation_matrix' in factor_analysis_results:
            corr_df = factor_analysis_results['correlation_matrix']
            corr_df.to_excel(writer, sheet_name='Factor_Analysis', startrow=0)

            # Add title
            worksheet = writer.sheets['Factor_Analysis']
            worksheet.cell(row=1, column=1, value="CORRELATION MATRIX")

        # 2. Volatilities (skip a few rows)
        start_row = len(factor_analysis_results.get('correlation_matrix', pd.DataFrame())) + 4
        if 'annualized_volatilities' in factor_analysis_results:
            vol_df = pd.DataFrame({
                'Factor': factor_analysis_results['annualized_volatilities'].index,
                'Annualized_Volatility_%': factor_analysis_results['annualized_volatilities'].values
            })
            worksheet.cell(row=start_row, column=1, value="ANNUALIZED VOLATILITIES")
            vol_df.to_excel(writer, sheet_name='Factor_Analysis',
                          startrow=start_row, index=False)

        # 3. Descriptive Statistics (skip more rows)
        start_row += len(vol_df) + 3 if 'annualized_volatilities' in factor_analysis_results else start_row + 3
        if 'descriptive_stats' in factor_analysis_results:
            stats_df = factor_analysis_results['descriptive_stats']
            worksheet.cell(row=start_row, column=1, value="DESCRIPTIVE STATISTICS")
            stats_df.to_excel(writer, sheet_name='Factor_Analysis',
                            startrow=start_row)

        logger.info("Factor analysis sheet added successfully")

    except Exception as e:
        logger.error(f"Error adding factor analysis sheet: {str(e)}")
        raise

def add_volatility_sheet(writer, volatility_results):
    """
    Add volatility analysis sheet.

    Args:
        writer (pd.ExcelWriter): Excel writer object
        volatility_results (dict): Volatility analysis results
    """
    try:
        logger.info("Adding volatility analysis sheet")

        # Prepare volatility series data
        if 'daily_ewma_vol' in volatility_results and 'annualized_ewma_vol' in volatility_results:
            vol_df = pd.DataFrame({
                'Date': volatility_results['daily_ewma_vol'].index,
                'Daily_EWMA_Volatility': volatility_results['daily_ewma_vol'].values,
                'Annualized_EWMA_Volatility': volatility_results['annualized_ewma_vol'].values
            })

            vol_df.to_excel(writer, sheet_name='Volatility_Trend', index=False)

            # Add high volatility periods if available
            if 'high_vol_periods' in volatility_results and len(volatility_results['high_vol_periods']) > 0:
                start_row = len(vol_df) + 3
                periods_df = volatility_results['high_vol_periods']
                worksheet = writer.sheets['Volatility_Trend']
                worksheet.cell(row=start_row, column=1, value="HIGH VOLATILITY PERIODS")
                periods_df.to_excel(writer, sheet_name='Volatility_Trend',
                                  startrow=start_row + 1, index=False)

        logger.info("Volatility analysis sheet added successfully")

    except Exception as e:
        logger.error(f"Error adding volatility sheet: {str(e)}")
        raise

def add_correlation_sheet(writer, correlation_results):
    """
    Add correlation analysis sheet.

    Args:
        writer (pd.ExcelWriter): Excel writer object
        correlation_results (dict): Correlation analysis results
    """
    try:
        logger.info("Adding correlation analysis sheet")

        # Prepare rolling correlation data
        if 'rolling_correlation' in correlation_results:
            corr_df = pd.DataFrame({
                'Date': correlation_results['rolling_correlation'].index,
                '252_day_Rolling_Correlation': correlation_results['rolling_correlation'].values
            })

            corr_df.to_excel(writer, sheet_name='Correlation_Trend', index=False)

            # Add regime analysis if available
            if 'regime_analysis' in correlation_results:
                start_row = len(corr_df) + 3
                regimes_df = correlation_results['regime_analysis']['regimes']
                worksheet = writer.sheets['Correlation_Trend']
                worksheet.cell(row=start_row, column=1, value="CORRELATION REGIMES")
                regimes_df.to_excel(writer, sheet_name='Correlation_Trend',
                                  startrow=start_row + 1, index=False)

        logger.info("Correlation analysis sheet added successfully")

    except Exception as e:
        logger.error(f"Error adding correlation sheet: {str(e)}")
        raise

def add_tail_risk_sheet(writer, tail_risk_results):
    """
    Add tail risk analysis sheet.

    Args:
        writer (pd.ExcelWriter): Excel writer object
        tail_risk_results (dict): Tail risk results
    """
    try:
        logger.info("Adding tail risk analysis sheet")

        # 1. VaR and ES Results
        if 'var_99' in tail_risk_results and 'es_99' in tail_risk_results:
            var_es_data = [
                ["Metric", "Value", "Confidence Level", "Window"],
                ["99% Value-at-Risk (VaR)", tail_risk_results['var_99']['var'],
                 0.99, f"{tail_risk_results['var_99']['window_years']} years"],
                ["99% Expected Shortfall (ES)", tail_risk_results['es_99']['es'],
                 0.99, f"{tail_risk_results['var_99']['window_years']} years"]
            ]

            var_es_df = pd.DataFrame(var_es_data[1:], columns=var_es_data[0])
            var_es_df.to_excel(writer, sheet_name='Tail_Risk', startrow=0, index=False)

            # 2. Multiple VaR Levels
            start_row = len(var_es_df) + 3
            if 'multiple_var' in tail_risk_results:
                multi_var_df = tail_risk_results['multiple_var']
                worksheet = writer.sheets['Tail_Risk']
                worksheet.cell(row=start_row, column=1, value="MULTIPLE CONFIDENCE LEVELS")
                multi_var_df.to_excel(writer, sheet_name='Tail_Risk',
                                    startrow=start_row + 1, index=False)

            # 3. Tail Statistics
            start_row += len(multi_var_df) + 3 if 'multiple_var' in tail_risk_results else start_row + 3
            if 'tail_stats' in tail_risk_results:
                tail_stats_df = pd.DataFrame([tail_risk_results['tail_stats']])
                worksheet.cell(row=start_row, column=1, value="TAIL STATISTICS")
                tail_stats_df.to_excel(writer, sheet_name='Tail_Risk',
                                     startrow=start_row + 1, index=False)

        logger.info("Tail risk analysis sheet added successfully")

    except Exception as e:
        logger.error(f"Error adding tail risk sheet: {str(e)}")
        raise

def add_backtest_sheet(writer, backtest_results):
    """
    Add VaR backtest sheet.

    Args:
        writer (pd.ExcelWriter): Excel writer object
        backtest_results (dict): Backtest results
    """
    try:
        logger.info("Adding VaR backtest sheet")

        # 1. Backtest Statistics
        if 'backtest' in backtest_results and 'statistics' in backtest_results:
            backtest_data = [
                ["Metric", "Value"],
                ["Total Observations", backtest_results['backtest']['total_observations']],
                ["VaR Violations", backtest_results['backtest']['total_violations']],
                ["Actual Violation Rate", backtest_results['backtest']['violation_rate']],
                ["Expected Violation Rate", backtest_results['backtest']['expected_violation_rate']],
                ["Violation Rate Ratio", backtest_results['backtest']['violation_rate'] /
                 backtest_results['backtest']['expected_violation_rate']],
                ["Binomial Test p-value", backtest_results['statistics']['binomial_p_value']],
                ["Kupiec Test p-value", backtest_results['statistics']['kupiec_p_value']],
                ["95% CI Lower", backtest_results['statistics']['ci_lower']],
                ["95% CI Upper", backtest_results['statistics']['ci_upper']],
                ["Test Result", "PASS" if backtest_results['statistics']['test_passed'] else "FAIL"]
            ]

            backtest_df = pd.DataFrame(backtest_data[1:], columns=backtest_data[0])
            backtest_df.to_excel(writer, sheet_name='VAR_Backtest', startrow=0, index=False)

            # 2. Violation Details
            start_row = len(backtest_df) + 3
            if 'aligned_data' in backtest_results['backtest']:
                violation_df = backtest_results['backtest']['aligned_data'].copy()
                violation_df['Violation'] = backtest_results['backtest']['violations']

                worksheet = writer.sheets['VAR_Backtest']
                worksheet.cell(row=start_row, column=1, value="DETAILED VIOLATION DATA")
                violation_df.to_excel(writer, sheet_name='VAR_Backtest',
                                    startrow=start_row + 1)

            # 3. Clustering Analysis
            start_row += len(violation_df) + 3 if 'aligned_data' in backtest_results['backtest'] else start_row + 3
            if 'clustering' in backtest_results:
                clustering_data = []
                for key, value in backtest_results['clustering'].items():
                    if key != 'violation_dates':
                        clustering_data.append([key.replace('_', ' ').title(), value])

                clustering_df = pd.DataFrame(clustering_data, columns=["Metric", "Value"])
                worksheet.cell(row=start_row, column=1, value="VIOLATION CLUSTERING ANALYSIS")
                clustering_df.to_excel(writer, sheet_name='VAR_Backtest',
                                     startrow=start_row + 1, index=False)

        logger.info("VaR backtest sheet added successfully")

    except Exception as e:
        logger.error(f"Error adding backtest sheet: {str(e)}")
        raise

def add_stress_test_sheet(writer, stress_test_results):
    """
    Add stress test sheet.

    Args:
        writer (pd.ExcelWriter): Excel writer object
        stress_test_results (dict): Stress test results
    """
    try:
        logger.info("Adding stress test sheet")

        # 1. Period Information
        if 'periods' in stress_test_results:
            periods = stress_test_results['periods']
            period_data = [
                ["Period", "Start Date", "End Date", "Observations"],
                ["Stress", periods['stress_start'].strftime('%Y-%m-%d'),
                 periods['stress_end'].strftime('%Y-%m-%d'), len(periods['stress_data'])],
                ["Normal", periods['normal_start'].strftime('%Y-%m-%d'),
                 periods['normal_end'].strftime('%Y-%m-%d'), len(periods['normal_data'])]
            ]

            period_df = pd.DataFrame(period_data[1:], columns=period_data[0])
            period_df.to_excel(writer, sheet_name='Stress_Test', startrow=0, index=False)

            # 2. Max Drawdown Comparison
            start_row = len(period_df) + 3
            if 'stress_max_drawdown' in stress_test_results and 'normal_max_drawdown' in stress_test_results:
                drawdown_data = [
                    ["Metric", "Stress Period", "Normal Period", "Ratio (Stress/Normal)"],
                    ["Max Drawdown", stress_test_results['stress_max_drawdown']['max_drawdown'],
                     stress_test_results['normal_max_drawdown']['max_drawdown'],
                     stress_test_results['stress_max_drawdown']['max_drawdown'] /
                     stress_test_results['normal_max_drawdown']['max_drawdown']],
                    ["Drawdown Date", stress_test_results['stress_max_drawdown']['max_drawdown_date'],
                     stress_test_results['normal_max_drawdown']['max_drawdown_date'], ""]
                ]

                drawdown_df = pd.DataFrame(drawdown_data[1:], columns=drawdown_data[0])
                worksheet = writer.sheets['Stress_Test']
                worksheet.cell(row=start_row, column=1, value="MAX DRAWDOWN COMPARISON")
                drawdown_df.to_excel(writer, sheet_name='Stress_Test',
                                   startrow=start_row + 1, index=False)

            # 3. Key Metric Comparison
            start_row += len(drawdown_df) + 3 if 'stress_max_drawdown' in stress_test_results else start_row + 3
            if 'comparison' in stress_test_results:
                # Extract key comparison metrics
                comparison_metrics = []
                for key, value in stress_test_results['comparison'].items():
                    if 'ratio' in key and not isinstance(value, pd.DataFrame):
                        factor = key.split('_')[0]
                        metric = '_'.join(key.split('_')[1:-1])
                        stress_value = stress_test_results['comparison'].get(f'{factor}_{metric}_stress', np.nan)
                        normal_value = stress_test_results['comparison'].get(f'{factor}_{metric}_normal', np.nan)

                        comparison_metrics.append([
                            f"{factor} {metric.replace('_', ' ')}",
                            stress_value, normal_value, value
                        ])

                if comparison_metrics:
                    comparison_df = pd.DataFrame(comparison_metrics,
                                               columns=["Metric", "Stress", "Normal", "Stress/Normal Ratio"])
                    worksheet.cell(row=start_row, column=1, value="KEY METRIC COMPARISON")
                    comparison_df.to_excel(writer, sheet_name='Stress_Test',
                                         startrow=start_row + 1, index=False)

        logger.info("Stress test sheet added successfully")

    except Exception as e:
        logger.error(f"Error adding stress test sheet: {str(e)}")
        raise

def format_excel_workbook(writer):
    """
    Apply formatting to Excel workbook.

    Args:
        writer (pd.ExcelWriter): Excel writer object
    """
    try:
        logger.info("Formatting Excel workbook")

        from openpyxl.styles import Font, Alignment, Border, Side, PatternFill

        # Define styles
        header_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
        # Remove '#' from color hex for openpyxl compatibility
        primary_color = COLOR_PRIMARY.lstrip('#')
        header_fill = PatternFill(start_color=primary_color,
                                 end_color=primary_color,
                                 fill_type='solid')
        alignment = Alignment(horizontal='center', vertical='center')
        thin_border = Border(left=Side(style='thin'),
                            right=Side(style='thin'),
                            top=Side(style='thin'),
                            bottom=Side(style='thin'))

        # Apply formatting to each sheet
        for sheet_name in writer.sheets:
            worksheet = writer.sheets[sheet_name]

            # Format headers
            for row in worksheet.iter_rows(min_row=1, max_row=1):
                for cell in row:
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = alignment
                    cell.border = thin_border

            # Format data cells
            for row in worksheet.iter_rows(min_row=2, max_row=worksheet.max_row):
                for cell in row:
                    cell.alignment = Alignment(horizontal='left', vertical='center')
                    cell.border = thin_border

            # Auto-adjust column widths
            for column in worksheet.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = min(max_length + 2, 50)
                worksheet.column_dimensions[column_letter].width = adjusted_width

        logger.info("Excel workbook formatted successfully")

    except Exception as e:
        logger.error(f"Error formatting Excel workbook: {str(e)}")
        raise

def export_all_results(factor_data, factor_analysis_results,
                      volatility_results, correlation_results,
                      tail_risk_results, backtest_results,
                      stress_test_results):
    """
    Export all analysis results to Excel.

    Args:
        factor_data (pd.DataFrame): Factor returns data
        factor_analysis_results (dict): Factor analysis results
        volatility_results (dict): Volatility analysis results
        correlation_results (dict): Correlation analysis results
        tail_risk_results (dict): Tail risk results
        backtest_results (dict): Backtest results
        stress_test_results (dict): Stress test results

    Returns:
        str: Path to saved Excel file
    """
    try:
        logger.info("Exporting all results to Excel")

        # Create Excel workbook
        writer = create_excel_workbook()

        # Add all sheets
        add_summary_sheet(writer, factor_data, factor_analysis_results,
                         volatility_results, correlation_results,
                         tail_risk_results, backtest_results,
                         stress_test_results)

        add_factor_analysis_sheet(writer, factor_analysis_results)
        add_volatility_sheet(writer, volatility_results)
        add_correlation_sheet(writer, correlation_results)
        add_tail_risk_sheet(writer, tail_risk_results)
        add_backtest_sheet(writer, backtest_results)
        add_stress_test_sheet(writer, stress_test_results)

        # Apply formatting
        format_excel_workbook(writer)

        # Save and close workbook
        writer.close()

        logger.info(f"All results exported to {EXCEL_OUTPUT_FILE}")
        return EXCEL_OUTPUT_FILE

    except Exception as e:
        logger.error(f"Error exporting results to Excel: {str(e)}")
        raise

if __name__ == "__main__":
    # Test the Excel export module
    import logging
    logging.basicConfig(level=logging.INFO)

    print("Testing Excel export module...")

    # Create sample data for testing
    dates = pd.date_range('2023-01-01', periods=100, freq='B')
    sample_factor_data = pd.DataFrame({
        'SP500': np.random.randn(100) * 0.01,
        'UST_10Y': np.random.randn(100) * 0.005
    }, index=dates)

    # Create sample results
    sample_factor_results = {
        'correlation_matrix': pd.DataFrame({
            'SP500': [1.0, 0.3],
            'UST_10Y': [0.3, 1.0]
        }, index=['SP500', 'UST_10Y']),
        'annualized_volatilities': pd.Series({
            'SP500': 15.5,
            'UST_10Y': 8.2
        }),
        'descriptive_stats': pd.DataFrame({
            'SP500': [0.0001, 0.01, -0.05, 0.06],
            'UST_10Y': [0.00005, 0.005, -0.03, 0.04]
        }, index=['mean', 'std', 'min', 'max'])
    }

    sample_volatility_results = {
        'daily_ewma_vol': pd.Series(np.random.rand(100) * 0.02, index=dates),
        'annualized_ewma_vol': pd.Series(np.random.rand(100) * 0.32, index=dates),
        'high_vol_periods': pd.DataFrame({
            'start_date': [dates[10], dates[50]],
            'end_date': [dates[20], dates[60]],
            'duration_days': [10, 10],
            'avg_volatility': [0.03, 0.035]
        })
    }

    sample_correlation_results = {
        'rolling_correlation': pd.Series(np.random.randn(100) * 0.5 + 0.3, index=dates),
        'regime_analysis': {
            'regimes': pd.DataFrame({
                'regime': ['positive', 'negative'],
                'start_date': [dates[0], dates[50]],
                'end_date': [dates[49], dates[99]],
                'duration_days': [50, 50]
            }),
            'summary': {
                'positive_periods': 1,
                'negative_periods': 1
            }
        }
    }

    sample_tail_risk_results = {
        'var_99': {
            'var': 0.0321,
            'window_years': 2
        },
        'es_99': {
            'es': 0.0456
        },
        'multiple_var': pd.DataFrame({
            'confidence_level': [0.95, 0.99],
            'var': [0.0234, 0.0321],
            'expected_shortfall': [0.0321, 0.0456]
        }),
        'tail_stats': {
            'skewness': -0.5,
            'kurtosis': 4.2
        }
    }

    sample_backtest_results = {
        'backtest': {
            'total_observations': 504,
            'total_violations': 7,
            'violation_rate': 0.0139,
            'expected_violation_rate': 0.01,
            'aligned_data': pd.DataFrame({
                'returns': np.random.randn(100) * 0.01,
                'var': np.random.rand(100) * 0.03
            }, index=dates[:100])
        },
        'statistics': {
            'binomial_p_value': 0.1234,
            'test_passed': True,
            'ci_lower': 0.0056,
            'ci_upper': 0.0289
        }
    }

    sample_stress_test_results = {
        'periods': {
            'stress_data': sample_factor_data.iloc[:20],
            'normal_data': sample_factor_data.iloc[20:40],
            'stress_start': dates[0],
            'stress_end': dates[19],
            'normal_start': dates[20],
            'normal_end': dates[39]
        },
        'stress_max_drawdown': {
            'max_drawdown': -0.152,
            'max_drawdown_date': dates[15]
        },
        'normal_max_drawdown': {
            'max_drawdown': -0.045,
            'max_drawdown_date': dates[25]
        }
    }

    # Test export function
    try:
        output_file = export_all_results(
            sample_factor_data, sample_factor_results,
            sample_volatility_results, sample_correlation_results,
            sample_tail_risk_results, sample_backtest_results,
            sample_stress_test_results
        )
        print(f"Test export completed successfully: {output_file}")
    except Exception as e:
        print(f"Test export failed: {str(e)}")