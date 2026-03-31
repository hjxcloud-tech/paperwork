import numpy as np
import pandas as pd
from scipy.stats import gennorm, binomtest
from arch import arch_model
import warnings
warnings.filterwarnings('ignore')

# ===================== PARAMETERS =====================
CONFIDENCE_LEVEL = 0.99
ALPHA = 1 - CONFIDENCE_LEVEL
WINDOW_SIZE = 504  # 2 years = 252 trading days/year
EXCEL_FILE = "Personal_Project_Data.xlsx"
SHEET_NAME = "Daily"

# ===================== DATA PREPARATION =====================
df = pd.read_excel(EXCEL_FILE, sheet_name=SHEET_NAME, index_col="Date", parse_dates=True)
sp500 = df["SP500_Price_Index"].dropna()
returns = np.log(sp500 / sp500.shift(1)).dropna() * 100  # Log returns (scaled for GARCH)
returns = returns.dropna()

# ===================== ROLLING 2-YEAR WINDOW VaR/ES FORECAST =====================
pred_var = []  # Out-of-sample 99% VaR
pred_es = []   # Out-of-sample 99% ES
real_returns = []  # Actual returns for backtest

# Rolling loop: fit model on past 2 years, predict next day
for i in range(WINDOW_SIZE, len(returns)):
    # Rolling training data (past 2 years)
    train_ret = returns.iloc[i-WINDOW_SIZE:i]
    test_ret = returns.iloc[i]
    
    # Fit GARCH(1,1)-GED model
    try:
        model = arch_model(train_ret, vol="GARCH", p=1, q=1, dist="ged")
        res = model.fit(disp="off")
        ged_shape = res.params.iloc[-1]
        
        # Predict next-day volatility
        forecast = res.forecast(horizon=1)
        pred_vol = np.sqrt(forecast.variance.iloc[-1, 0]) / 100
        
        # Calculate VaR & ES
        var_q = gennorm.ppf(ALPHA, ged_shape)
        es_q = gennorm.expect(lambda x: x, args=(ged_shape,), lb=-np.inf, ub=var_q) / ALPHA
        
        pred_var.append(var_q * pred_vol)
        pred_es.append(es_q * pred_vol)
        real_returns.append(test_ret / 100)
    except:
        continue

# Convert to arrays
pred_var = np.array(pred_var)
pred_es = np.array(pred_es)
real_returns = np.array(real_returns)

# ===================== TAIL RISK METRICS =====================
avg_var = np.abs(np.mean(pred_var)) * 100
avg_es = np.abs(np.mean(pred_es)) * 100

# ===================== ROLLING WINDOW BACKTEST =====================
violations = real_returns < pred_var
total_obs = len(real_returns)
n_violations = int(np.sum(violations))
actual_rate = (n_violations / total_obs) * 100
expected_rate = ALPHA * 100

# Binomial Test (SciPy compatible)
bt_result = binomtest(n_violations, total_obs, ALPHA, alternative='two-sided')
p_value = bt_result.pvalue
test_result = "FAIL" if p_value < 0.05 else "PASS"

# ===================== OFFICIAL OUTPUT (EXACT FORMAT) =====================
print("TAIL RISK ANALYSIS")
print(f"99% VaR (1-day)\t\t{avg_var:.4f}%")
print(f"99% Expected Shortfall\t{avg_es:.4f}%")
print(f"Historical Window\tRolling 2 years")
print("\nVaR BACKTEST RESULTS")
print(f"Total Observations\t{total_obs}")
print(f"VaR Violations\t\t{n_violations}")
print(f"Actual Violation Rate\t{actual_rate:.4f}%")
print(f"Expected Violation Rate\t{expected_rate:.4f}%")
print(f"Binomial Test p-value\t{p_value:.4f}")
print(f"Test Result\t\t{test_result}")