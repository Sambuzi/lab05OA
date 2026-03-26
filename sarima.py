import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pandas.errors import ParserError
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# follow arima.py style: log -> diff -> model on diff -> cumsum -> exp
warnings.filterwarnings('ignore', category=ConvergenceWarning)
try:
    df = pd.read_csv('M3C_monthly.CSV', sep=';', decimal=',', engine='python', on_bad_lines='warn', encoding='utf-8')
except ParserError:
    df = pd.read_csv('M3C_monthly.CSV', sep=';', decimal=',', engine='python', on_bad_lines='skip', encoding='latin1')

raw = df.iloc[490, 6:].values.astype(float)
train, test = raw[:-12], raw[-12:]

logdata = pd.Series(np.log(train))
logdiff = logdata.diff()

# fit SARIMA on differenced log (dropna for fitting)
model = SARIMAX(logdiff.dropna(), order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                enforce_stationarity=False, enforce_invertibility=False)
res = model.fit(disp=False, method='powell', maxiter=500)
fore = res.forecast(steps=12)

logdiff.iloc[0] = logdata.iloc[0]
reclog = pd.concat([logdiff, pd.Series(fore, index=range(len(logdiff), len(logdiff) + len(fore)))])
reclog = reclog.cumsum()
rec = np.exp(reclog)

#stampa i sarima forecast
print("SARIMA forecast for test period:")
print(rec[-12:].values)

plt.plot(raw[:-12], label='train', linewidth=3)
plt.plot(rec[:-12], label='prediction')
plt.plot(range(len(raw) - 12, len(raw)), rec[-12:], label='forecast')
plt.plot(range(len(raw) - 12, len(raw)), raw[-12:], label='test')
plt.title('SARIMA'); plt.legend(); plt.show()
