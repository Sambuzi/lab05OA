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

logdata = pd.Series(np.log(train)).reset_index(drop=True)




series = pd.Series(train).reset_index(drop=True)

# fit SARIMA directly on original series (no log)
res = SARIMAX(series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, method='powell', maxiter=500)

fitted = res.predict(start=0, end=len(series) - 1)
fore = res.forecast(steps=12)

print('SARIMA forecast for test period:')
print(fore)

# build full reconstructed series (train fitted + forecast) aligned to raw
rec_full = np.empty(len(raw))
rec_full[:] = np.nan
rec_full[:len(fitted)] = fitted.values
rec_full[len(fitted):len(fitted) + len(fore)] = fore

pd.DataFrame({'forecast': rec_full[-12:], 'test': test}).to_csv('sarima_forecast.csv', index=False)

plt.plot(raw[:-12], label='train', linewidth=3)
plt.plot(rec_full[:len(fitted)], '--', label='prediction')
plt.plot(range(len(raw) - 12, len(raw)), rec_full[-12:], 'x-', label='forecast')
plt.plot(range(len(raw) - 12, len(raw)), raw[-12:], 'o-', label='test')
plt.title('SARIMA'); plt.legend(); plt.show()
