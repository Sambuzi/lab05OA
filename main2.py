from matplotlib import pyplot as plt
import pmdarima as pm  # pip install pmdarima
import pandas as pd
import numpy as np


def main():
    # read M3 monthly CSV (semicolon separator, comma decimal)
    df = pd.read_csv(
        'M3C_monthly.CSV', sep=';', decimal=',', engine='python', on_bad_lines='skip', encoding='latin1'
    )

    # pick the same series as main.py: row 490, columns from 6 onwards
    rawdata = df.iloc[490, 6:].values.astype(float)
    ds = pd.Series(rawdata)
    # ensure integer index
    ds.index = pd.RangeIndex(start=0, stop=len(ds))

    # split train/test: last 12 observations for test
    train_vals = ds.values[:-12]
    test_vals = ds.values[-12:]

    # monthly seasonality, fit only on train
    model = pm.auto_arima(
        train_vals,
        start_p=1,
        start_q=1,
        test='adf',
        max_p=3,
        max_q=3,
        m=12,
        start_P=0,
        seasonal=True,
        d=None,
        D=1,
        trace=True,
        error_action='ignore',
        suppress_warnings=True,
        stepwise=True,
    )  # stepwise=False full grid

    print(model.summary())
    morder = model.order  # p,d,q
    mseasorder = model.seasonal_order  # P,D,Q,m

    # model returned by auto_arima is already fitted on train_vals
    fitted = model

    # in-sample predictions on train (numpy array)
    ypred = fitted.predict_in_sample()

    # Forecast with confidence intervals for the length of test
    n_periods = len(test_vals)
    fitted_vals, confint = fitted.predict(n_periods=n_periods, return_conf_int=True)

    # construct index for forecast period relative to train length
    tindex = np.arange(len(train_vals), len(train_vals) + n_periods)

    # series, for plotting (with indices)
    fitted_series = pd.Series(fitted_vals, index=tindex)
    lower_series = pd.Series(confint[:, 0], index=tindex)
    upper_series = pd.Series(confint[:, 1], index=tindex)

    # Plot train, in-sample fit, forecast and test
    plt.figure()
    plt.plot(np.arange(len(train_vals)), train_vals, label='train')
    plt.plot(np.arange(len(ypred)), ypred, label='in-sample')
    plt.plot(tindex, fitted_vals, color='darkgreen', marker='o', label='forecast')
    plt.fill_between(tindex, lower_series, upper_series, color='k', alpha=.15)
    plt.plot(tindex, test_vals, color='red', marker='x', label='test')

    # print numeric forecasts
    print('Forecast values:', fitted_vals)

    plt.title('ARIMA forecast (train/test)')
    plt.xlabel('time')
    plt.ylabel('sales')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main()