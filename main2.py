from matplotlib import pyplot as plt
import pmdarima as pm  # pip install pmdarima
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.forecasting.theta import ThetaModel
from dm_test import dm_test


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

    # calcolo RMSE tra test e forecast
    def rmse(y_true, y_pred):
        y_true = np.array(y_true, dtype=float)
        y_pred = np.array(y_pred, dtype=float)
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    rmse_val = rmse(test_vals, fitted_vals)
    print(f'RMSE on test set: {rmse_val:.4f}')

    def mse(y_true, y_pred):
        y_true = np.array(y_true, dtype=float)
        y_pred = np.array(y_pred, dtype=float)
        return np.mean((y_true - y_pred) ** 2)
    print(f'MSE on test set: {mse(test_vals, fitted_vals):.4f}')

    # --- HWES (Holt-Winters Exponential Smoothing) model ---
    try:
        hw_model = ExponentialSmoothing(
            train_vals,
            seasonal_periods=12,
            trend='add',
            seasonal='mul',
            initialization_method='estimated',
        )
        hw_fit = hw_model.fit()

        # Forecast
        hw_forecast = hw_fit.forecast(steps=n_periods)

        # approximate prediction intervals using residual std (normal approx)
        resid = hw_fit.resid
        resid_std = np.std(resid[~np.isnan(resid)]) if len(resid) > 0 else 0.0
        z = 1.96
        hw_lower = hw_forecast - z * resid_std
        hw_upper = hw_forecast + z * resid_std

        # compute RMSE for HWES
        hw_rmse = rmse(test_vals, hw_forecast)
        print('HWES forecast values:', np.array(hw_forecast))
        print(f'HWES RMSE on test set: {hw_rmse:.4f}')

        # plot HWES forecast and intervals
        plt.plot(tindex, hw_forecast, color='orange', marker='s', label='HWES forecast')
        plt.fill_between(tindex, hw_lower, hw_upper, color='orange', alpha=0.12)
    except Exception as e:
        print('HWES model failed:', e)

    try : 
        model_theta = ThetaModel(train_vals, period=12)
        theta_fit = model_theta.fit()
        theta_forecast = theta_fit.forecast(steps=n_periods)
        theta_rmse = rmse(test_vals, theta_forecast)
        print('Theta forecast values:', np.array(theta_forecast))
        print(f'Theta RMSE on test set: {theta_rmse:.4f}')
        plt.plot(tindex, theta_forecast, color='purple', marker='D', label='Theta forecast')
        plt.fill_between(tindex, theta_forecast - z * resid_std, theta_forecast + z * resid_std, color='purple', alpha=0.12)

    except Exception as e:
        print('Theta model failed:', e)

    try:
        # use dm_test to compare HWES vs Theta
        rt = dm_test(test_vals, hw_forecast, theta_forecast, h=1, crit='MSE')
        print(f'DM test (HWES vs Theta): DM={rt.DM:.4f}, p-value={rt.p_value:.4f}')
    except Exception as e:
        print('dm_test (HWES vs Theta) failed:', e)
    


    plt.title('ARIMA forecast (train/test)')
    plt.xlabel('time')
    plt.ylabel('sales')
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main()