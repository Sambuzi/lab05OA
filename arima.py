import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pandas.errors import ParserError
from statsmodels.tsa.arima.model import ARIMA
if __name__ == "__main__":

    try:  #come separatore uso il punto e virgola, come decimale la virgola, e se ci sono errori di parsing avviso e riprovo con skip
        df = pd.read_csv(
            "M3C_monthly.CSV",
            sep=';',
            decimal=',',
            engine='python',
            on_bad_lines='warn',
            encoding='utf-8'
        )
    except ParserError as e:
        print("ParserError reading CSV, retrying with skip on bad lines:", e)
        df = pd.read_csv(
            "M3C_monthly.CSV",
            sep=';',
            decimal=',',
            engine='python',
            on_bad_lines='skip',
            encoding='latin1'
        )
    rawdata = df.iloc[490,6:].values.astype(float)
    train,test = rawdata[:-12], rawdata[-12:]
    logdata = pd.Series(np.log(train)) # log transform as Series
    logdiff = logdata.diff() # logdiff transform
    # forecast, you can do better
    fore = model = ARIMA(logdiff, order=(1,1,1)).fit().forecast(steps=12) # ARIMA(1,1,0) forecast for 12 steps

    
    # Postprocessing, reconstruction (here very pythonic, otherwise plain loops)
    logdiff.iloc[0] = logdata.iloc[0] # set first series entry
    reclogdata = pd.concat([logdiff,fore]).cumsum()
    recdata = np.exp(reclogdata)
    plt.plot(rawdata[:-12], label
    ="train",linewidth=5)
    plt.plot(recdata[:-12],label
    ="prediction")
    plt.plot(range(len(rawdata)-12,len(rawdata)),recdata[-12:],label
    ="forecast")
    plt.plot(range(len(rawdata)-12,len(rawdata)),rawdata[-12:], label
    ="test")
    plt.title("M3 series"),plt.xlabel("time"),plt.ylabel("value"),plt.ylim(0,10000)
    plt.legend()
    plt.show()