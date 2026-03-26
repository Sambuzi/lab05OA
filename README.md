# lab05OA
## Panoramica
Questa cartella contiene script e il dataset M3C mensile usati per esperimenti rapidi su serie temporali (previsioni ARIMA, SARIMA, Theta, HWES).

## Contenuto e descrizione dei file
- `M3C_monthly.CSV` — file CSV delle serie mensili M3C (separatore `;`, decimale `,`). Contiene molte serie; gli script ne estraggono singole serie per le demo.
- `FilRouge.csv` — dataset di esempio usato in script precedenti.
- `arima.py` — semplice demo che legge la serie M3C, applica una trasformazione logaritmica e un modello ARIMA per ottenere previsioni e grafici (visualizzazione di train/prediction/forecast/test).
- `dm_test.py` — implementazione della Diebold-Mariano test (confronto di accuratezza predittiva fra due serie di previsioni).
- `sarima.py` — demo che adatta un modello SARIMAX (SARIMA) alla serie selezionata, stampa il forecast e salva `sarima_forecast.csv`.
- `theta_HWES.py` — script che confronta `pmdarima` (auto_arima), il modello Theta e Holt-Winters (HWES), produce forecast, intervalli approssimati e metriche di errore.
- `sarima_forecast.csv` — file di output con il forecast SARIMA generato da `sarima.py`.

## Requisiti
- Python 3.8+ consigliato
- Pacchetti richiesti:
  - pandas
  - numpy
  - matplotlib
  - statsmodels
  - pmdarima (opzionale, usato in `theta_HWES.py`)
  - scipy (usato da `dm_test.py`)

## Installazione (esempio):

```bash
python -m pip install pandas numpy matplotlib statsmodels pmdarima scipy
```

## Esecuzione
- Eseguire `arima.py`:

```bash
python arima.py
```

- Eseguire `sarima.py` (genera `sarima_forecast.csv`):

```bash
python sarima.py
```

- Eseguire `theta_HWES.py` (richiede `pmdarima`):

```bash
python theta_HWES.py
```

## Note
- `dm_test.py` è una utility per confrontare due serie di previsioni (Diebold-Mariano test) ed è utilizzata da `theta_HWES.py`.
 - Alcuni script assumono che la serie di interesse sia nella riga 491 (indice 490) e nelle colonne a partire dalla colonna 7 del CSV, come convenzione per le demo.
