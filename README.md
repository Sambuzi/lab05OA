# lab05OA
## Panoramica
Questa cartella contiene script e il dataset M3 mensile usati per esperimenti rapidi su serie temporali (previsioni ARIMA).

## File Principali
Contenuto della cartella
- `M3C_monthly.CSV` — file CSV delle serie mensili M3 (separatore `;`, decimale `,`). Contiene molte serie; gli script ne estraggono una per le demo.
- `FilRouge.csv` — dataset di esempio usato in script precedenti.
- `main.py` — demo semplice che:
  - legge `M3C_monthly.CSV` con `sep=';'` e `decimal=','` (in caso di errori di parsing prova una lettura più permissiva),
  - estrae la serie in `df.iloc[490, 6:]` (la stessa scelta usata negli altri script),
  - divide la serie in `train` e `test` (ultimi 12 valori come test),
  - applica ARIMA(1,1,2) sulla serie di training trasformata con il log (usando `statsmodels`),
  - ricostruisce le previsioni nella scala originale e mostra un grafico con `train`, `prediction`, `forecast` e `test`.

- `main2.py` — workflow più avanzato che utilizza `pmdarima.auto_arima`:
  - legge `M3C_monthly.CSV` e seleziona la stessa serie (`df.iloc[490,6:]`),
  - divide in `train` e `test` (ultimi 12 valori per il test),
  - esegue `auto_arima` su `train` con stagionalità mensile (`m=12`) per selezionare un modello,
  - ottiene previsioni in-sample e forecast di 12 passi con intervalli diconfidenza,
  - disegna `train`, `in-sample`, `forecast` (con banda di confidenza) e `test`, e stampa i valori numerici delle previsioni.

## Requisiti
- Python 3.8+ consigliato
- Pacchetti richiesti:
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `statsmodels` (usato da `main.py`)
  - `pmdarima` (usato da `main2.py`)

## Installazione (esempio):

```bash
python -m pip install pandas numpy matplotlib statsmodels pmdarima
```

## Esecuzione
- Eseguire `main.py` (usa `statsmodels` ARIMA):

```bash
python main.py
```

- Eseguire `main2.py` (auto ARIMA + intervalli di confidenza; richiede `pmdarima`):

```bash
python main2.py
```
