import numpy as np
import matplotlib.pyplot as plt

_NORMAL_TARGET = .80
_ANOMALY_TARGET = .75

GR = '\033[92m'
RD = '\033[91m'
CY = '\033[96m'
YW = '\033[93m'
MG = '\033[95m'
BU_L = '\033[34m'
_X = '\033[0m'

NORMAL_STR = f'{CY}normal{_X}'
ANOMALY_STR = f'{YW}anomaly{_X}'

def _test():
    ''' quick smoke test to confirm my notebook can find util.py'''
    print(f'{GR}[ok]{_X}')

def predict(x: np.array, /, *, W: int, q: int) -> np.array:
    '''
    Sliding-window anomaly detector.
        - fixed window of size W
        - computes the q-th percentile within each window
        - newest point in window is labeled anomaly if > q

    Parameters:
    -----------
    x : np.array
        Input time series.
    W : int
        Window size.
    q : int
        Percentile to use as the threshold.

    Returns:
    --------
    np.array
        Binary array of same length as input where 1 = predicted anomaly, 0 = predicted normal.
    '''
    n = len(x)
    predictions = np.zeros(n, dtype = np.int32)
    
    for i in range(n - W + 1):
        window = x[i : i + W]

        T = np.percentile(a = window, q = q, method = 'linear')
        new_i = i + W - 1

        predictions[new_i] = 1 if x[new_i] > T else 0

    return predictions


def metrics(predictions: np.array, truth: np.array, /, *, W: int, q: int) -> tuple[float, float, float, float, float, float]:
    '''
    Compute classification metrics for anomaly detection. 
    Prints formatted benchmark results against target thresholds.

    Parameters:
    -----------
    predictions : np.array
        Binary prediction labels (1 = anomaly, 0 = normal).
    truth : np.array
        Binary ground truth labels (1 = anomaly, 0 = normal).
    W : int
        Window size used in detection (for logging only).
    q : int
        Percentile used in detection (for logging only).

    Returns:
    --------
    tuple
        (TP, FP, TN, FN, anomaly_accuracy, normal_accuracy)
    '''
    TP = np.sum((predictions == 1) & (truth == 1))    # predicted anomaly & actually anomaly
    FP = np.sum((predictions == 1) & (truth == 0))    # predicted anomaly & actually normal
    TN = np.sum((predictions == 0) & (truth == 0))    # predicted normal & actually normal
    FN = np.sum((predictions == 0) & (truth == 1))    # predicted normal & actually anomaly

    P = TP + FN     # total anomalies
    N = FP + TN     # total normals

    Pa = TP / P     # true positives / true positives + false negatives
    Na = TN / N     # true negative / false positive + true negative

    print(f'-PARAMS-\n  {BU_L}W{_X} = {W}\n  {MG}q{_X} = {q}')
    print(f'\n-TOTALS-\n  [{ANOMALY_STR}]: {P}\n  [{NORMAL_STR}]: {N}')
    print(f'\n-ACCURACY-\n  [{ANOMALY_STR}]: {Pa:.4f}\n  [{NORMAL_STR}]: {Na:.4f}')
    print(f'\n-COUNTS-\n  {BU_L}TP{_X} = {TP}, {BU_L}FP{_X} = {FP}, {BU_L}TN{_X} = {TN}, {BU_L}FN{_X} = {FN}')

    print(f'\n-BENCHMARKS-')
    if Pa >= _ANOMALY_TARGET:
        print(f'  {GR}[ok]{_X}: {ANOMALY_STR} {Pa:.2%} {GR}>={_X} {_ANOMALY_TARGET:.0%}')
    else:
        print(f'  {RD}[fail]{_X}: {ANOMALY_STR} {Pa:.2%} {RD}<{_X} {_ANOMALY_TARGET:.0%}')
    
    if Na >= _NORMAL_TARGET:
        print(f'  {GR}[ok]{_X}: {NORMAL_STR} {Na:.2%} {GR}>={_X} {_NORMAL_TARGET:.0%}')
    else:
        print(f'  {RD}[fail]{_X}: {NORMAL_STR} {Na:.2%} {RD}<{_X} {_NORMAL_TARGET:.0%}')

    return TP, FP, TN, FN, Pa, Na


def plot(a: np.array, predictions: np.array, /, *, series: np.array, W: int, q: float, x: int = 12, y: int = 6) -> None:
    '''
    Creates a line plot of the nitrate values over time and
    overlays predicted anomalies as red 'x' markers.

    Parameters:
    -----------
    a : np.array
        Nitrate values
    predictions : np.array
        Binary prediction labels (1 = anomaly, 0 = normal)
    series : np.array
        X-axis values (e.g., dates or time indices)
    W : int
        Window size used in detection (for title only)
    q : float
        Percentile used in detection (for title only)
    x : int, optional
        Plot width in inches (default = 12)
    y : int, optional
        Plot height in inches (default = 6)
    '''
    plt.figure(figsize = (x, y))
    plt.plot(series, a, label = 'Nitrate', alpha = 0.7)
    plt.scatter(series[predictions == 1], a[predictions == 1], color = 'red', marker = 'x', label = 'Predicted Anomaly')
    plt.legend()
    plt.xlabel('Date')
    plt.ylabel('Nitrate')
    plt.title(f'Nitrate series with detected anomalies (W = {W}, q = {q})')
    plt.show()


__all__ = ['plot', 'metrics', 'predict']