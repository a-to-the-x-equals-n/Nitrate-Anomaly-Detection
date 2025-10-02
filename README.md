
# Nitrate Anomaly Detection <!-- omit in toc -->

This repo is for a data mining assignment on anomaly detection. The goal was to detect spikes in nitrate concentration using nothing more than a sliding window and percentile thresholds. No machine learning, no training, just math... and _patience_.  

## Table of Contents <!-- omit in toc -->
- [Method](#method)
- [Results](#results)
- [Figure](#figure)
- [Run](#run)

### Rationale
Lower __W__ and __q__ crank up anomaly detection—sharp but noisy. Higher __W__ and __q__ push normal accuracy through the roof—calm but blind to short spikes. The brute forced grid revealed the obvious tradeoffs.  

__W = 80__ and __q = 93.0__ is seemingly the sturdiest middle ground where neither metric decays as one surges.  
These settings cleared both accuracy thresholds comfortably: 
- __anomaly__ = 85.11%
- __normal__ = 90.36%

If you want it hungrier, drop __W__ and __q__. If you want it quieter, raise them.

## Method
Pick a window size `W`.  
For each window, calculate the q-th percentile with `numpy.percentile(..., method = 'linear')`.  
Only the newest point in the window is judged:
- if value > threshold → anomaly  
- else → normal  

Slide forward by one, repeat until the end.    
This is strictly one-sided (upper tail). The dataset was already clean, so NaNs weren’t an issue.  

## Results
Final run metrics:

- __True Positives (TP)__: 120
- __False Positives (FP)__: 2,955
- __True Negatives (TN)__: 27,694
- __False Negatives (FN)__: 21

Accuracies:

- __Anomaly accuracy (TP / (TP + FN))__: 85.11%  
- __Normal accuracy (TN / (TN + FP))__: 90.36%  

Both exceed the required targets (≥ 75% anomaly accuracy, ≥ 80% normal accuracy).

## Figure
Line plot of nitrate vs time, with anomalies marked (red X):  

![alt text](data/plot.png)

## Run
1. Clone the repo.  
2. Install dependencies from `requirements.txt`:  
```bash
pip install -r requirements.txt
```  
3. Place the CSV in the `data/` folder.  
4. Use the Jupyter notebook or run the `.py` script to:  
   - Load the CSV  
   - Generate predictions with `predict()`  
   - Evaluate metrics with `metrics()`  
   - Visualize with `plot()`  

```py
p_labels = predict(NO3N, W = ..., q = ...)
TP, FP, TN, FN, Pa, Na = metrics(p_labels, LABELS, W = ..., q = ...)
plot(NO3N, p_labels, series = TIME, W = ..., q = ...)
```
