# Measures

For residual e = actual minus median, MAE averages absolute residuals, RMSE is root mean squared residual, bias averages e and WAPE divides total absolute residual by total demand. Pinball averages max(qe,(q−1)e) using each quantile's own residual. Coverage80 counts targets in [q10,q90]. Interval score adds ten times distance outside the interval to its width.

Shortage rate is the fraction of minutes where demand exceeds ready capacity. Unmet is total excess demand divided by total demand. Pod-minutes include pending pods. Utilization divides served work by total ready throughput. Excess is idle ready capacity in pod equivalents summed over time. Switches count target changes. Movement sums absolute replica changes.
