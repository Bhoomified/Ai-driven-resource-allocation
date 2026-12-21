# Historical results

|Policy|Shortage minutes (%)|Mean allocated pod-minutes|
|---|---:|---:|
|Reactive|5.371|23,811|
|Upper|3.861|21,446|
|Readiness|2.092|23,018|
|Budget|1.636|23,302|
|HPA proxy|1.110|27,018|
|Static|0.839|34,536|
|Q|0.762|27,166|
|SafeQ|0.150|28,562|

Readiness minus Reactive averaged −3.28 percentage points with an application bootstrap interval from −12.33 to +2.55 points. The resource difference was −794 pod-minutes with an interval from −3,542 to +2,738. Both span zero. SafeQ reduced mean shortage by 1.94 points against Readiness while adding 5,545 pod-minutes. Readiness shortage rose to 3.80% with slow startup and 6.91% under synthetic shift.

![Base policy comparison](../../results/phase3/shortage.png)

Across five applications mean ten-minute WAPE was 9.83% for LightGBM, 11.58% for persistence and 11.93% for yesterday. Mean central interval coverage was 81.95% for LightGBM. On apps 0–3 adaptive WAPE was 8.51% versus 8.44% for LightGBM. On app 4 the equal neural ensemble achieved 4.60% and adaptive selection 4.78%.

![Forecast errors](../../results/phase3/accuracy.png)
