# Extension baseline

The checkout was clean at 2b48258 before the extension. An explicit fetch of all heads found four remote branches. Counts below use git rev-list --left-right --count against that commit.

|Remote branch|Tip|Unique commits|Commits behind|
|---|---|---:|---:|
|model/lightgbm|c128595|0|19|
|phase2|d920800|0|8|
|main|86134d5|0|6|
|phase3-research-upgrade|2b48258|0|0|

Local work matches main. Continue on phase3-research-upgrade. Every other tip is an ancestor and there are no missing branch commits to merge.

Keep configs/experiment.yaml and results/phase2 as historical inputs. The active phase3/study.py evaluates five Azure traces, while data/processed contains 25. The other 20 are additional applications from the same source. They cannot establish cross-dataset transfer. The existing phase3/sequence.py excludes app 4 from neural training only. Preserve the published results/phase3 and use new run directories for additional evidence.

The first integration boundary is trace validation before feature generation. Keep observed counts separate from rates and resource measurements. Database throughput, application capacity and Kubernetes latency each require independent measurements. The existing normalized simulator cannot supply them.
