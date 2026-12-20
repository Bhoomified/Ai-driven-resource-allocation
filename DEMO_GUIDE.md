# Demonstration and viva

Start with the replay controls on Overview. Open Kubernetes Results for the recorded sessions, then Research Lab for the walkthrough below.

1. In Research Lab → Overview choose azure_app1, play and scrub. Trace time advances independently of wall time. Compare the number ready with the number desired. A decision cannot repair a shortfall in the minute already served.
2. In Forecasting Intelligence point out that each band belongs to a target three minutes after its issue time. Quantiles describe separate marginal probabilities. They give no simultaneous path guarantee.
3. In Policy Comparison compare SafeQ with Readiness and Static. More reserve can reduce shortage while increasing allocation. In Experimental Research show the interval spanning zero for Readiness versus Reactive.
4. In Model Laboratory compare lead times. Explain why a point prediction repeated across all quantiles has zero width. In Research Reports download aggregate JSON.
5. The cluster tab must be unavailable in replay. With a dedicated local Docker host, kind and kubectl, inspect scripts/run_cluster_demo.sh and use a disposable kind cluster named kubecast. Run the script, then inspect operator logs and port-forward the brain service in kubecast-system. Deployment defaults to DRY_RUN=1. Never run HPA and a writing operator on the same target. Verify the context and obtain explicit approval before enabling writes.

**Why three minutes?** It covers the longest base startup delay. A longer startup causes additional exposure.

**Why no latency claim?** Demand divided by modeled capacity cannot identify a response-time distribution. Collect histogram observations and offered load independently.

**Why can Oracle lose?** It knows one future point, while pod starts have delay and control decisions persist. It does not optimize the entire trajectory.
