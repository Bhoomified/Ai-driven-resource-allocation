#!/usr/bin/env bash
# Full cluster demo on your laptop (needs Docker, kind, kubectl). About 10 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
export KUBECONFIG="$(mktemp)"
if ! kind get clusters | grep -qx kubecast; then kind create cluster --name kubecast --config deploy/kind-config.yaml; fi
kind get kubeconfig --name kubecast > "$KUBECONFIG"
test "$(kubectl config current-context)" = kind-kubecast
docker build -t kubecast-demo-app:dev system/demo-app
docker build -t kubecast-loadgen:dev system/loadgen
docker build -f system/brain/Dockerfile -t kubecast-brain:dev .
docker build -f system/operator/Dockerfile -t kubecast-operator:dev .
for i in kubecast-demo-app kubecast-loadgen kubecast-brain kubecast-operator; do kind load docker-image $i:dev --name kubecast; done
kubectl apply -f deploy/00-namespaces.yaml
kubectl apply -f deploy/10-prometheus.yaml -f deploy/20-app.yaml -f deploy/30-brain.yaml -f deploy/40-operator.yaml
kubectl -n kubecast-demo create configmap loadgen-trace --from-file=trace.csv=data/processed/azure_app1.csv --dry-run=client -o yaml | kubectl apply -f -
kubectl -n kubecast-system rollout status deploy/kubecast-brain
kubectl apply -f deploy/50-loadgen.yaml
echo "Watch it:  kubectl -n kubecast-system logs -f deploy/kubecast-operator"
echo "           kubectl -n kubecast-demo get deploy kubecast-app -w"
echo "Baseline:  delete the operator, then kubectl apply -f deploy/baselines/hpa.yaml and rerun the loadgen"
