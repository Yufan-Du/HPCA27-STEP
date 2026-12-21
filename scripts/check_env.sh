# Sourced by run_speedup.sh and run_accuracy.sh: fail early without a Neuron device or SDK.
command -v neuron-ls >/dev/null 2>&1 || { echo "error: neuron-ls not found (install aws-neuronx-tools)" >&2; exit 2; }
neuron-ls >/dev/null 2>&1 || { echo "error: no Neuron device visible (neuron-ls failed)" >&2; exit 2; }
command -v neuronx-cc >/dev/null 2>&1 || { echo "error: neuronx-cc not found on PATH" >&2; exit 2; }
python - <<'PY' || exit 2
import importlib.util, sys
missing = [m for m in ("torch", "torch_xla", "torch_neuronx", "neuronxcc.nki", "ortools") if importlib.util.find_spec(m.split(".")[0]) is None]
if missing:
    sys.exit("error: missing Python packages: " + ", ".join(missing))
PY
