# Sourced by run_speedup_tpu.sh: fail early without a TPU or the JAX/Pallas stack.
python - <<'PY' || exit 2
import importlib.util, sys
missing = [m for m in ("jax", "torch", "numpy", "ortools") if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("error: missing Python packages: " + ", ".join(missing))
import jax
if jax.devices()[0].platform != "tpu":
    sys.exit("error: no TPU device visible to JAX")
PY
