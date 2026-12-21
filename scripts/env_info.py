#!/usr/bin/env python3
"""Print the measurement environment as JSON (no host names, addresses or paths)."""

import datetime
import importlib.metadata as md
import json
import re
import subprocess


def _version(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _deb(pkg):
    try:
        out = subprocess.run(['dpkg-query', '-W', '-f=${Version}', pkg], capture_output=True,
                             text=True, timeout=30)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _instance_type():
    try:
        out = subprocess.run(['neuron-ls'], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'instance-type:\s*(\S+)', out)
    return m.group(1) if m else None


def _accelerator():
    try:
        import jax
        devices = jax.devices()
    except Exception:
        return None
    return f"{devices[0].device_kind} x{len(devices)}" if devices else None


def environment(target='trn2'):
    if target != 'trn2':
        return {
            'date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d'),
            'accelerator': _accelerator(),
            'jax': _version('jax'),
            'jaxlib': _version('jaxlib'),
            'libtpu': _version('libtpu'),
            'torch': _version('torch'),
            'ortools': _version('ortools'),
        }
    return {
        'date_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d'),
        'instance_type': _instance_type(),
        'neuronx-cc': _version('neuronx-cc'),
        'torch': _version('torch'),
        'torch-xla': _version('torch-xla'),
        'torch-neuronx': _version('torch-neuronx'),
        'ortools': _version('ortools'),
        'aws-neuronx-runtime-lib': _deb('aws-neuronx-runtime-lib'),
        'aws-neuronx-tools': _deb('aws-neuronx-tools'),
    }


if __name__ == '__main__':
    import sys
    print(json.dumps(environment(*sys.argv[1:2]), indent=1))
