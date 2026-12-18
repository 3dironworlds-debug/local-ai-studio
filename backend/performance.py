"""Hardware-aware, conservative llama.cpp acceleration settings.

CUDA acceleration is provided by a CUDA-enabled llama-server binary. PyTorch
is for the separate Transformers backend and cannot accelerate llama.cpp.
"""
from __future__ import annotations
import re
import subprocess
from functools import lru_cache
from pathlib import Path

FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


@lru_cache(maxsize=12)
def capabilities(executable: str):
    """Probe an explicitly selected local llama-server executable, not a shell command."""
    path = Path(executable)
    if not path.is_file() or path.name.lower() not in ('llama-server.exe', 'llama-server'):
        raise ValueError('Please select llama-server executable')
    options = ''
    try:
        proc = subprocess.run([str(path), '--help'], cwd=str(path.parent),
                              capture_output=True, timeout=14, creationflags=FLAGS)
        options = (proc.stdout + proc.stderr).decode('utf-8', 'replace')[:450000]
    except (OSError, subprocess.TimeoutExpired):
        pass
    devices = ''
    try:
        proc = subprocess.run([str(path), '--list-devices'], cwd=str(path.parent),
                              capture_output=True, timeout=12, creationflags=FLAGS)
        devices = (proc.stdout + proc.stderr).decode('utf-8', 'replace')[:10000]
    except (OSError, subprocess.TimeoutExpired):
        pass
    has_cuda = bool(re.search(r'\bCUDA\d*\b|\bNVIDIA\b|\bRTX\s*\d+', devices, re.I))
    # Only call it 'CPU only' if a device listing conclusively succeeded.
    cpu_only = ('--list-devices' not in devices and bool(devices.strip())
                and 'device' in devices.lower() and not has_cuda
                and ('cpu' in devices.lower() or 'no gpu' in devices.lower()))
    return {'help': options, 'devices': devices[-3000:],
            'cuda': has_cuda, 'cpu_only': cpu_only,
            'device_status': 'CUDA' if has_cuda else ('CPU only' if cpu_only else 'unverified')}


def _supports(help_text: str, flag: str) -> bool:
    return flag in help_text


def build_gguf_args(exe: str, model: str, ctx: int, gpu_layers: str | int = 'auto',
                    profile: str = 'balanced', cache: str = 'q8_0',
                    vision_projector: str | None = None, capability: dict | None = None):
    """Version-aware args, backwards compatible with older llama.cpp binaries."""
    if profile not in ('balanced', 'fast', 'low_memory'):
        raise ValueError('Invalid performance profile')
    if cache not in ('f16', 'q8_0', 'q4_0'):
        raise ValueError('Invalid KV cache format')
    if gpu_layers != 'auto' and (type(gpu_layers) is not int or not 0 <= gpu_layers <= 200):
        raise ValueError('GPU layers must be auto or an integer 0..200')
    caps = capability if capability is not None else capabilities(exe)
    help_text = caps.get('help', '')
    if gpu_layers == 'auto':
        # Some older binaries support an integer only. They may not have --fit.
        layers = 'auto' if re.search(r'--n-gpu-layers[^\n]*(?:auto|all)', help_text) else '16'
    else:
        layers = str(gpu_layers)
    args = [exe, '-m', model, '--host', '127.0.0.1', '--port', '8080',
            '-c', str(ctx), '--parallel', '1', '--threads', '-1',
            '--n-gpu-layers', layers, '--jinja']
    if _supports(help_text, '--fit'):
        args += ['--fit', 'on']
        if _supports(help_text, '--fit-target'):
            args += ['--fit-target', '1536']
    if _supports(help_text, '--flash-attn'):
        args += ['--flash-attn', 'auto']
    if profile == 'fast':
        batch, ubatch = 1024, 256
    elif profile == 'low_memory':
        batch, ubatch = 256, 64
    else:
        batch, ubatch = 512, 128
    if _supports(help_text, '--batch-size'):
        args += ['--batch-size', str(batch)]
    if _supports(help_text, '--ubatch-size'):
        args += ['--ubatch-size', str(ubatch)]
    # For older binaries/unsupported formats, preserve the default f16 KV.
    if cache != 'f16' and all(_supports(help_text, flag) for flag in ('--cache-type-k','--cache-type-v')):
        if cache in help_text:
            args += ['--cache-type-k', cache, '--cache-type-v', cache]
    if vision_projector:
        args += ['--mmproj', vision_projector]
    return args


def acceleration_message(cap: dict, nvidia_gpu_detected: bool):
    if cap.get('cuda'):
        return 'CUDA device verified by llama.cpp; GPU offload and CPU memory may be used together.'
    if cap.get('cpu_only') and nvidia_gpu_detected:
        return 'A GPU was found, but this llama-server build appears CPU-only. Install a CUDA-enabled llama.cpp build.'
    if nvidia_gpu_detected:
        return 'NVIDIA GPU detected. CUDA support in this llama-server is not verified; inspect model_server.log for offloaded layers.'
    return 'No NVIDIA GPU detected, or nvidia-smi is unavailable. CUDA offload is unverified.'
