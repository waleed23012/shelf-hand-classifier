"""Lab 6: look at your laptop and pick the right model and server for it.

    python -m llm.choose_model            # check this laptop, write llm/.env, print the commands to run
    python -m llm.choose_model --cpu      # force the CPU choice (for example if the GPU container will not start)

What it picks (tested in the course: each one calls the churn tool and answers Arabic questions in Arabic):
  NVIDIA GPU with 4 GB or more     qwen3:4b-instruct  on the GPU (Ollama in Docker)
  Apple Silicon Mac, 16 GB or more qwen3:4b-instruct  in the Ollama app, so it uses the Mac GPU
  Anything else (CPU only)         qwen2.5:3b         on the CPU (Ollama in Docker), fits in 4 GB
The cloud-size run in Part 2 always uses qwen2.5:3b on CPU (2 vCPU, 4 GiB), so everyone prices the same setup.
Needs nothing but the Python standard library.
"""

import argparse
import ctypes
import platform
import shutil
import subprocess
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent / ".env"


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def ram_gb() -> float:
    system = platform.system()
    try:
        if system == "Windows":

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = MemoryStatus()
            m.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2**30
        if system == "Darwin":
            return int(run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 2**20
    except (OSError, ValueError, AttributeError):
        pass
    return 0.0


def nvidia_gpu() -> tuple[str, float] | None:
    if not shutil.which("nvidia-smi"):
        return None
    out = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if not out:
        return None
    name, mib = out.splitlines()[0].rsplit(",", 1)
    return name.strip(), float(mib) / 1024


def docker_memory_gb() -> float:
    out = run(["docker", "info", "--format", "{{.MemTotal}}"])
    return int(out) / 2**30 if out.isdigit() else 0.0


def choose(force_cpu: bool = False) -> dict:
    gpu = None if force_cpu else nvidia_gpu()
    mac_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
    ram = ram_gb()
    if gpu and gpu[1] >= 4:
        return {
            "mode": "gpu",
            "model": "qwen3:4b-instruct",
            "parallel": 4,
            "upstream": "http://ollama:11434",
            "why": f"{gpu[0]} with {gpu[1]:.0f} GB of GPU memory",
        }
    if mac_arm and not force_cpu:
        return {
            "mode": "mac",
            "model": "qwen3:4b-instruct" if ram >= 16 else "qwen2.5:3b",
            "parallel": 2,
            "upstream": "http://host.docker.internal:11434",
            "why": f"Apple Silicon Mac with {ram:.0f} GB of memory (Docker cannot use the Mac GPU, the Ollama app can)",
        }
    why = "CPU chosen with --cpu" if force_cpu else ("GPU too small" if gpu else "no NVIDIA GPU found")
    return {
        "mode": "cpu",
        "model": "qwen2.5:3b",
        "parallel": 2,
        "upstream": "http://ollama:11434",
        "why": f"{why}, {ram:.0f} GB of memory",
    }


def commands(c: dict) -> list[str]:
    if c["mode"] == "gpu":
        return [
            "docker compose -f llm/docker-compose.yml -f llm/docker-compose.gpu.yml up -d",
            "docker compose -f llm/docker-compose.yml logs model-pull     # wait for: success",
        ]
    if c["mode"] == "mac":
        return [
            "Install the Ollama app (ollama.com), open it once, then:",
            f"ollama pull {c['model']}",
            "docker compose -f llm/docker-compose.yml up -d --no-deps llm-gateway",
        ]
    return [
        "docker compose -f llm/docker-compose.yml up -d",
        "docker compose -f llm/docker-compose.yml logs model-pull     # wait for: success",
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="ignore the GPU and choose the CPU setup")
    a = ap.parse_args()
    c = choose(a.cpu)
    keys = {"LLM_MODEL": c["model"], "LLM_PARALLEL": c["parallel"], "LLM_UPSTREAM": c["upstream"], "LLM_MODE": c["mode"]}
    ENV_FILE.write_text("".join(f"{k}={v}\n" for k, v in keys.items()), encoding="utf-8")
    docker_gb = docker_memory_gb()
    print(f"Your laptop: {c['why']}.")
    print(f"Chosen: {c['model']} ({c['mode'].upper()}), saved in llm/.env")
    if c["mode"] == "cpu" and 0 < docker_gb < 5:
        print(f"Note: Docker has only {docker_gb:.1f} GB of memory. Give it 5 GB or more (Docker Desktop, Settings).")
    print("\nNext, from the repository root:")
    for line in commands(c):
        print("  " + line)
    print("  curl -s localhost:8001/v1/models                              # your model name")


if __name__ == "__main__":
    main()
