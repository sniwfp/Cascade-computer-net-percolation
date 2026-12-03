"""Submit the current committed source to a private GPU script on the active Kaggle account."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
URL = "https://github.com/sniwfp/Cascade-computer-net-percolation.git"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    owner = parser.parse_args().owner
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "cascade"], cwd=ROOT).returncode:
        raise RuntimeError("Commit the training source before submitting")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "run.py").write_text(f"""import subprocess
import sys
from pathlib import Path
import torch

if not torch.cuda.is_available():
    raise RuntimeError("GPU required")
repo = Path("/kaggle/temp/cascade")
repo.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["git", "clone", "{URL}", str(repo)], check=True)
subprocess.run(["git", "checkout", "--detach", "{revision}"], cwd=repo, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "igraph==1.0.0"], check=True)
subprocess.run([sys.executable, "-m", "cascade.transformer", "--out", "/kaggle/working/model"], cwd=repo, check=True)
Path("/kaggle/working/model/source.txt").write_text("{revision}")
""")
        meta = dict(id=f"{owner}/cascade-capacity-transformer", title="Cascade Capacity Transformer",
                    code_file="run.py", language="python", kernel_type="script",
                    is_private=True, enable_gpu=True, enable_internet=True,
                    dataset_sources=[], competition_sources=[], kernel_sources=[])
        (folder / "kernel-metadata.json").write_text(json.dumps(meta))
        cli = Path(sys.executable).parent / "kaggle"
        subprocess.run([str(cli), "kernels", "push", "-p", str(folder),
                        "--accelerator", "NvidiaTeslaT4"], check=True)


if __name__ == "__main__":
    main()
