"""Verify the latest GitHub release on PyPI. Upload missing files only with --upload-from."""

import argparse
import hashlib
import json
import re
import runpy
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen


def github_files(version):
  release = json.loads(subprocess.check_output(["gh", "api", "repos/iskandr/parakeet/releases/latest"]))
  if release["tag_name"] != f"v{version}":
    raise ValueError(f"Latest GitHub tag {release['tag_name']} does not match v{version}")
  assets = {a["name"]: a["digest"] for a in release["assets"] if a["state"] == "uploaded"}
  files = {}
  for name in (f"parakeet-{version}-py3-none-any.whl", f"parakeet-{version}.tar.gz"):
    digest = assets.get(name) or ""
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
      raise ValueError(f"Missing GitHub asset or SHA-256 for {name}")
    files[name] = digest.removeprefix("sha256:")
  return files


def pypi(version):
  try:
    with urlopen(f"https://pypi.org/pypi/parakeet/{version}/json", timeout=30) as response:
      return json.load(response)
  except HTTPError as error:
    if error.code == 404:
      return None
    raise


def missing_files(version, expected):
  release = pypi(version)
  missing = dict(expected)
  if release is not None:
    if release["info"]["version"] != version or release["info"]["name"] != "parakeet":
      raise ValueError("Unexpected PyPI project or version")
    for asset in release["urls"]:
      name = asset["filename"]
      if asset["yanked"] or name not in missing or asset["digests"]["sha256"] != missing[name]:
        raise ValueError(f"Yanked, unexpected or mismatched PyPI file: {name}")
      del missing[name]
  return list(missing)


def publish(version, directory=None):
  expected = github_files(version)
  missing = missing_files(version, expected)
  if missing and directory is not None:
    for name, digest in expected.items():
      if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Local file differs from GitHub: {name}")
    twine = [sys.executable, "-m", "twine"]
    subprocess.run([*twine, "check", "--strict", *(directory / name for name in expected)], check=True)
    subprocess.run(
      [*twine, "upload", "--repository", "pypi", "--non-interactive", *(directory / name for name in missing)],
      check=True,
    )
    for _ in range(24):
      time.sleep(5)
      missing = missing_files(version, expected)
      if not missing:
        break
  if missing:
    raise ValueError(f"Missing on PyPI: {', '.join(missing)}")
  print(f"Verified both GitHub SHA-256 digests at https://pypi.org/project/parakeet/{version}/", flush=True)


def verify_install(version):
  """Check the version a new user gets without a pin or an editable checkout."""
  with TemporaryDirectory() as directory:
    subprocess.run([sys.executable, "-I", "-m", "venv", directory], check=True)
    python = Path(directory) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    pip = [python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    subprocess.run(
      [*pip, "install", "--no-cache-dir", "--index-url", "https://pypi.org/simple", "parakeet"], check=True
    )
    subprocess.run([*pip, "check"], check=True)
    installed = subprocess.check_output(
      [python, "-I", "-c", "import parakeet; print(parakeet.__version__)"], text=True
    ).strip()
    if installed != version:
      raise ValueError(f"Unpinned pip install selected {installed} instead of {version}")
    print(f"Verified clean install of parakeet {installed}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--upload-from", type=Path, help="Upload missing distributions from this directory using Twine")
  args = parser.parse_args()
  version = runpy.run_path(str(Path(__file__).resolve().parents[1] / "parakeet" / "_version.py"))["__version__"]
  publish(version, args.upload_from)
  verify_install(version)
