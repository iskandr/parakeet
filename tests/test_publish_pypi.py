"""Test the publication gate without accessing the network or real credentials."""

import hashlib
import json
from unittest.mock import Mock
from urllib.error import HTTPError

import pytest

from tools import publish_pypi as release

VERSION = "1.2.3"
WHEEL = f"parakeet-{VERSION}-py3-none-any.whl"
SOURCE = f"parakeet-{VERSION}.tar.gz"


@pytest.fixture
def files(tmp_path, monkeypatch):
  assets = []
  urls = []
  for name in (WHEEL, SOURCE):
    content = name.encode()
    (tmp_path / name).write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    assets.append({"name": name, "state": "uploaded", "digest": f"sha256:{digest}"})
    urls.append({"filename": name, "digests": {"sha256": digest}, "yanked": False})
  github = {"tag_name": f"v{VERSION}", "assets": assets}
  monkeypatch.setattr(release.subprocess, "check_output", lambda cmd: json.dumps(github))
  monkeypatch.setattr(release.subprocess, "run", Mock())
  monkeypatch.setattr(release.time, "sleep", lambda seconds: None)
  return {"info": {"name": "parakeet", "version": VERSION}, "urls": urls}


def test_complete_release_skips_twine(files, monkeypatch, tmp_path):
  monkeypatch.setattr(release, "pypi", lambda version: files)
  release.publish(VERSION, tmp_path)
  release.subprocess.run.assert_not_called()


def test_resume_only_missing_file_and_recheck(files, monkeypatch, tmp_path):
  partial = dict(files, urls=files["urls"][:1])
  monkeypatch.setattr(release, "pypi", Mock(side_effect=[partial, partial, files]))
  release.publish(VERSION, tmp_path)
  check, upload = release.subprocess.run.call_args_list
  assert "check" in check.args[0] and "--strict" in check.args[0]
  assert "upload" in upload.args[0]
  assert tmp_path / SOURCE in upload.args[0] and tmp_path / WHEEL not in upload.args[0]


@pytest.mark.parametrize("change", [{"yanked": True}, {"digests": {"sha256": "different"}}])
def test_invalid_remote_file_prevents_upload(files, monkeypatch, tmp_path, change):
  files["urls"][0].update(change)
  monkeypatch.setattr(release, "pypi", lambda version: files)
  with pytest.raises(ValueError, match=WHEEL):
    release.publish(VERSION, tmp_path)
  release.subprocess.run.assert_not_called()


def test_missing_pypi_release_and_wrong_local_build(files, monkeypatch, tmp_path):
  monkeypatch.setattr(release, "urlopen", Mock(side_effect=HTTPError("", 404, "missing", {}, None)))
  with pytest.raises(ValueError, match="Missing on PyPI"):
    release.publish(VERSION)
  with pytest.raises(ValueError, match="Latest GitHub tag"):
    release.publish("1.2.2", tmp_path)
  (tmp_path / SOURCE).write_bytes(b"different")
  with pytest.raises(ValueError, match="differs from GitHub"):
    release.publish(VERSION, tmp_path)
  release.subprocess.run.assert_not_called()


def test_http_failure_prevents_upload(files, monkeypatch, tmp_path):
  monkeypatch.setattr(release, "urlopen", Mock(side_effect=HTTPError("", 503, "unavailable", {}, None)))
  with pytest.raises(HTTPError):
    release.publish(VERSION, tmp_path)
  release.subprocess.run.assert_not_called()


def test_clean_install_rejects_previous_version(monkeypatch):
  monkeypatch.setattr(release.subprocess, "run", Mock())
  monkeypatch.setattr(release.subprocess, "check_output", Mock(return_value="1.2.2\n"))
  with pytest.raises(ValueError, match="selected 1.2.2"):
    release.verify_install(VERSION)
