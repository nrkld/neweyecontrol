"""Фаза 2: opencode.json без отключения TLS и без доступа к gaze-данным."""
import json
from pathlib import Path


def _load():
    return json.loads((Path(__file__).resolve().parents[2] / "opencode.json").read_text(encoding="utf-8"))


def test_no_tls_bypass():
    raw = (Path(__file__).resolve().parents[2] / "opencode.json").read_text(encoding="utf-8")
    assert "NODE_TLS_REJECT_UNAUTHORIZED" not in raw
    assert "NPM_CONFIG_STRICT_SSL" not in raw


def test_filesystem_has_no_gaze_dir():
    cfg = _load()
    cmd = cfg["mcp"]["filesystem"]["command"]
    joined = " ".join(cmd).lower()
    assert ".eyeconnect" not in joined


def test_no_hardcoded_tool_paths():
    raw = (Path(__file__).resolve().parents[2] / "opencode.json").read_text(encoding="utf-8")
    assert "C:\\\\Python314" not in raw
    assert "Program Files" not in raw


def test_secrets_via_env_only():
    cfg = _load()
    gh_env = cfg["mcp"]["github"]["environment"]
    assert gh_env.get("GITHUB_PERSONAL_ACCESS_TOKEN") == "{env:GITHUB_TOKEN}"
