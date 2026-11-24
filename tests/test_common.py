import re

from rxnet.common.env import collect_env
from rxnet.common.io import read_json, sha256_file, write_json


def test_json_roundtrip(tmp_path):
    obj = {"run_id": "r01", "lr": 0.05, "catatan": "validasi internal 947 gambar"}
    path = tmp_path / "a" / "b.json"
    write_json(path, obj)
    assert read_json(path) == obj
    assert not (tmp_path / "a" / "b.json.tmp").exists()


def test_sha256_known_value(tmp_path):
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")
    # Nilai uji standar SHA-256 untuk "abc".
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_collect_env_fields(repo_root):
    env = collect_env(str(repo_root), {"url": "x"})
    for key in ("timestamp_utc", "python", "cpu_count", "packages", "cuda", "git", "dataset"):
        assert key in env
    assert re.fullmatch(r"[0-9a-f]{40}", env["git"]["commit"])
    assert env["git"]["clean"] in (True, False)
    assert env["dataset"] == {"url": "x"}
