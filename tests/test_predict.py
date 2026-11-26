"""Tes uji prediksi gambar baru dengan tiga model akhir (scripts/predict.py)."""

import pytest
import torch
from conftest import REPO_ROOT, load_script
from PIL import Image

from rxnet.common.io import read_json, sha256_file, write_json
from rxnet.evaluation.predict import DISPLAY_NAMES, class_names_from_split, list_images, load_image
from rxnet.model import build_model

FINAL = {"r01": 0, "r04": 1, "r05": 2}


@pytest.fixture()
def env(tmp_path):
    weights = tmp_path / "weights"
    for rid, seed in FINAL.items():
        torch.manual_seed(seed)
        d = weights / rid
        d.mkdir(parents=True)
        torch.save(build_model("resnext26_32x4d").state_dict(), d / "weights_final.pt")
        write_json(d / "run_summary.json", {"run_id": rid, "status": "selesai", "epochs": 30, "epochs_done": 30,
                                            "seed": seed, "lr": 0.01, "arch": "resnext26_32x4d",
                                            "weights_sha256": sha256_file(d / "weights_final.pt")})
    write_json(tmp_path / "lr_selection.json", {"ok": True, "lr_star": 0.01, "seed0_run_id": "r01"})
    imgs = tmp_path / "uji"
    imgs.mkdir()
    Image.new("RGB", (200, 160), (200, 30, 30)).save(imgs / "merah.jpg")
    Image.new("L", (90, 300), 128).save(imgs / "abu.png")
    (imgs / "catatan.txt").write_text("bukan gambar", encoding="utf-8")
    args = ["--weights-dir", str(weights), "--summaries-dir", str(weights),
            "--lr-selection", str(tmp_path / "lr_selection.json"), "--device", "cpu"]
    return tmp_path, imgs, weights, args


def test_class_names_follow_split_order():
    names = class_names_from_split(REPO_ROOT / "splits" / "split_seed0.json")
    assert names == sorted(names) and len(names) == 10 and set(names) == set(DISPLAY_NAMES)


def test_list_images_and_eval_transform(env):
    _, imgs, _, _ = env
    paths = list_images([imgs])
    assert [p.name for p in paths] == ["abu.png", "merah.jpg"]
    with pytest.raises(ValueError):
        list_images([imgs / "catatan.txt"])
    x = load_image(imgs / "abu.png")
    assert x.shape == (3, 128, 128) and x.dtype == torch.float32


def test_predict_script_three_models(env):
    tmp, imgs, _, args = env
    mod = load_script("predict")
    out = tmp / "hasil.json"
    assert mod.main([str(imgs), *args, "--out", str(out)]) == 0
    r = read_json(out)
    assert [m["run_id"] for m in r["models"]] == ["r01", "r04", "r05"] and len(r["results"]) == 2
    for res in r["results"]:
        probs = [t["prob"] for t in res["mean"]]
        assert len(probs) == 3 and probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1 + 1e-6
        assert len(res["per_model"]) == 3 and res["agree"] == (len(set(res["top1_per_model"])) == 1)
        assert all(t["name"] == DISPLAY_NAMES[t["class"]] for t in res["mean"])


def test_predict_script_rejects_wrong_weights_and_dataset_images(env):
    tmp, imgs, weights, args = env
    mod = load_script("predict")
    assert mod.main([str(imgs), *args, "--data-root", str(imgs)]) == 1, "gambar di folder data harus ditolak"
    torch.save(build_model("resnext26_32x4d").state_dict(), weights / "r04" / "weights_final.pt")
    assert mod.main([str(imgs), *args]) == 1, "bobot yang sha256-nya berbeda harus ditolak"
