from conftest import load_script

prepare_data = load_script("prepare_data")


def make_tree(root, train_counts, val_counts, extra_file=True):
    for split, counts in (("train", train_counts), ("val", val_counts)):
        for cls, n in counts.items():
            d = root / split / cls
            d.mkdir(parents=True)
            for i in range(n):
                (d / f"img_{i}.JPEG").write_bytes(b"")
            if extra_file:
                (d / "catatan.txt").write_text("bukan gambar")


def test_expected_constants_match_report():
    # Laporan Subbab 6.5.1.
    assert prepare_data.EXPECTED_TRAIN == 9469
    assert prepare_data.EXPECTED_VAL == 3925
    assert prepare_data.EXPECTED_CLASSES == 10


def test_check_passes_on_matching_tree(tmp_path):
    make_tree(tmp_path, {"n01": 3, "n02": 2}, {"n01": 1, "n02": 1})
    report = prepare_data.check(tmp_path, expect_train=5, expect_val=2, expect_classes=2)
    assert report["ok"], report["checks"]
    assert report["class_to_idx"] == {"n01": 0, "n02": 1}
    assert report["train"]["per_class"] == {"n01": 3, "n02": 2}
    assert report["train"]["non_image_files"] == 2


def test_check_fails_on_wrong_count(tmp_path):
    make_tree(tmp_path, {"n01": 3, "n02": 2}, {"n01": 1, "n02": 1})
    report = prepare_data.check(tmp_path, expect_train=6, expect_val=2, expect_classes=2)
    assert not report["ok"]
    failed = [c["name"] for c in report["checks"] if not c["ok"]]
    assert failed == ["jumlah gambar train/"]


def test_check_fails_on_class_mismatch(tmp_path):
    make_tree(tmp_path, {"n01": 1, "n02": 1}, {"n01": 1, "n03": 1})
    report = prepare_data.check(tmp_path, expect_train=2, expect_val=2, expect_classes=2)
    assert not report["ok"]
    assert any(c["name"] == "nama kelas train/ dan val/ sama" and not c["ok"] for c in report["checks"])


def test_main_exit_code_and_output(tmp_path):
    make_tree(tmp_path / "ds", {"n01": 2}, {"n01": 1})
    out = tmp_path / "check.json"
    args = ["--root", str(tmp_path / "ds"), "--out", str(out),
            "--expect-train", "2", "--expect-val", "1", "--expect-classes", "1"]
    assert prepare_data.main(args) == 0
    assert out.exists()
    assert prepare_data.main(args[:-6] + ["--expect-train", "3", "--expect-val", "1", "--expect-classes", "1"]) == 1
