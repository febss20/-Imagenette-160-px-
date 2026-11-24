from conftest import load_script

check_repo = load_script("check_repo")


def test_forbidden_import_patterns():
    pat = check_repo.FORBIDDEN_IMPORT
    assert pat.search("import torchvision" + ".models as tvm")
    assert pat.search("from torchvision import datasets, models")
    assert pat.search("m = torchvision . models.resnet50()")
    assert not pat.search("from torchvision import datasets, transforms")
    assert not pat.search("from torchvision.datasets import ImageFolder")


def test_token_pattern():
    pat = check_repo.TOKEN_PATTERN
    assert pat.search("token = '" + "gh" + "p_" + "a" * 36 + "'")
    assert pat.search("github" + "_pat_" + "B" * 60)
    # Penyebutan awalan saja (misalnya di dokumen) tidak dianggap token.
    assert not pat.search("cari teks ghp_ dan github_pat_ di riwayat git")


def test_credential_url_pattern():
    pat = check_repo.CREDENTIAL_URL
    assert pat.search("url = https://user:secret@github.com/owner/repo.git")
    assert not pat.search("url = https://github.com/owner/repo.git")


def test_repo_is_clean(repo_root):
    results = check_repo.run_checks(repo_root)
    failed = [c for c in results if not c["ok"]]
    assert not failed, failed
