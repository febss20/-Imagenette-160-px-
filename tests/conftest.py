import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    """Muat berkas di scripts/ sebagai modul supaya fungsinya bisa dites langsung."""
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


def build_fake_imagenette(root: Path, train_sizes: dict, val_sizes: dict, seed: int = 0) -> Path:
    """Folder train/ dan val/ sintetis berisi JPEG berwarna polos dengan ukuran bervariasi."""
    import random

    from PIL import Image

    rng = random.Random(seed)
    for split, sizes in (("train", train_sizes), ("val", val_sizes)):
        for cls, n in sizes.items():
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                w, h = rng.choice([(160, 213), (240, 160), (160, 160)])
                color = tuple(rng.randrange(256) for _ in range(3))
                Image.new("RGB", (w, h), color).save(d / f"{cls}_{i:03d}.JPEG")
    return root
