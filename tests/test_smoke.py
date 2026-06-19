from pathlib import Path


def test_readme_exists():
    assert Path(__file__).resolve().parents[1].joinpath('README.md').exists()
