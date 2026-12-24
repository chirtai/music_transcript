import numpy as np

from stem_splitter.preview import append_preview, count_preview_samples, read_preview

NAMES = ("vocals", "bass")


def test_parts_are_appended_and_read_back(tmp_path):
    directory = tmp_path / "preview"
    noise = np.random.default_rng(0).uniform(-2, 2, (100, 2)).astype(np.float32)
    assert count_preview_samples(directory, NAMES) == 0
    append_preview(directory, {"vocals": noise[:30], "bass": -noise[:30]})
    assert count_preview_samples(directory, NAMES) == 30
    append_preview(directory, {"vocals": noise[30:], "bass": -noise[30:]})
    assert count_preview_samples(directory, NAMES) == 100
    np.testing.assert_array_equal(read_preview(directory, "bass", 20, 50), -noise[20:50])


def test_only_samples_that_all_stems_have_are_ready(tmp_path):
    append_preview(tmp_path, {"vocals": np.zeros((30, 2))})
    assert count_preview_samples(tmp_path, NAMES) == 0
    append_preview(tmp_path, {"bass": np.zeros((10, 2))})
    assert count_preview_samples(tmp_path, NAMES) == 10
