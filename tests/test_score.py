import numpy as np
import pytest

from autoclip.paths import UnsafePathError
from autoclip.score import (
    HOP_SAMPLES, MIN_SAMPLES, Yamnet, chunk_layout, expected_num_frames, frame_db,
    iter_wav_chunks, read_scores_csv, score_wav, write_scores_csv,
)
from conftest import needs_model, write_wav

SR = 16000


@pytest.mark.parametrize(
    "seconds, n",
    # measured from the real YAMNet model on synthetic audio
    [(0.5, 1), (0.96, 1), (1.0, 2), (1.44, 2), (1.5, 3), (2.0, 4), (3.0, 6),
     (10.0, 20), (60.0, 124), (300.0, 624)],
)
def test_expected_num_frames_matches_measured(seconds, n):
    assert expected_num_frames(int(seconds * SR)) == n


def test_frame_db_of_known_sine():
    t = np.arange(MIN_SAMPLES * 3) / SR
    x = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    db = frame_db(x, 2)
    assert db == pytest.approx([20 * np.log10(0.5 / np.sqrt(2))] * 2, abs=0.1)
    assert frame_db(np.zeros(MIN_SAMPLES, dtype=np.float32), 1)[0] == -100.0


class FakeModel:
    """Deterministic stand-in: each frame's 'class scores' are summary stats of its window."""

    def __call__(self, waveform):
        x = np.asarray(waveform)
        n = expected_num_frames(x.size)
        padded = np.zeros((n - 1) * HOP_SAMPLES + MIN_SAMPLES, dtype=np.float32)
        padded[: x.size] = x
        out = np.zeros((n, 3), dtype=np.float32)
        for k in range(n):
            seg = padded[k * HOP_SAMPLES : k * HOP_SAMPLES + MIN_SAMPLES]
            out[k] = [np.abs(seg).mean(), seg.max(), seg.min()]
        return out, None, None


class FakeYamnet(Yamnet):
    def frame_scores(self, waveform):
        return self.model(waveform)[0]


def fake_yamnet():
    return FakeYamnet(model=FakeModel(), class_names=["A", "B", "C"])


@pytest.mark.parametrize("seconds", [0.5, 7.3, 20.0, 31.1, 45.0])
def test_chunked_scoring_matches_whole_file(tmp_path, seconds):
    rng = np.random.default_rng(1)
    x = (0.3 * rng.standard_normal(int(seconds * SR))).astype(np.float32)
    wav = write_wav(tmp_path / "noise.wav", x)
    y = fake_yamnet()
    whole = score_wav(wav, y, ["A", "B", "C"], 0, chunk_seconds=10_000)
    chunked = score_wav(wav, y, ["A", "B", "C"], 0, chunk_seconds=10)
    assert chunked.n_frames == whole.n_frames == expected_num_frames(x.size)
    for name in "ABC":
        np.testing.assert_allclose(chunked.class_probs[name], whole.class_probs[name], atol=1e-6)
    np.testing.assert_allclose(chunked.db, whole.db, atol=1e-6)
    np.testing.assert_allclose(chunked.start_s, np.arange(whole.n_frames) * 0.48)


def test_chunk_layout_has_no_padding_inside_chunks():
    c, n = chunk_layout(300)
    assert c == 625 and expected_num_frames(n) == c
    assert (c - 1) * HOP_SAMPLES + MIN_SAMPLES == n


def test_wrong_wav_format_rejected(tmp_path):
    wav = write_wav(tmp_path / "x.wav", np.zeros(48000, dtype=np.float32), sr=48000)
    with pytest.raises(Exception, match="16 kHz"):
        list(iter_wav_chunks(wav, 10, 20000))


def test_unknown_class_name_rejected(tmp_path):
    wav = write_wav(tmp_path / "x.wav", np.zeros(SR, dtype=np.float32))
    with pytest.raises(Exception, match="not in YAMNet's class map"):
        score_wav(wav, fake_yamnet(), ["Nope"], 0, 300)


def test_csv_roundtrip_and_location(tmp_path):
    rng = np.random.default_rng(2)
    wav = write_wav(tmp_path / "n.wav", (0.1 * rng.standard_normal(5 * SR)).astype(np.float32))
    t0 = score_wav(wav, fake_yamnet(), ["A", "B"], 0, 300)
    t1 = score_wav(wav, fake_yamnet(), ["A", "B"], 1, 300)
    work = tmp_path / "work"
    path = write_scores_csv(work / "r" / "scores.csv", [t0, t1], ["A", "B"], work)
    back = sorted(read_scores_csv(path), key=lambda t: t.audio_index)
    assert [t.audio_index for t in back] == [0, 1]
    np.testing.assert_allclose(back[0].class_probs["A"], t0.class_probs["A"], atol=1e-5)
    assert back[1].top_class == t1.top_class
    with pytest.raises(UnsafePathError):
        write_scores_csv(tmp_path / "elsewhere.csv", [t0], ["A", "B"], work)


@needs_model
def test_real_yamnet_chunked_matches_whole(tmp_path, yamnet):
    rng = np.random.default_rng(3)
    x = (0.2 * rng.standard_normal(int(40.3 * SR))).astype(np.float32)
    wav = write_wav(tmp_path / "noise.wav", x)
    names = ["Laughter", "Shout", "Music"]
    whole = score_wav(wav, yamnet, names, 0, chunk_seconds=10_000)
    chunked = score_wav(wav, yamnet, names, 0, chunk_seconds=12)
    # only the final zero-padded frame may differ in existence (YAMNet padding rounding)
    assert abs(chunked.n_frames - whole.n_frames) <= 1
    k = min(chunked.n_frames, whole.n_frames)
    for n in names:
        np.testing.assert_allclose(chunked.class_probs[n][:k], whole.class_probs[n][:k], atol=1e-3)


@needs_model
@pytest.mark.parametrize("n_samples", [15600, 15601, 23280, 23281, 38639, 38640, 199920, 200000])
def test_real_yamnet_frame_count_within_tolerance(yamnet, n_samples):
    from autoclip.score import frame_count_ok

    x = np.zeros(n_samples, dtype=np.float32)
    assert frame_count_ok(yamnet.frame_scores(x).shape[0], n_samples)
