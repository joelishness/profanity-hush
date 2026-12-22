"""
Regression tests for Step 5 (steps/mute.py)'s chained volume filters.

The bug this pins down: ffmpeg's expression parser caps expression depth at
100 (MAX_DEPTH in libavutil/eval.c; present from ffmpeg 7.1.4), and
"between(...)+between(...)+..." nests one level per term -- so a single
enable= expression can hold at most 100 intervals. A film with more merged
intervals than that failed Step 5 with a misleading "Cannot allocate memory"
(exit 244). mute() now splits the intervals across several chained volume
filters in one ffmpeg run, at most censoring.max_intervals_per_filter each.

Two kinds of test, on purpose:
  - Pure-Python checks of the chunking and the setting's validation. These
    hold on any ffmpeg.
  - An end-to-end mute() run with 150 intervals against real ffmpeg, checking
    the audio itself (muted spans silent, untouched spans identical to the
    input). It asserts on the OUTPUT rather than on equality with a
    single-expression render, because on a 7.1.4+ ffmpeg the single-
    expression render is exactly the thing that fails. Run inside the built
    image (see below) to exercise the parser that actually ships.

Run with:  PYTHONPATH=src python3 tests/test_mute_filter.py
In the image (no host python needed):
  docker run --rm --entrypoint python -v "$PWD/tests:/tests:ro" profanity-hush /tests/test_mute_filter.py
Needs ffmpeg on PATH (already a hard requirement of this pipeline).
"""
import array
import json
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import utils  # noqa: E402
from steps import mute as mute_mod  # noqa: E402

log = utils.step_logger("test")


def _run(fn):
    fn()
    print(f"  ok  {fn.__name__}")


def _cfg(max_per_filter=50, padding_ms=0):
    return {
        "censoring": {"method": "mute", "padding_ms": padding_ms,
                      "max_intervals_per_filter": max_per_filter},
        "output": {"keep_intermediates": True, "keep_correction_artifacts": True},
    }


# ── _build_mute_filter(): chunking ───────────────────────────────────────

def _terms(filter_string):
    """Per chained volume filter, the list of (start, end) pairs in its enable= expression."""
    out = []
    for expr in re.findall(r"volume=enable='([^']*)':volume=0", filter_string):
        out.append([(float(a), float(b)) for a, b in re.findall(r"between\(t,([\d.]+),([\d.]+)\)", expr)])
    return out


def test_chunking_splits_at_the_limit_and_keeps_every_interval_once():
    merged = [(i * 10.0 + 1.0, i * 10.0 + 2.0) for i in range(111)]   # the Die Hard case: 111 > 100
    fs, n = mute_mod._build_mute_filter(merged, 50)
    batches = _terms(fs)
    assert n == 3 and [len(b) for b in batches] == [50, 50, 11], [len(b) for b in batches]
    assert max(len(b) for b in batches) <= mute_mod._EXPR_MAX_TERMS
    assert [iv for b in batches for iv in b] == merged                # all present, in order, none twice
    assert fs.count("volume=enable=") == 3 and fs.count("':volume=0,volume=enable='") == 2   # chained with commas


def test_at_or_under_the_limit_is_a_single_filter():
    merged = [(float(i), i + 0.5) for i in range(50)]
    fs, n = mute_mod._build_mute_filter(merged, 50)
    assert n == 1 and fs.count("volume=enable=") == 1
    assert len(_terms(fs)[0]) == 50
    _, n_hundred = mute_mod._build_mute_filter([(float(i), i + 0.5) for i in range(100)], 100)
    assert n_hundred == 1                                              # exactly the ceiling still fits in one


def test_max_per_filter_below_one_is_rejected():
    try:
        mute_mod._build_mute_filter([(0.0, 1.0)], 0)
    except ValueError:
        return
    raise AssertionError("max_per_filter=0 should have raised")


# ── censoring.max_intervals_per_filter: validation ───────────────────────

def test_setting_validation():
    for good in (1, 25, 50, 100):
        assert mute_mod.max_intervals_per_filter(_cfg(good)) == good
        mute_mod.validate_mute_config(_cfg(good))
    for bad in (0, -1, 101, 500, True, False, 50.0, "50", None):
        try:
            mute_mod.validate_mute_config(_cfg(bad))
        except utils.ConfigError:
            continue
        raise AssertionError(f"{bad!r} should have been rejected")


# ── mute(): end to end against real ffmpeg ───────────────────────────────

def _read_pcm(path):
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 2 and w.getsampwidth() == 2
        sr, n = w.getframerate(), w.getnframes()
        a = array.array("h")
        a.frombytes(w.readframes(n))
    return sr, a


def test_mute_with_more_than_100_intervals_end_to_end():
    tmp = Path(tempfile.mkdtemp())
    try:
        n_intervals, period, width = 150, 0.8, 0.3              # 0.3 s muted, 0.5 s untouched, x150 = 120 s
        duration = n_intervals * period + 5.0
        dialog = tmp / "dialog.wav"
        p = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
             "-i", f"sine=f=440:r=44100:d={duration}", "-ac", "2", "-c:a", "pcm_s16le", str(dialog)],
            capture_output=True, text=True)
        assert p.returncode == 0, p.stderr

        spans = [(1.0 + i * period, 1.0 + i * period + width) for i in range(n_intervals)]
        (tmp / "matches.json").write_text(json.dumps({"matches": [
            {"word_index": i, "span": 1, "matched_text": "x", "entry": "x",
             "start": s, "end": e, "score": 1.0} for i, (s, e) in enumerate(spans)]}))
        utils.write_job(tmp, {"job_id": "t", "steps_completed": [], "total_duration_sec": duration})

        out = mute_mod.mute(tmp, dialog, _cfg(max_per_filter=50), log)

        state = utils.read_job(tmp)
        assert "5_mute" in state["steps_completed"]
        assert state["mute"]["muted_intervals"] == n_intervals
        assert state["mute"]["volume_filters"] == 3                  # ceil(150 / 50)
        assert state["mute"]["max_intervals_per_filter"] == 50

        sr, src = _read_pcm(dialog)
        sr2, dst = _read_pcm(out)
        assert sr == sr2 and len(src) == len(dst)

        # Sample the middle of every muted span and of every gap. Timeline
        # enable= works per audio frame (tens of ms), so edges are fuzzy;
        # the middles are 150 ms / 250 ms clear of any edge, well beyond one
        # frame, and are what proves every batch of filters took effect.
        half = 500
        for i, (s, e) in enumerate(spans):
            mid = int((s + e) / 2 * sr) * 2
            assert not any(dst[mid - half:mid + half]), f"interval {i} was not muted"
            gap_mid = int((e + (period - width) / 2) * sr) * 2
            assert dst[gap_mid - half:gap_mid + half] == src[gap_mid - half:gap_mid + half], f"gap {i} was altered"
            assert any(dst[gap_mid - half:gap_mid + half]), f"gap {i} is silent"
        # Before the first and after the last interval: untouched.
        assert dst[:int(0.9 * sr) * 2] == src[:int(0.9 * sr) * 2]
        tail = int((spans[-1][1] + 0.5) * sr) * 2
        assert dst[tail:] == src[tail:]
    finally:
        shutil.rmtree(tmp)


def test_a_bad_setting_fails_before_any_ffmpeg_work():
    tmp = Path(tempfile.mkdtemp())
    try:
        dialog = tmp / "dialog.wav"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "sine=d=2", "-ac", "2", "-c:a", "pcm_s16le", str(dialog)], check=True)
        (tmp / "matches.json").write_text(json.dumps({"matches": []}))
        utils.write_job(tmp, {"job_id": "t", "steps_completed": [], "total_duration_sec": 2.0})
        try:
            mute_mod.mute(tmp, dialog, _cfg(max_per_filter=101), log)
        except utils.ConfigError:
            assert not (tmp / "dialog_censored.wav").exists()
            assert "5_mute" not in utils.read_job(tmp)["steps_completed"]
            return
        raise AssertionError("101 should have been rejected")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    for fn in [
        test_chunking_splits_at_the_limit_and_keeps_every_interval_once,
        test_at_or_under_the_limit_is_a_single_filter,
        test_max_per_filter_below_one_is_rejected,
        test_setting_validation,
        test_mute_with_more_than_100_intervals_end_to_end,
        test_a_bad_setting_fails_before_any_ffmpeg_work,
    ]:
        _run(fn)
    print("\nALL TESTS PASSED")
