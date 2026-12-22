"""
profanity-hush — Step 5: mute dialog stem

Reads the word-list matches already flagged by Step 4b's flag phase
(matches.json) and, if present, the human review overrides (review.json),
then builds ffmpeg `volume` filter(s) that silence every approved
interval in the dialog stem.

This step deliberately does NOT call steps/matching.py or re-scan the
transcript. Step 4b's flag phase (steps/review.py:flag()) is the pipeline's
one and only find_matches() call (see design doc §4) — Step 5 only ever
consumes its persisted output. That means a word a human approved (or
rejected) during Step 4b's review phase is, by construction, exactly what
Step 5 acts on; there is no second scan that could ever disagree with the
first about what counts as a match.

Input  : matches.json (Step 4b flag phase, always present), review.json
         (Step 4b review phase, present only for interactive runs that had
         at least one candidate), dialog.wav
Output : dialog_censored.wav, censor_log.json

dialog.wav may have been sitting untouched since Step 2b (merge_audio)
wrote it -- often long enough for a whole correction re-run's worth of
Steps 1a-4b to be skipped entirely -- so it's re-verified against the
duration and hash steps/merge.py's merge_audio() recorded at that time
before this step actually reads it (utils.verify_stem_before_reuse()).
A mismatch raises rather than silently regenerating anything: unlike
this pipeline's other integrity checks, there's no cheap fix here, since
dialog.wav's only source is Step 2's Demucs separation. See that
function's own docstring.

Logic:
  1. Load matches.json (this is the *only* source of candidate matches —
     never recomputed).
  2. If review.json exists: drop every match whose word_index has a "skip"
     override; add one interval per "add" override (these never came from
     matches.json at all -- they're the reviewer's manual corrections,
     already fully formed with their own start/end). Without review.json
     (unattended mode, or an interactive run with zero candidates), every
     match from step 1 is muted as-is.
  3. Pad every remaining interval by censoring.padding_ms on each side.
  4. Merge overlapping/touching padded intervals.
  5. method: mute (v1's only implemented method) -- build ffmpeg `volume`
     filter(s). Each filter silences up to censoring.max_intervals_per_filter
     intervals:
       volume=enable='between(t,s1,e1)+between(t,s2,e2)+...':volume=0
     When there are more merged intervals than that, they are split across
     several such filters chained with commas inside the SAME single ffmpeg
     run -- see _build_mute_filter() for why one big expression can't be
     used. The output is sample-for-sample identical either way.
     method: beep -- not yet implemented in v1 (Phase 4 polish item; see
     design doc §10) -- raises a clear, actionable error rather than
     silently falling back to mute or producing an output that's actually
     muted but labeled as beeped.
  6. Write censor_log.json with every individual muted word/addition (both
     raw and padded timestamps, each with a media-player-friendly
     start_hms/end_hms/padded_start_hms/padded_end_hms companion -- see
     utils.fmt_timestamp()) -- a finer-grained record than the merged
     ffmpeg intervals, useful for review and for the future correction
     workflow (§13.4).
  7. Persist both filenames to job.json's "mute" block ("files":
     {"dialog_censored", "censor_log"}), alongside the method/padding/
     candidate stats it already recorded (plus how many volume filters the
     intervals were split across, and the per-filter limit in effect), plus
     dialog_censored.wav's own duration + sha256 (dialog_censored_sha256) --
     the write-time half of the same integrity check dialog.wav gets on the
     way in (see utils.verify_and_hash_before_publish()), so
     steps/recombine.py can verify dialog_censored.wav wasn't corrupted or
     replaced if it's consumed much later via --redo-step 6_recombine
     (which cascades forward to 6b_encode/7_mux but does not itself touch
     5_mute, so dialog_censored.wav may be old at that point even though
     this run is fresh).

If zero intervals remain after overrides (no candidates were flagged, or
every candidate was rejected), dialog_censored.wav is a plain copy of
dialog.wav and a warning is logged.

Intermediate cleanup:
  dialog.wav (the uncensored stem) is fully consumed once
  dialog_censored.wav exists -- nothing downstream *within this run*
  needs it again. But unlike per-segment intermediates (which are
  genuinely useless once consolidated), dialog.wav is the one artifact
  that makes a future correction cheap: re-running Step 5 with
  an edited review.json (rejecting a false positive, adding a missed
  word) only needs dialog.wav -- never Step 2's ~hour-plus Demucs
  separation again. So dialog.wav is governed by its own setting,
  output.keep_correction_artifacts (default true), independent of the
  broader output.keep_intermediates (default false, governs the
  per-segment files and dialog_censored.wav/audio_censored.wav, none of
  which help a future correction since they're either fully superseded
  or trivially cheap to regenerate from dialog.wav). dialog.wav is
  deleted only if *both* settings are false. pipeline.py's --skip-index /
  --add-interval / --redo-review correction mode (see pipeline.py and
  steps/review.py's apply_corrections()) depends on dialog.wav still
  being on disk; if it was deleted, Step 5 fails with a clear error
  rather than silently regenerating it via a full re-separation. See
  design doc §6 and §13.4.
"""

import json
import logging
import shutil
from pathlib import Path
from typing import Optional

from utils import (
    ConfigError,
    cfg_get,
    fmt_size,
    fmt_timestamp,
    keep_intermediate,
    mark_step_done,
    read_job,
    run_cmd,
    step_logger,
    verify_and_hash_before_publish,
    verify_stem_before_reuse,
    write_job,
)


# Hard ceiling for censoring.max_intervals_per_filter. ffmpeg's expression
# parser (libavutil/eval.c, used for EVERY filter's enable= option) refuses
# an expression tree deeper than MAX_DEPTH = 100 -- a compile-time constant,
# not something any ffmpeg option or environment variable can change. The
# cap was added in the 7.1 branch at 7.1.4 (the python:3.11-slim image's
# Debian suite shipped 7.1.5), and older builds have no cap at all, which is
# how this stayed invisible until a film produced more than 100 merged
# intervals. "between(...)+between(...)+..." is a left-leaning tree that
# nests one level per term, so 100 terms is the most one expression can
# hold; the 101st makes the parser return an error that libavfilter reports
# as the misleading "Cannot allocate memory" (exit 244 / ENOMEM). Verified
# directly against the n7.1.5 parser: 100 terms parse, 101 do not.
_EXPR_MAX_TERMS = 100


def max_intervals_per_filter(cfg: dict) -> int:
    """
    Resolve and validate censoring.max_intervals_per_filter: how many
    between() terms _build_mute_filter() packs into one volume filter.

    Must be an integer in [1, _EXPR_MAX_TERMS]. Lower is always safe (it
    just means more chained filters); above the ceiling would reintroduce
    the ffmpeg failure described at _EXPR_MAX_TERMS. A bool is rejected
    explicitly (YAML `true` would otherwise pass an isinstance(int) check
    as 1), as is a float like 50.0 -- an interval count is a whole number.
    """
    value = cfg_get(cfg, "censoring", "max_intervals_per_filter")
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _EXPR_MAX_TERMS:
        raise ConfigError(
            f"censoring.max_intervals_per_filter must be a whole number from "
            f"1 to {_EXPR_MAX_TERMS} (ffmpeg's expression parser can't hold "
            f"more than {_EXPR_MAX_TERMS} terms in one filter), got {value!r}."
        )
    return value


def validate_mute_config(cfg: dict) -> None:
    """
    Fail-fast check of this step's own settings, for pipeline.py's startup
    validation (next to validate_hush_config()/validate_alignment_engines()),
    so a bad value is reported in the first second of a run rather than at
    Step 5, hours in. mute() calls the same check itself as a safety net.
    """
    max_intervals_per_filter(cfg)


def mute(
    job_dir: Path,
    dialog_path: Path,
    cfg: dict,
    log: Optional[logging.LoggerAdapter] = None,
) -> Path:
    """
    Step 5: mute every approved interval in the dialog stem.

    Returns the path to dialog_censored.wav.
    """
    if log is None:
        log = step_logger("mute")

    state          = read_job(job_dir)
    done           = state.get("steps_completed", [])
    censored_out   = job_dir / "dialog_censored.wav"
    censor_log_out = job_dir / "censor_log.json"

    if "5_mute" in done:
        log.info("Step 5 — ↩  already complete; re-using %s.", censored_out.name)
        if not censor_log_out.exists():
            raise RuntimeError(
                f"Step 5 is marked complete but {censor_log_out} is missing.  "
                "Delete the job directory and re-run from scratch."
            )
        if "6_recombine" not in done and not censored_out.exists():
            raise RuntimeError(
                f"Step 5 is marked complete but {censored_out} is missing, and "
                "Step 6 (recombine) hasn't run yet to explain its absence.  "
                "Delete the job directory and re-run from scratch."
            )
        return censored_out

    matches_path = job_dir / "matches.json"
    if not matches_path.exists():
        raise RuntimeError(
            f"Step 5: {matches_path} not found — did Step 4b's flag phase "
            "complete?  Step 5 never scans the transcript itself; it only "
            "consumes Step 4b's matches.json (see design doc §4)."
        )
    if not dialog_path.exists():
        raise RuntimeError(
            f"Step 5: dialog stem not found at {dialog_path} — did Step 2b "
            "(merge_audio) complete?"
        )
    # dialog_sha256 now lives under state["merge_audio"] (Step 2b) rather
    # than state["merge"] -- the latter is now transcript-only (Step 3b);
    # see steps/merge.py's own module docstring for the full split.
    merge_audio_info = state.get("merge_audio", {})
    total_sec  = float(state.get("total_duration_sec", 0.0))
    verify_stem_before_reuse(
        dialog_path,
        total_sec,
        merge_audio_info.get("dialog_sha256"),
        log,
        label="dialog.wav",
        written_by="Step 2b (merge_audio)",
    )

    method     = cfg_get(cfg, "censoring", "method")
    padding_ms = float(cfg_get(cfg, "censoring", "padding_ms"))
    max_per_filter = max_intervals_per_filter(cfg)

    log.info("Step 5 — mute dialog stem  (method=%s, padding=%.0fms)", method, padding_ms)

    matches_data = json.loads(matches_path.read_text())
    matches = matches_data.get("matches", [])
    log.info("  Loaded %d flagged match(es) from Step 4b.", len(matches))

    review_path = job_dir / "review.json"
    intervals, log_entries, n_skipped, n_added = _resolve_intervals(
        matches, review_path, padding_ms, log,
    )

    n_filters = 0
    if not intervals:
        log.warning("  No intervals to mute — copying dialog.wav unmodified.")
        shutil.copyfile(dialog_path, censored_out)
        merged: list[tuple[float, float]] = []
    else:
        merged = _merge_intervals(intervals)
        log.info("  %d raw interval(s) → %d after merging overlaps.", len(intervals), len(merged))

        if method == "mute":
            audio_filter, n_filters = _build_mute_filter(merged, max_per_filter)
            if n_filters > 1:
                log.info(
                    "  %d interval(s) split across %d chained volume filter(s) "
                    "(at most %d each -- ffmpeg's expression parser can't hold "
                    "more than %d terms in one).",
                    len(merged), n_filters, max_per_filter, _EXPR_MAX_TERMS,
                )
            run_cmd(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-y", "-i", str(dialog_path),
                    "-af", audio_filter,
                    "-c:a", "pcm_s16le",
                    str(censored_out),
                ],
                log,
            )
            log.info(
                "  ✓  dialog_censored.wav  (%s)  %d muted interval(s)",
                fmt_size(censored_out), len(merged),
            )
        elif method == "beep":
            raise RuntimeError(
                "censoring.method: beep is not implemented yet in v1 — see design "
                "doc §10, Phase 4 (\"Beep replacement mode\"). Set censoring.method: "
                "mute in config.yaml to proceed."
            )
        else:
            raise RuntimeError(
                f"Step 5: unknown censoring.method '{method}' (expected 'mute' or 'beep')."
            )

    censor_log_out.write_text(json.dumps({"entries": log_entries}, indent=2, ensure_ascii=False))

    censored_hash = verify_and_hash_before_publish(
        censored_out, "dialog_censored.wav", total_sec, log,
    )

    if not keep_intermediate(cfg, correction_artifact=True):
        _unlink_if(dialog_path, log)

    state = read_job(job_dir)
    state["mute"] = {
        "method":          method,
        "padding_ms":      padding_ms,
        "candidates":      len(matches),
        "skipped":         n_skipped,
        "added":           n_added,
        "muted_intervals": len(merged),
        "volume_filters":  n_filters,
        "max_intervals_per_filter": max_per_filter,
        "files": {
            "dialog_censored": censored_out.name,
            "censor_log":      censor_log_out.name,
        },
        "dialog_censored_sha256": censored_hash,
    }
    write_job(job_dir, state)
    mark_step_done(job_dir, "5_mute")

    log.info("  ✓  Step 5 complete.  %d muted interval(s) logged to censor_log.json.", len(log_entries))
    return censored_out


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_mute_filter(
    merged: list[tuple[float, float]],
    max_per_filter: int,
) -> tuple[str, int]:
    """
    Build the ffmpeg -af string that silences every interval in `merged`,
    as one `volume` filter per batch of at most max_per_filter intervals,
    chained with commas:

      volume=enable='between(t,s1,e1)+...+between(t,sN,eN)':volume=0,
      volume=enable='between(t,sN+1,eN+1)+...':volume=0, ...

    Why not one filter with every interval in a single enable= expression
    (what this step did originally): see _EXPR_MAX_TERMS -- ffmpeg's
    expression parser caps tree depth at 100, so one expression holds at
    most 100 between() terms, and a film with more merged intervals than
    that failed Step 5 outright on ffmpeg >= 7.1.4.

    Chaining stays within ONE ffmpeg run (not one run per batch), so the
    audio is decoded and written once. A volume filter outside its enable=
    window passes frames through untouched, and the batches are disjoint,
    so every sample is either silenced by exactly one filter or left
    exactly as it was -- verified byte-identical to the single-expression
    form (on an ffmpeg old enough to accept it) for batch sizes 10/25/50.

    `merged` must already be sorted/merged (see _merge_intervals()); batches
    are taken in order, but correctness doesn't depend on that -- every
    interval lands in exactly one batch either way.

    Returns (filter_string, number_of_filters). `merged` must be non-empty.
    """
    if max_per_filter < 1:
        raise ValueError(f"max_per_filter must be >= 1, got {max_per_filter}")

    filters = []
    for i in range(0, len(merged), max_per_filter):
        batch = merged[i:i + max_per_filter]
        expr = "+".join(f"between(t,{s:.4f},{e:.4f})" for s, e in batch)
        filters.append(f"volume=enable='{expr}':volume=0")
    return ",".join(filters), len(filters)


def _resolve_intervals(
    matches: list[dict],
    review_path: Path,
    padding_ms: float,
    log: logging.LoggerAdapter,
) -> tuple[list[tuple[float, float]], list[dict], int, int]:
    skip_indices: set = set()
    add_overrides: list[dict] = []

    if review_path.exists():
        review_data = json.loads(review_path.read_text())
        for ov in review_data.get("overrides", []):
            if ov.get("action") == "skip":
                skip_indices.add(ov["word_index"])
            elif ov.get("action") == "add":
                add_overrides.append(ov)
        log.info(
            "  Applying review.json: %d skip override(s), %d add override(s).",
            len(skip_indices), len(add_overrides),
        )
    else:
        log.info(
            "  No review.json found — using all %d flagged match(es) as-is "
            "(unattended mode, or an interactive run with no candidates).",
            len(matches),
        )

    pad = padding_ms / 1000.0
    intervals: list[tuple[float, float]] = []
    log_entries: list[dict] = []

    for m in matches:
        if m["word_index"] in skip_indices:
            continue
        start, end = float(m["start"]), float(m["end"])
        p_start, p_end = max(0.0, start - pad), end + pad
        intervals.append((p_start, p_end))
        log_entries.append({
            "source":         "matched",
            "word":           m.get("matched_text"),
            "entry":          m.get("entry"),
            "word_index":     m.get("word_index"),
            "start":          round(start, 4),
            "start_hms":      fmt_timestamp(start),
            "end":            round(end, 4),
            "end_hms":        fmt_timestamp(end),
            "padded_start":   round(p_start, 4),
            "padded_start_hms": fmt_timestamp(p_start),
            "padded_end":     round(p_end, 4),
            "padded_end_hms": fmt_timestamp(p_end),
            "score":          m.get("score"),
        })

    for ov in add_overrides:
        start, end = float(ov["start"]), float(ov["end"])
        p_start, p_end = max(0.0, start - pad), end + pad
        intervals.append((p_start, p_end))
        log_entries.append({
            "source":         "review_add",
            "word":           ov.get("text"),
            "entry":          None,
            "word_index":     ov.get("word_index"),
            "start":          round(start, 4),
            "start_hms":      fmt_timestamp(start),
            "end":            round(end, 4),
            "end_hms":        fmt_timestamp(end),
            "padded_start":   round(p_start, 4),
            "padded_start_hms": fmt_timestamp(p_start),
            "padded_end":     round(p_end, 4),
            "padded_end_hms": fmt_timestamp(p_end),
            "score":          None,
        })

    intervals.sort(key=lambda iv: round(iv[0], 4))
    log_entries.sort(key=lambda e: e["padded_start"])

    return intervals, log_entries, len(skip_indices), len(add_overrides)


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _unlink_if(path: Path, log: logging.LoggerAdapter) -> None:
    """Delete a file if it exists; no-op and no error if absent."""
    if path.exists():
        path.unlink()
        log.debug("  Removed intermediate: %s", path.name)
