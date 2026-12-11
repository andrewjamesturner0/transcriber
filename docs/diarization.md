# Speaker Diarization Pipeline

How a diarised job combines word timings and pyannote speaker turns into a
speaker-labelled transcript. Code: `lib/transcript-timing.js` (word timing)
and `lib/diarize-merge.js` (speaker assignment), called from
`lib/transcription-runner.js`.

## Pipeline

```
media -> FFmpeg (16 kHz mono WAV)
      -> whisper-cli --output-json-full [--dtw <preset> --no-flash-attn]
      -> lib/align.py             (Whisper jobs, by default)
      -> lib/diarize.py           (pyannote Community-1, offline)
      -> normalise word timing -> assign speakers -> formatted text
```

Cohere Transcribe 2 and Nano, Parakeet v3 and 110M, Nemotron and MedASR
use their own word timestamps. The native worker unloads its model before
pyannote runs. Models that return plain text alone cannot use this path.
The WAV is shared, so all steps use the same clock.

## Word timing (`lib/transcript-timing.js`)

Every word gets one declared timing source:

| `timingSource` | `timingQuality` | Meaning |
| --- | --- | --- |
| `forced` | `measured` / `interpolated` | Matched to the audio by the aligner (the Whisper default). `interpolated` means the aligner placed the word between matched characters but recognised none of its own (digits, symbols), so it has no score |
| `dtw` | `anchor` | Whisper DTW anchor (`t_dtw * 10` ms) of the word's first token: an estimated onset, not a measured span. The end is the next word's anchor |
| `token` | `estimated` | Whisper's ordinary token offsets |
| `segment` | `segment` | Only the Whisper segment interval is valid |
| `model` | `estimated` | Word timestamps returned by the transcribe.cpp model |
| `none` | `missing` | No usable time; the word is labelled Unknown |

Invalid values (negative, non-finite, reversed, `-1`) are rejected and the
next source is used; `timingFallback` records why. Zero is a valid time.
Recognised text and word order are never changed.

Forced alignment is the default for Whisper speaker labelling in the app
and on the CLI. Ordinary Whisper token timing is used when alignment fails
or has no model for the job's language, and with the evaluation-only CLI
option `--alignment whisper`. CLI `--dtw` (with `--alignment whisper`) opts in to
experimental DTW timing, which needs flash attention off (`--no-flash-attn`);
whisper.cpp otherwise disables DTW silently. Turning flash attention off can change the
recognised text. Forced-alignment jobs therefore run Whisper without DTW.

## Speaker assignment (`lib/diarize-merge.js`)

Speaker intervals are half-open `[start, end)`. Each word is assigned from
one point: the DTW anchor for DTW words, otherwise the span midpoint.

- `supported`: the point lies in one speaker's interval (or, if it falls in
  a gap, the word span overlaps one speaker most).
- `ambiguous`: the point lies in two or more speakers' intervals (overlap in
  the regular timeline). The previous word's speaker is kept if it is a
  candidate; all candidates are recorded.
- `gap-filled`: in a gap, strictly less than `gapFillMaxMs` (5 s) from a speaker.
- `unknown`: no timing, or at least 5 s from any speaker.

When pyannote returns an exclusive timeline it decides the speaker; the
regular timeline only adds `overlapSpeakers` evidence. Consecutive words
with the same label form a block. Nothing rewrites a word afterwards: there
is no segment absorption, boundary snapping, smoothing or short-block
merging, so short replies and Unknown survive. Interval searches preserve the
normalised timeline order and tie rules, even when word times go backwards;
`scripts/test-merge.js` compares complete results against a frozen scan-based
reference. `scripts/benchmark-merge.js --runs 7 --compare-reference` measures
synthetic workloads without recordings or models.

## Output

- Text: `[N speakers detected]` then `[Speaker N] text` blocks (unchanged
  format; `mergeTranscriptWithDiarization` returns it).
- GUI results keep canonical `text` plus a versioned `transcript` object with
  kind, blocks, speakers, attribution, alignment status and warnings. The GUI
  draws speaker blocks from this structure, preserves Unknown, and keeps the
  canonical text for copy/save. A plain transcript that happens to contain
  speaker-like text does not become a labelled result.
- CLI JSON (`--format json`): `whisper`, `diarize` (regular timeline) and
  `merged` as before, plus `diarizeExclusive`, `diarizeInfo` (model,
  versions, device) and `speakerAttribution` (per-word timing, speaker,
  assignment and evidence, DTW status and alignment status).

transcribe.cpp JSON keeps the original native result and adds the speaker
fields, with the labelled text in `merged`. If diarisation fails during
inference or native word timing misses part of the transcript, the job
returns the plain transcript. Whisper JSON falls back to `text` only.
transcribe.cpp JSON retains its original result and includes a warning. CLI readiness failures exit before
transcription. If alignment fails, words keep Whisper timing and the job says so once.
GUI results retain both alignment and speaker-labelling fallback warnings after
the batch, along with any per-file errors.

## Debugging

Set `DIARIZE_DEBUG=1` for a one-line summary on stderr. Regression tests:
`scripts/test-transcript-timing.js`, `scripts/test-merge.js`,
`scripts/test-transcription-runner.js`.
