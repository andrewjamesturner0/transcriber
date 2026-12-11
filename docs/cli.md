# Transcriber CLI

The CLI uses the same local transcription pipeline as the desktop app. FFmpeg converts the input to 16 kHz mono WAV. The chosen model runs in whisper.cpp or transcribe.cpp. Whisper models can use pyannote for optional speaker labelling. The CLI runs without opening a window.

The CLI is an in-repo entry point. After cloning and preparing the platform binaries and your chosen model (see [DEVELOPMENT.md](../DEVELOPMENT.md)), invoke it as:

```
node cli.js <subcommand> [options]
```

On Linux the shebang lets you also run it as `./cli.js <subcommand>`.

## Synopsis

```
node cli.js transcribe <file> [options]
node cli.js download-model <id> [options]
node cli.js list-models [--json]
node cli.js gpu-status [--json]
```

Every subcommand accepts `--help` / `-h`. Help succeeds without probing models or binaries, but unknown flags still produce an error even when help is present.

## Output and exit-code contract

- Transcript output (txt or json) is written to **stdout**, with nothing else mixed in.
- Progress messages (the same human-readable lines the GUI shows) go to **stderr**, one per line. Pass `--quiet` to suppress.
- Errors always go to stderr.
- Exit code `0` on success, non-zero on any failure, `130` for SIGINT (Ctrl+C).

The CLI does not read or write the GUI's `settings.json`; all configuration comes from flags and environment variables.

## Subcommands

### transcribe

Run the full pipeline on one input audio or video file.

| Flag | Default | Description |
|---|---|---|
| `--model <id>` | `tiny.en` | Model ID from `list-models`. |
| `--backend auto\|cpu\|vulkan` | `auto` | Local inference backend. `auto` probes Vulkan and falls back to CPU. `cpu` skips the GPU probe entirely. |
| `--job-mode transcribe\|translate` | `transcribe` | Selected models support translation. Speaker labelling is only available in transcription mode. |
| `--source-language <id>` | model default | Source language or `auto`, depending on the model. |
| `--target-language <id>` | none | Target language for translation. |
| `--format txt\|json` | `txt` | Output format. Whisper JSON includes speaker labels when requested and available. transcribe.cpp JSON includes the model, engine, backend and any timings returned by the model. |
| `--output <path>` | stdout | Write output to a file instead of stdout. |
| `--diarize` | off | Label speakers with Community-1. Whisper uses word alignment by default; supported transcribe.cpp models use native word timestamps. Requires Python 3.10 to 3.13, the pinned packages and the prepared local models (see [the setup guide](diarization-setup.md)). Inference needs no token. |
| `--alignment forced\|whisper` | `forced` with `--diarize` | Evaluation only. Word timing for speaker assignment: `forced` matches the existing words to the audio; `whisper` skips alignment and uses Whisper's own word timing. Requires `--diarize`. |
| `--dtw` | off | Evaluation only. Opt in to experimental DTW timing. Needs `--diarize` and `--alignment whisper`; disables flash attention and can change recognised text. |
| `--anti-corruption` | off | Enable anti-corruption sampling flags (helps with repeating-line hallucinations). |
| `--hf-token <token>` | unused | Accepted for old scripts, but ignored. Use `HF_TOKEN` only with `scripts/setup-diarization.py` to download the speaker model. |
| `--num-speakers <n>` | auto | Hint the diariser to expect exactly n speakers. |
| `--quiet` | off | Suppress progress output on stderr. Errors still appear. |
| `-h`, `--help` | | Print help text and exit 0. |

The default language comes from the model. Cohere Transcribe 2 and Nano can detect the language and return word timestamps. The March 2026 Cohere model and Canary require `--source-language`. Run those models from the CLI. The desktop dropdown lists models that can transcribe without a language choice. Gated models appear there after download into the desktop model folder.

```bash
node cli.js download-model cohere-transcribe-2.0-nano
node cli.js transcribe interview.wav --model cohere-transcribe-2.0-nano --format json
```

Capability detection is lazy:

- `--backend cpu` skips the Whisper GPU probe. For transcribe.cpp models, `auto` and `vulkan` try Vulkan in the worker and fall back to CPU when Vulkan is unavailable.
- The Python/pyannote probe runs only when `--diarize` is set.
- Alignment readiness is checked for Whisper jobs when alignment is on (the Whisper `--diarize` default). For English-only Whisper models a missing English alignment model stops the run. For multilingual models only the packages are checked first, because the language is known only after Whisper runs; if that language's alignment model is missing, the job reports it and uses Whisper timing.
- The DTW probe runs on the diarisation path and checks each executable for both `--dtw` and `--no-flash-attn`. Ordinary timing keeps flash attention by default. Only explicit `--dtw` enables DTW; it cannot be combined with forced alignment.

Pressing Ctrl+C cancels capability checks or the in-flight pipeline, waits for child-process cleanup, removes the job's temporary WAV/JSON directory and exits 130. On POSIX systems cancellation targets the process group, with a five-second grace period and two seconds for forced termination; Windows uses `taskkill /T /F`. A second Ctrl+C is ignored. Native Windows process-tree checks still need to pass in Windows CI.

The CLI is single-file in v1. Multi-file input is not supported; use a shell loop:

```bash
for f in recordings/*.wav; do
  node cli.js transcribe "$f" --model small.en --output "transcripts/$(basename "$f" .wav).txt"
done
```

### download-model

Fetch a model from Hugging Face into the repository's `models/` folder. Set `TRANSCRIBER_MODEL_DIR` to use another folder, such as the desktop app's writable model folder. Set `HF_TOKEN` after requesting Hugging Face access if the model is gated. A nonempty existing model is a no-op; a zero-length file is unavailable and can be replaced. Downloads follow HTTPS redirects, reject failed/empty/truncated responses, and install through a unique temporary file only after the transfer finishes. A failed or cancelled transfer does not become a model. Downloads for transcribe.cpp models must match the SHA-256 recorded in the catalogue. Ctrl+C cleans the partial transfer and exits 130.

| Flag | Default | Description |
|---|---|---|
| `--quiet` | off | Suppress the progress percentage on stderr. |
| `-h`, `--help` | | Print help text and exit 0. |

There is no `--force` flag. To re-download, delete the model file first.

### list-models

List the models and show their engine, validation status and whether they are already on disk. MOSS Transcribe-Diarize is deferred.

| Flag | Default | Description |
|---|---|---|
| `--json` | off | Emit machine-readable JSON instead of a human-readable table. |
| `-h`, `--help` | | Print help text and exit 0. |

### gpu-status

Probe and print the active backend, device name, available backends, and DTW support.

| Flag | Default | Description |
|---|---|---|
| `--json` | off | Emit machine-readable JSON. |
| `-h`, `--help` | | Print help text and exit 0. |

## Usage examples

Plain transcription, transcript to stdout:

```bash
node cli.js transcribe interview.mp3 --model small.en > interview.txt
```

JSON output with timestamps, no diarisation, written to a file:

```bash
node cli.js transcribe lecture.m4a --model medium.en --format json --output lecture.json
```

To label speakers with Whisper, download the speaker and alignment models
once, then transcribe offline. [Setup guide](diarization-setup.md)

```bash
HF_TOKEN=hf_xxx python scripts/setup-diarization.py --alignment
node cli.js transcribe panel.wav --diarize --num-speakers 4 --model medium.en > panel.txt
```

`--diarize` checks speaker model readiness before transcription. Whisper jobs
also check word alignment by default. For evaluation, `--alignment whisper`
uses Whisper's own word timing:

```bash
node cli.js transcribe panel.wav --model small.en --diarize --alignment whisper --format json --output panel-whisper-timing.json
```

Models with native word timing need only the speaker model:

```bash
HF_TOKEN=hf_xxx python scripts/setup-diarization.py
node cli.js transcribe panel.wav --model cohere-transcribe-2.0-nano --diarize --num-speakers 4 --format json
```

For Whisper, labelled JSON keeps `whisper`, `diarize` (regular timeline)
and `merged`, and adds `diarizeExclusive`, `diarizeInfo` and
`speakerAttribution`. The latter records word timing sources, speaker
assignment evidence, DTW status and requested/actual alignment status.
For transcribe.cpp, JSON keeps the original text and timestamps and adds
`merged`, the diarisation timelines, `diarizeInfo` and `speakerAttribution`.
[Pipeline output](diarization.md#output)

If alignment fails during inference, the job reports the failure and keeps
Whisper timing. If diarisation fails during inference, it returns plain text;
Whisper JSON falls back to a single `text` field. transcribe.cpp JSON keeps
its transcript and adds a warning. Missing
prerequisites detected before transcription produce a non-zero exit instead.
Neither alignment nor diarisation downloads missing models during a job.

To test DTW explicitly (after speaker setup):

```bash
node cli.js transcribe panel.wav --model small.en --diarize --alignment whisper --dtw --format json --output panel-dtw.json
```

DTW is off by default because disabling flash attention changed the recognised
text and omitted short clips in the first benchmark. Check coverage as well
as speaker error when comparing it with ordinary or forced timing.

Quiet batch loop, suppress per-file progress:

```bash
for f in queue/*.mp3; do
  node cli.js transcribe "$f" --quiet --model small.en --output "out/$(basename "$f" .mp3).txt"
done
```

GPU detection in CI:

```bash
node cli.js gpu-status --json
```

Download a model up front in an agent flow:

```bash
node cli.js list-models --json | jq -r '.[] | select(.id=="small.en") | .id' \
  | xargs -I{} node cli.js download-model {}
```

## Prerequisites

The CLI assumes the platform binaries and any required models are already present:

- `bin/<platform>/<backend>/whisper-cli[.exe]` for Whisper
- Node 22 or newer and the pinned dependencies from `npm ci` for transcribe.cpp
- `bin/<platform>/ffmpeg[.exe]`
- Repository `models/<filename>` for the chosen model (for example `models/ggml-small.en.bin`; see `lib/model-catalogue.js`). This is separate from the GUI's writable `app.getPath('userData')/models` folder; the GUI also falls back to its bundled `models/` files.

Run `scripts/setup.sh` on Linux, or follow the Windows-native setup in [DEVELOPMENT.md](../DEVELOPMENT.md#windows-native-build). `scripts/build.sh --skip-deps` verifies the existing bundled model and binary provenance before packaging; it does not fetch dependencies and refuses old caches with unknown identity. If a binary is missing, the CLI exits non-zero with an error naming the missing file. It does not fetch binaries itself.

Set `TRANSCRIBER_PYTHON` to an interpreter path to use a virtual environment. For speaker and alignment packages, cache setup and the setup-only Hugging Face token, see [diarization-setup.md](diarization-setup.md).
