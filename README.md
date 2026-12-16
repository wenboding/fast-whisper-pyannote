# Fast speaker-attributed transcription: pipeline and modified pyannote community-1

Faster speaker-attributed transcription (who said what) without retraining any model: a pipeline built on batched
faster-whisper, and a fork of pyannote `speaker-diarization-community-1` with a faster inference path and the same
output. The experiment records behind the measured numbers are included.

User names and local folders were removed from the experiment records; the paths that remain in them are relative to
the research workspace.

## The code

Three folders, side by side:

| folder | content |
|---|---|
| [`whisper-pyannote-fastid/`](whisper-pyannote-fastid) | **The pipeline** (`wpf` package): batched faster-whisper over cut points that cover the whole file, diarization, word-to-speaker assignment and optional speaker identification, with the evaluation protocol, scorer, baselines and tests. Start with its [README](whisper-pyannote-fastid/README.md). |
| [`pyannote-audio-fastid/`](pyannote-audio-fastid) | **The diarizer**: our fork of pyannote.audio 4.0.7 with a faster inference path for `speaker-diarization-community-1` and the same output. It can be used on its own; see [README_FASTID.md](pyannote-audio-fastid/README_FASTID.md). This is a source snapshot without git history. |
| [`experiments/`](experiments) | **The experiment records** that the result tables are generated from. |

## Install

The pipeline needs the fork. From the repository root (Python 3.11, CUDA 12.8):

```bash
pip install torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r whisper-pyannote-fastid/requirements.txt
pip install -r pyannote-audio-fastid/requirements.txt
# the fork is a snapshot without git metadata, so its version is given by hand
SETUPTOOLS_SCM_PRETEND_VERSION=4.0.7 pip install --no-deps -e pyannote-audio-fastid
```

Models, data preparation, the command line and the benchmark protocol are described in
[`whisper-pyannote-fastid/README.md`](whisper-pyannote-fastid/README.md).

## Rebuild the result tables from the records

```bash
cd whisper-pyannote-fastid
python paper/make_tables.py --style aaai --experiments ../experiments --out outputs/tables
```

## Tests

```bash
cd whisper-pyannote-fastid && python -m pytest -q tests/     # CPU only, no model weights needed
```

## Licences

The pipeline and the fork are MIT-licensed (`whisper-pyannote-fastid/LICENSE`, `pyannote-audio-fastid/LICENSE`; the
fork keeps the upstream notice). The calibration files in `whisper-pyannote-fastid/calib/` are CC-BY-SA-4.0, as stated
in the pipeline README.
