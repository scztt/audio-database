# audio-db

Audio similarity search over large sound archives. Analyzes audio files with neural network models (VGGish, Mel spectrograms), builds FAISS indexes for fast nearest-neighbor search, and generates long-form interpolated audio pieces via the tidal compose/render pipeline.

## Install

### 1. Install uv

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Restart your terminal (or run `source ~/.bashrc` / `source ~/.zshrc`). `uv` handles Python versions, dependencies, and virtual environments — no other tools needed.

### 2. Install

```sh
uv tool install git+<repo-url>
```

This installs Python 3.13 (if needed), all dependencies (PyTorch, FAISS, librosa, etc), and puts `audio-db` on your PATH. First install takes a few minutes.

```sh
audio-db --help
```

To update to the latest version: `uv tool install --upgrade git+<repo-url>`.

## Usage

All commands below assume your sound files live under a root directory (e.g. `/path/to/sounds/`).

### Analyze audio files

Extracts VGGish and Mel features from every audio file, writes `.audiodb` sidecar files next to each audio file. When new files are added, just run the command again to analyze only the new files.

```sh
audio-db analyze /path/to/sounds/
```

### Build FAISS indexes

Collects all sidecar features into searchable FAISS database (stored in `/path/to/sounds/.audiodb/`). This is required when you add new files, before
you can render a score. Takes a minute or two for ~28K files.

*IMPORTANT*: 
Databases are stored in the root directory you point to. When searching or
rendering, you have to specify the same folder to find the files.
You can also build databases for sub-folders as well - pointing to the
subfolders will use only the files from that subfolder.

```sh
audio-db build-index /path/to/sounds/
```

### Browse the database

```sh
# List all files in the database
audio-db list --root /path/to/sounds/

# Pick a random file + time segment
audio-db shuffle --root /path/to/sounds/
```

### Search for similar sounds

```sh
# Single model
audio-db find-similar /path/to/sounds/some/file.wav -t 5.0 -k 10 --root /path/to/sounds/

# Fused search (VGGish + Mel combined)
audio-db search-fused /path/to/sounds/some/file.wav -t 5.0 -k 10 --root /path/to/sounds/
```

`-t` is the time offset in seconds into the file. `-k` is number of results.

### Interpolate between two sounds

```sh
audio-db interpolate \
  /path/to/sounds/a.wav 5.0 \
  /path/to/sounds/b.wav 10.0 \
  --steps 20 --root /path/to/sounds/
```

Finds a chain of similar sounds that morphs from A to B.

## Tidal: long-form audio generation

The tidal pipeline generates long (5-40+ minute) audio pieces by walking through the sound archive, blending grains with spectral (cepstral wipe) crossfades. You need to have run `analyze` and `build-index` first.

To get the example configs, clone the repo:

```sh
git clone <repo-url>
cd audio-database
```

### 1. Compose a score

Reads a YAML config describing the piece (anchors, tide, grain parameters), queries the database for a similarity pool, and writes a deterministic score.

```sh
audio-db tidal compose examples/tidal_config.yaml
```

Outputs `tidal_config_score.yaml`. The score captures all random decisions so rendering is reproducible.

### 2. Render audio

Reads the score, runs interpolation queries, and renders stereo audio with cepstral wipe blending.

```sh
audio-db tidal render tidal_config_score.yaml
```

Outputs a WAV file and a markdown log to the directory specified in the config. Rendering a 30-minute piece takes roughly 15-30 minutes.

### Config files

See `examples/tidal_config.yaml` for a fully-documented example config. The key sections are:

- **anchors** -- recurring "home" sounds that shape the piece's identity
- **tide** -- a slow oscillator controlling the mood (deep/layered vs fast/crisp)
- **grain_step / grain_overlap** -- how dense the texture is
- **blend_fft_size** -- FFT size for spectral crossfades (larger = smoother)
- **speed_range** -- pitch/speed variation per grain

Several example configs are included in `examples/`: `tidal_bathymetry.yaml` (40min deep immersion), `tidal_v2_drift.yaml` (slow tide), `tidal_v2_pulse.yaml` (rhythmic), etc.

## OSC server

For integration with SuperCollider or other OSC-capable tools:

```sh
audio-db run-server --root /path/to/sounds/ --port 57140
```

Or as a background LaunchAgent:

```sh
audio-db server start --root /path/to/sounds/
audio-db server status
audio-db server stop
```
