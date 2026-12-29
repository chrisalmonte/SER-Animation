# Speech Emotion & Viseme Keyframe CLI

A CLI and client pipeline for automatic facial animation. It takes a single-speaker speech WAV file and a transcript and exports time-aligned keyframe JSON files for emotion states (with intensity) and visemes.

> **Note on Model Weights:** Trained model weights and LoRA adapters are not included in this repository due to dataset licensing restrictions.

---

## Components

1. **Local FastAPI Server (`init_model.py`):** Loads the speech emotion recognition model (WavLM-Base+ with LoRA adapters), task heads, and forced alignment components.

2. **CLI Client (`request.py`):** Reads and resamples input audio to 16 kHz, optionally applies Silero VAD trimming, sends requests to the local server for emotion inference and/or Bournemouth Forced Alignment (BFA) and saves JSON keyframes, plots, and logs to `output/<filename>/`.

---

## Usage

### 1. Start the FastAPI server

Initialize the local server:

```bash
python init_model.py
```

### 2. Run `request.py` for inference

Request inference for an audio file (`-f` / `--file`) along with the desired configuration flags:

```bash
python request.py -f "wav_file.wav" [flags]
```

#### Examples

* **Emotion keyframes only:**
  ```bash
  python request.py -f "speech.wav" -e
  ```

* **Lip-sync (viseme) keyframes with a transcript:**
  ```bash
  python request.py -f "speech.wav" -l "Dogs are sitting by the door."
  ```

* **Both emotion and lip-sync with Voice Activity Detection (VAD) trimming:**
  ```bash
  python request.py -f "speech.wav" -v "Dogs are sitting by the door."
  ```

* **Update windowing settings:**
  ```bash
  python request.py -c -w 1.0 -s 0.5 -t hann
  ```

* **Print current configuration:**
  ```bash
  python request.py -p
  ```

---

## CLI Flags

| Short | Long | Description |
| :--- | :--- | :--- |
| `-f` | `--file <path>` | Path to the input `.wav` audio file. |
| `-e` | `--emotion` | Run speech emotion recognition and export emotion keyframes. |
| `-l` | `--lip_sync <transcript>` | Run forced alignment using the provided transcript and export viseme keyframes. |
| `-v` | `--voice_activity <transcript>` | Enable both emotion and lip-sync inference, restricting emotion inference to detected speech segments (Silero VAD) with trail trimming. |
| `-c` | `--config` | Update configuration. |
| `-p` | `--print_config` | Print current configuration. |
| `-w` | `--window_size <float>` | Set the analysis window size in seconds. |
| `-s` | `--stride <float>` | Set the stride size between windows in seconds. |
| `-t` | `--window_type <str>` | Set the window librosa function name (e.g., `hann`, `blackman`). |
| `-b` | `--batch_size <int>` | Set amount of windows analyzed at once (only affects inference speed). |
| `-r` | `--remainder_cutoff <float>` | Set the threshold for handling trailing audio shorter than a full window. |
| `-x` | `--skip_log` | Disable saving log files. |

---

## Outputs

Results are saved under `output/<audio_filename>/` and include:

* **Emotion JSONs:** `<filename>_emo.json` and `<filename>_emo_reg.json` (regularized emotion values).
* **Viseme JSON:** `<filename>_vis.json` (mapped to Preston Blair viseme properties).
* **Plots & Audio:** Waveform, emotion class, and activation plots, and a copy of the input audio (and `<filename>_trimmed.wav` when VAD trimming is used).
* **Logs:** Inference logs configuration used.
