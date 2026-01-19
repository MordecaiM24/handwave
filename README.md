# Handwave

A real-time hand gesture-controlled audio stem mixer. Control music playback using your hands - spread your left hand to adjust volume, and raise fingers on your right hand to mute/unmute different stems (drums, bass, vocals, other).

## Features

- **Audio Stem Separation**: Automatically separates audio files into 4 stems (drums, bass, vocals, other) using Demucs
- **YouTube Support**: Download and process audio directly from YouTube URLs
- **Hand Gesture Control**:
  - **Left Hand**: Spread fingers to control master volume
  - **Right Hand**: Raise individual fingers to control stem muting
    - Thumb → Bass
    - Index → Vocals
    - Middle → Other
    - Pinky → Drums
- **Real-time Visualization**: See hand landmarks and gesture status overlaid on webcam feed
- **Live Audio Mixing**: Continuous streaming playback with real-time stem control

## Requirements

- Python 3.13+
- Webcam
- FFmpeg (for audio processing)
- macOS (uses MPS for GPU acceleration, but can be modified for other platforms)

## Installation

1. Clone this repository:

```bash
git clone <repository-url>
cd handwave
```

2. Install dependencies using `uv`:

```bash
uv sync
```

Or install manually:

```bash
pip install -r requirements.txt
```

3. Download the MediaPipe hand landmarker model:
   - Download `hand_landmarker.task` from [MediaPipe Solutions](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)
   - Place it in the project root directory

## Usage

Run the application with an audio file or YouTube URL:

```bash
python main.py <audio_file_or_youtube_url>
```

Examples:

```bash
# Local audio file
python main.py song.wav

# YouTube URL
python main.py https://www.youtube.com/watch?v=VIDEO_ID
```

### Controls

- **Left Hand**: Spread your fingers apart to increase volume, bring them together to decrease
- **Right Hand**: Raise individual fingers to unmute stems:
  - **Thumb** → Bass
  - **Index** → Vocals
  - **Middle** → Other
  - **Pinky** → Drums
- **Press 'q'** in the video window to quit

The application will:

1. Download the audio (if YouTube URL) or load the file
2. Separate it into stems (this may take a moment)
3. Start playback and open your webcam
4. Begin responding to your hand gestures in real-time

## Project Structure

- `main.py` - Main application entry point, hand gesture detection and control logic
- `splitter.py` - Audio stem separation using Demucs and real-time mixing
- `drawing.py` - Visualization of hand landmarks and gesture status
- `youtube.py` - YouTube audio download functionality
- `hand_landmarker.task` - MediaPipe hand landmark detection model

## How It Works

1. **Audio Processing**: Uses Demucs (htdemucs model) to separate audio into 4 stems
2. **Hand Detection**: MediaPipe Hand Landmarker detects hand positions and gestures
3. **Gesture Mapping**:
   - Left hand finger spread → normalized to volume (0.0-1.0)
   - Right hand finger positions → stem mute/unmute states
4. **Real-time Mixing**: `StemMixer` class handles continuous audio streaming with per-stem control
5. **Visualization**: OpenCV displays webcam feed with hand landmarks and current control states

## Technical Details

- **Audio Format**: Processes stereo WAV files at 44.1kHz (or higher)
- **Stem Separation**: Uses Demucs htdemucs model with 7.8s segments
- **Hand Detection**: MediaPipe Hand Landmarker with 2-hand detection
- **Audio Playback**: sounddevice for low-latency streaming
- **GPU Acceleration**: Uses MPS (Metal Performance Shaders) on macOS for faster processing

## Troubleshooting

- **TorchCodec**: Make sure your ffmpeg installation is visible. On Mac, this can be done by setting DYLD_LIBRARY_PATH=/opt/homebrew/lib (if using homebrew) or equivalent
- **Webcam not opening**: Ensure your webcam is not being used by another application
- **Audio not playing**: Check your system audio settings and ensure sounddevice can access your audio device
- **Slow stem separation**: First-time processing may be slow; subsequent runs may be faster due to model caching
- **Hand detection issues**: Ensure good lighting and keep hands clearly visible to the camera
