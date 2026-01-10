import numpy as np
import torch
import torchaudio
import sounddevice as sd
import soundfile as sf
import threading
import sys
import time

from demucs.pretrained import get_model
from demucs.apply import apply_model


def load_audio(path: str, target_sr: int) -> torch.Tensor:
    """
    Returns waveform as float32 torch tensor shaped [channels, samples] at target_sr.
    """
    wav, sr = torchaudio.load(path)  # [C, T], float32 typically in [-1, 1]
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    # Ensure stereo (Demucs expects 2ch for music; it can handle mono, but stereo is typical)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)
    return wav


def separate_4stems(
    path: str,
    model_name: str = "htdemucs",
    device: str | None = None,
    segment: float = 7.8,
) -> tuple[int, dict[str, np.ndarray]]:
    """
    Returns (sample_rate, stems_dict) where each stem is np.float32 array [samples, channels].
    """
    model = get_model(model_name)
    model.eval()

    if device is None:
        device = "mps"
    model.to(device)

    sr = model.samplerate
    wav = load_audio(path, sr).to(device)  # [C, T]

    # wav is [C, T]
    if wav.dim() == 2:
        wav = wav.unsqueeze(0)  # -> [1, C, T]

    with torch.no_grad():
        # apply_model expects [C, T] or [B, C, T]. Returns [sources, C, T] (or [B, sources, C, T]).
        sources = apply_model(
            model,
            wav,
            device=device,
            segment=segment,   # htdemucs supports up to ~7.8s; keep default-ish
            overlap=0.25,
            shifts=1,
            progress=True,
        )

    # sources will now typically be [B, S, C, T]
    if sources.dim() == 4:
        sources = sources[0]  # -> [S, C, T]


    # sources: [S, C, T]
    source_names = list(model.sources)  # typically ["drums", "bass", "other", "vocals"]
    stems = {}
    for i, name in enumerate(source_names):
        # Convert to [T, C] for sounddevice/soundfile convenience
        stems[name] = sources[i].detach().cpu().float().transpose(0, 1).numpy()

    return sr, stems


class StemMixer:
    """
    Minimal track-style control: per-stem gain, mute/solo, mixdown, playback, export.
    """
    def __init__(self, sr: int, stems: dict[str, np.ndarray]):
        self.sr = sr
        self.stems = stems  # each [T, C]
        self.names = list(stems.keys())
        self.gain = {k: 1.0 for k in self.names}
        self.mute = {k: False for k in self.names}
        self.solo = {k: False for k in self.names}
        self.master_volume = 1.0  # Master volume control (linear gain)
        
        # Streaming playback state
        self._stream = None
        self._position = 0  # Current sample position for streaming
        self._max_length = max(v.shape[0] for v in stems.values())

        # Sanity: ensure all stems same length/channels
        lens = {k: v.shape for k, v in stems.items()}
        if len({v[0] for v in lens.values()}) != 1 or len({v[1] for v in lens.values()}) != 1:
            raise ValueError(f"Stem shapes do not match: {lens}")

    def set_gain_db(self, name: str, db: float):
        self.gain[name] = float(10 ** (db / 20.0))

    def set_gain_linear(self, name: str, g: float):
        self.gain[name] = float(g)

    def set_mute(self, name: str, state: bool = True):
        self.mute[name] = bool(state)

    def set_solo(self, name: str, state: bool = True):
        self.solo[name] = bool(state)
    
    def set_master_volume(self, volume: float):
        """Set master volume (linear gain, typically 0.0 to 1.0)"""
        self.master_volume = float(max(0.0, min(1.0, volume)))
    
    def set_master_volume_db(self, db: float):
        """Set master volume in dB"""
        self.master_volume = float(10 ** (db / 20.0))

    def mix(self, headroom: float = 0.98) -> np.ndarray:
        """
        Returns stereo mix [T, C] as float32 in roughly [-1, 1].
        headroom scales down to reduce clipping when summing.
        """
        any_solo = any(self.solo.values())

        out = None
        for name in self.names:
            if any_solo and not self.solo[name]:
                continue
            if self.mute[name]:
                continue

            x = self.stems[name] * self.gain[name]
            out = x if out is None else (out + x)

        if out is None:
            out = np.zeros_like(next(iter(self.stems.values())), dtype=np.float32)

        # Apply master volume and headroom
        out = (out * headroom * self.master_volume).astype(np.float32)

        # optional safety clamp
        out = np.clip(out, -1.0, 1.0)
        return out
    
    def _stream_callback(self, outdata, frames, time, status):
        """Callback for streaming playback - mixes all stems in real-time"""
        if status:
            print(status)
        
        # Calculate the range of samples we need
        start = self._position
        end = min(start + frames, self._max_length)
        actual_frames = end - start
        
        if actual_frames <= 0:
            # End of audio - output silence
            outdata[:] = 0.0
            return
        
        # Mix all stems for this chunk
        any_solo = any(self.solo.values())
        mix = None
        
        for name in self.names:
            if any_solo and not self.solo[name]:
                continue
            if self.mute[name]:
                continue
            
            # Get the chunk for this stem
            stem_chunk = self.stems[name][start:end] * self.gain[name]
            
            if mix is None:
                mix = stem_chunk.copy()
            else:
                # Pad mix if needed (shouldn't happen, but safety)
                if mix.shape[0] < actual_frames:
                    mix = np.pad(mix, ((0, actual_frames - mix.shape[0]), (0, 0)), mode='constant')
                mix[:actual_frames] += stem_chunk
        
        if mix is None:
            mix = np.zeros((actual_frames, 2), dtype=np.float32)
        
        # Apply master volume and headroom
        mix = mix * 0.98 * self.master_volume
        
        # Ensure correct shape and pad if needed
        if mix.shape[0] < frames:
            padding = np.zeros((frames - mix.shape[0], mix.shape[1]), dtype=np.float32)
            mix = np.vstack([mix, padding])
        
        # Clip and output
        outdata[:] = np.clip(mix[:frames], -1.0, 1.0)
        
        # Update position
        self._position = end
        
        # Loop if we've reached the end
        if self._position >= self._max_length:
            self._position = 0

    def play_mix(self):
        audio = self.mix()
        sd.play(audio, self.sr, blocking=False)
    
    def play_continuous(self):
        """Start continuous streaming playback of all stems"""
        if self._stream is not None:
            self.stop_continuous()
        
        self._position = 0
        self._stream = sd.OutputStream(
            samplerate=self.sr,
            channels=2,
            dtype=np.float32,
            callback=self._stream_callback,
            blocksize=1024
        )
        self._stream.start()
    
    def stop_continuous(self):
        """Stop continuous streaming playback"""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._position = 0

    def play_stem(self, name: str):
        audio = (self.stems[name] * self.gain[name]).astype(np.float32)
        audio = np.clip(audio, -1.0, 1.0)
        sd.play(audio, self.sr, blocking=False)

    def stop(self):
        sd.stop()
        self.stop_continuous()

    def export_mix_wav(self, path: str):
        sf.write(path, self.mix(), self.sr)

    def export_stem_wav(self, name: str, path: str):
        audio = (self.stems[name] * self.gain[name]).astype(np.float32)
        audio = np.clip(audio, -1.0, 1.0)
        sf.write(path, audio, self.sr)


def input_handler(mixer: StemMixer, stem_names: list[str], running: threading.Event):
    """
    Handle user input asynchronously while audio plays.
    Commands:
    - 1-4: Toggle mute/unmute for stem 1-4
    - Number > 4: Set master volume (0-100)
    - 'q' or 'quit': Stop playback and exit
    """
    print("\n" + "="*60)
    print("Interactive Controls:")
    print("  Press 1-4 to toggle mute/unmute for each stem")
    print("  Enter a number > 4 (0-100) to set master volume")
    print("  Press 'q' or 'quit' to stop and exit")
    print("="*60 + "\n")
    
    # Display initial stem status
    for i, name in enumerate(stem_names, 1):
        status = "MUTED" if mixer.mute[name] else "PLAYING"
        print(f"  [{i}] {name.capitalize()}: {status}")
    print(f"  Master Volume: {mixer.master_volume*100:.0f}%")
    print()
    
    while running.is_set():
        try:
            # Read input without blocking (using sys.stdin.readline)
            user_input = sys.stdin.readline().strip()
            
            if not user_input:
                continue
            
            # Quit command
            if user_input.lower() in ['q', 'quit']:
                print("Stopping playback...")
                running.clear()
                mixer.stop_continuous()
                break
            
            # Try to parse as number
            try:
                num = int(user_input)
                
                # Stem toggle (1-4)
                if 1 <= num <= len(stem_names):
                    stem_name = stem_names[num - 1]
                    current_mute = mixer.mute[stem_name]
                    mixer.set_mute(stem_name, not current_mute)
                    status = "MUTED" if not current_mute else "PLAYING"
                    print(f"  [{num}] {stem_name.capitalize()}: {status}")
                
                # Master volume (> 4, treat as percentage 0-100)
                elif num > 4:
                    volume = max(0.0, min(100.0, float(num))) / 100.0
                    mixer.set_master_volume(volume)
                    print(f"  Master Volume: {mixer.master_volume*100:.0f}%")
                
                else:
                    print(f"  Invalid number: {num}. Use 1-4 for stems, >4 for volume.")
            
            except ValueError:
                print(f"  Invalid input: '{user_input}'. Enter a number or 'q' to quit.")
        
        except EOFError:
            # Handle Ctrl+D
            print("\nStopping playback...")
            running.clear()
            mixer.stop_continuous()
            break
        except KeyboardInterrupt:
            # Handle Ctrl+C
            print("\nStopping playback...")
            running.clear()
            mixer.stop_continuous()
            break


if __name__ == "__main__":
    # 1) Separate
    print("Separating audio into stems...")
    sr, stems = separate_4stems("song.wav", model_name="htdemucs")
    stem_names = list(stems.keys())  # ["drums", "bass", "other", "vocals"]
    
    # 2) Control as "tracks"
    mixer = StemMixer(sr, stems)

    # 3) Start continuous playback - all 4 stems playing simultaneously
    print("Starting continuous playback of all stems...")
    mixer.play_continuous()
    
    # Set initial master volume (50% for safety)
    mixer.set_master_volume(0.5)
    
    # Create a running event to control the input handler thread
    running = threading.Event()
    running.set()
    
    # Start input handler in a separate thread
    input_thread = threading.Thread(
        target=input_handler,
        args=(mixer, stem_names, running),
        daemon=True
    )
    input_thread.start()
    
    # Keep main thread alive while audio plays
    try:
        while running.is_set():
            # Check if stream is still active
            if mixer._stream is None or not mixer._stream.active:
                break
            time.sleep(0.1)  # Small sleep to avoid busy-waiting
    except KeyboardInterrupt:
        print("\nStopping playback...")
        running.clear()
        mixer.stop_continuous()
    
    # Wait for input thread to finish
    input_thread.join(timeout=1.0)
    
    # Export final mix
    print("Exporting mix...")
    mixer.export_mix_wav("mix_edit.wav")
    print("Done!")
