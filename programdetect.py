import numpy as np # type: ignore
import librosa

def detect_pitch_amplitude(filename):
    data, samplerate = librosa.load(filename, sr=None, mono=True)

    # Estimate amplitude (RMS)
    amplitude = np.sqrt(np.mean(data**2))

    # Estimate pitch using librosa's piptrack
    pitches, magnitudes = librosa.piptrack(y=data, sr=samplerate)
    pitch_freq = 0
    if np.any(pitches):
        # Take the highest magnitude pitch per frame
        index = magnitudes.argmax(axis=0)
        pitch_freqs = pitches[index, range(magnitudes.shape[1])]
        # Filter out zeros and take median
        pitch_freqs = pitch_freqs[pitch_freqs > 0]
        if len(pitch_freqs) > 0:
            pitch_freq = np.median(pitch_freqs)

    return pitch_freq, amplitude

def is_annoying(pitch_freq, amplitude):
    # Example thresholds for annoyance
    return pitch_freq > 2000 and amplitude > 0.3

if __name__ == "__main__":
    filename = "soundnoise.mp3"  # Replace with your sound file
    pitch, amp = detect_pitch_amplitude(filename)
    print(f"Pitch Frequency: {pitch:.2f} Hz")
    print(f"Amplitude (RMS): {amp:.2f}")
    if is_annoying(pitch, amp):
        print("The sound is annoying.")
    else:
        print("The sound is not annoying.")
