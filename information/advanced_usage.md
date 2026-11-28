# VelvetVoice Advanced Usage

### Advanced loading
```python
from velvet_tts import VelvetVoice

velvet = VelvetVoice(
    bundle="small", # "small" or "mini". For most cases pick small, for low-end devices pick mini.
    device="cpu", # "cpu" or "cuda". cpu if cpu, cuda if GPU.
    load_mode="tts",  # Options: "all", "tts", "normalizer", "voice_gen". Pick tts if you want least RAM usage(~250-500MB)
    codec="48k",  # Options: "48k", "24k", 24k is slightly faster
    flow_gain=1.0, # Should range from 0.8-1.2. Results depend but can be more creative if higher.
)
```

---

## Audio Streaming
Stream audio chunks in real time (always outputs at `24000 Hz`):
```python
prompt = "Hello. The stars look beautiful tonight."
voice = "anna"

for audio_chunk in velvet.stream(prompt, voice=voice, chunk_frames=4):
    print(audio_chunk.shape, velvet.stream_sample_rate)
```

---

## Batch Processing (GPU)

Make sure you have installed the GPU variant of llama-cpp-python wheel. Change cuda version appropriately.
```
pip install llama-cpp-python \
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/<cuda-version>
```

### Batching generation
Pass a list of strings to generate audio in batches:
```python
texts = [
    "This is my text #1, its cool right?",
    "On the other hand, this is my text #2, also cool, yes?",
]

# texts = velvet.normalize(texts) Uncomment for batch text normalization as well.

audio = velvet.gen(texts, voice="anna", output_path="final_speech", profile=False)
```
