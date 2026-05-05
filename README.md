# irodori_tts_cpp

C++ MIGraphX inference prototype for the Irodori-TTS 500M v2 VoiceDesign export.

The runtime path uses local `tokenizer.json` and precompiled MIGraphX `.mxr`
programs. It does not use PyTorch, ONNX Runtime, Hugging Face Hub, or
Transformers for inference.

## Build

```bash
cmake -S . -B build -DROCM_ROOT=/opt/rocm-7.2.2
cmake --build build -j
```

## Artifacts

```bash
huggingface-cli download yoshou/irodori_tts_cpp_artifacts \
  --local-dir artifacts/irodori-500m-v2-voicedesign-test
```

## Artifact Check

```bash
./build/irodori_artifact_check artifacts/irodori-500m-v2-voicedesign-test
```

## Smoke Run

```bash
LD_LIBRARY_PATH=/opt/rocm-7.2.2/lib:/opt/rocm-7.2.2/lib/migraphx/lib:$LD_LIBRARY_PATH \
./build/irodori_tts \
  --onnx-dir artifacts/irodori-500m-v2-voicedesign-test \
  --seconds 1 \
  --seed 1234 \
  --text 'テストです。' \
  --caption '落ち着いた女性の声' \
  --output-wav outputs/cpp_1s.wav \
  --no-trim-tail
```

## PyTorch/ROCm RNG Parity

The default C++ seed path uses a HIP `hiprand_normal4` kernel that matches
PyTorch/ROCm `torch.randn(..., generator=Generator(device="cuda"))` for the
contiguous float32 initial latent. It does not link PyTorch.

```bash
LD_LIBRARY_PATH=/opt/rocm-7.2.2/lib:/opt/rocm-7.2.2/lib/migraphx/lib:$LD_LIBRARY_PATH \
./build/irodori_rng_check
```

Official README sample:

```bash
LD_LIBRARY_PATH=/opt/rocm-7.2.2/lib:/opt/rocm-7.2.2/lib/migraphx/lib:$LD_LIBRARY_PATH \
./build/irodori_tts \
  --onnx-dir artifacts/irodori-500m-v2-voicedesign-test \
  --text '今日はいい天気ですね。' \
  --caption '落ち着いた女性の声で、近い距離感でやわらかく自然に読み上げてください。' \
  --num-steps 40 \
  --seed 1875603965 \
  --output-wav outputs/cpp_official_readme_2s.wav \
  --no-trim-tail
```

The context graph file is named `rfdit_context_fp32_30s.*` because that is how
the export was produced. It is bucket-independent and is used for every output
duration.

## License

This C++ runtime is licensed under the MIT License. The model artifacts are
distributed separately at `yoshou/irodori_tts_cpp_artifacts`; see that
repository's `LICENSE` and `NOTICE` files for upstream model and tokenizer
attribution.
