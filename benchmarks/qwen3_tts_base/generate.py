import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('native-eager', 'native-prepared', 'official-greedy', 'official-default'))
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('--frames', type=int, required=True)
    parser.add_argument('--workspace-bytes', type=int)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--pcm', type=Path)
    parser.add_argument('--official-package-dir', type=Path)
    parser.add_argument('--native-package-dir', type=Path)
    parser.add_argument('--require-output-frames', type=int)
    parser.add_argument('--text')
    parser.add_argument('--require-eos', action='store_true')
    parser.add_argument('--speaker-input', action='append', default=[], type=Path)
    args = parser.parse_args()
    if args.frames < 1 or args.repeats < 1:
        parser.error('frames and repeats must be positive')
    if args.arm == 'native-prepared' and not (args.workspace_bytes or 0) > 0:
        parser.error('native-prepared requires a positive --workspace-bytes')

    with safe_open(args.fixture, framework='np') as fixture:
        metadata = fixture.metadata()
        waveform = np.ascontiguousarray(fixture.get_tensor('waveform'), dtype=np.float32)
    if waveform.ndim != 1 or waveform.size < 1280 or not np.isfinite(waveform).all():
        raise ValueError('fixture waveform must be finite 24 kHz mono')
    if np.max(np.abs(waveform)) > 1.0:
        raise ValueError('fixture waveform must be normalized')
    text, ref_text, language = (metadata[key] for key in ('text', 'reference_text', 'language'))

    if args.text is not None:
        text = args.text
    prepare_ms = None
    package_dir = args.native_package_dir if args.arm.startswith('native-') else args.official_package_dir
    if package_dir is not None:
        package_dir = package_dir.resolve(strict=True)
        if not package_dir.is_dir():
            parser.error('package path must be a directory')
        sys.path.insert(0, str(package_dir))
    if args.arm.startswith('native-'):
        from apxinf import Qwen3TtsBasePolicy

        model = Qwen3TtsBasePolicy.from_pretrained(args.checkpoint, precision='bf16')
        request = dict(language=language, max_seconds=(args.frames + 0.25) / 12.5)
        if args.arm == 'native-prepared':
            start = time.perf_counter_ns()
            model.prepare(text, waveform, ref_text, workspace_bytes=args.workspace_bytes, **request)
            prepare_ms = (time.perf_counter_ns() - start) / 1e6

        def generate():
            result = model.synthesize(text, waveform, ref_text, **request)
            samples = result['samples']
            if result['valid_length'] != len(samples) or len(samples) % 1920:
                raise ValueError('invalid native final PCM length')
            return samples, result['sample_rate'], result['complete'], len(samples) // 1920
    else:
        import torch
        from qwen_tts import Qwen3TTSModel

        model = Qwen3TTSModel.from_pretrained(
            str(args.checkpoint), device_map='cuda:0', dtype=torch.bfloat16,
            attn_implementation='sdpa', local_files_only=True,
        )
        options = dict(max_new_tokens=args.frames)
        if args.arm == 'official-greedy':
            options.update(do_sample=False, subtalker_dosample=False, repetition_penalty=1.05)
        engine_generate = model.model.generate
        generated_frames = None

        def observe_codes(*args, **kwargs):
            nonlocal generated_frames
            result = engine_generate(*args, **kwargs)
            codes, = result[0]
            generated_frames = int(codes.shape[0])
            return result

        model.model.generate = observe_codes
        torch.cuda.synchronize()
        if args.speaker_input:
            reference = model.model.extract_speaker_embedding(waveform, 24_000).float()
            for path in args.speaker_input:
                samples = np.load(path, allow_pickle=False)
                embedding = model.model.extract_speaker_embedding(samples, 24_000).float()
                cosine = float(torch.nn.functional.cosine_similarity(reference, embedding, dim=0))
                if not math.isfinite(cosine):
                    raise ValueError(f'invalid speaker similarity for {path.name}')
                print(json.dumps(dict(pcm=path.name, speaker_cosine=cosine)), flush=True)
            return

        def generate():
            nonlocal generated_frames
            generated_frames = None
            with torch.inference_mode():
                outputs, rate = model.generate_voice_clone(
                    text=text, language=language, ref_audio=(waveform, 24_000),
                    ref_text=ref_text, non_streaming_mode=True, **options,
                )
            torch.cuda.synchronize()
            samples, = outputs
            if generated_frames is None:
                raise RuntimeError('official generator did not report codec frames')
            return samples, rate, generated_frames < args.frames - 1, generated_frames

    print(json.dumps(dict(arm=args.arm, requested_frames=args.frames, prepare_ms=prepare_ms,
                          input_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest())), flush=True)
    for trial in range(args.repeats):
        started_ns = time.time_ns()
        start = time.perf_counter_ns()
        samples, rate, complete, output_frames = generate()
        ms = (time.perf_counter_ns() - start) / 1e6
        samples = np.ascontiguousarray(samples, dtype='<f4')
        if (rate != 24_000 or samples.ndim != 1 or not samples.size
                or not np.isfinite(samples).all() or not math.isfinite(ms)):
            raise ValueError('invalid PCM or latency')
        if output_frames < 1 or abs(samples.size - 1920 * output_frames) > 1:
            raise ValueError(f'PCM length {samples.size} does not match {output_frames} codec frames')
        if args.require_output_frames is not None and output_frames != args.require_output_frames:
            raise ValueError(f'workload mismatch: expected {args.require_output_frames} codec frames, got {output_frames}')
        if args.require_eos and not complete:
            raise ValueError(f'output reached the generation budget ({output_frames} frames)')
        if np.max(np.abs(samples)) == 0:
            raise ValueError('silent output')
        if trial == 0 and args.pcm is not None:
            with args.pcm.open('xb') as output:
                np.save(output, samples, allow_pickle=False)
        print(json.dumps(dict(trial=trial, first=trial == 0, ms=ms, samples=samples.size,
                              output_frames=output_frames,
                              rate=rate, complete=complete, started_ns=started_ns, ended_ns=started_ns + round(ms * 1e6),
                              pcm_sha256=hashlib.sha256(samples.tobytes()).hexdigest())), flush=True)


if __name__ == '__main__':
    main()
