import numpy as np

from apxinf import WhisperPolicy


class ContiguousRunner:
    model_type = "whisper"
    vocab_size = 51866
    default_max_new_tokens = 444
    sample_rate = 16000
    max_audio_samples = 480000
    languages = ("zh", "en")

    def transcribe(self, waveform, **kwargs):
        assert waveform.dtype == np.float32
        assert waveform.flags.c_contiguous
        np.testing.assert_array_equal(waveform, np.arange(0, 320, 2, dtype=np.float32))
        assert kwargs["language"] in ("zh", "en")
        assert kwargs["task"] == "transcribe"
        return {"token_ids": [123], "stopped_reason": "eos", "valid_tokens": 1}


class Tokenizer:
    vocab_size = 51865

    def __len__(self):
        return 51866

    def convert_tokens_to_ids(self, token):
        return _whisper_special_ids().get(token)

    def decode(self, ids, *, skip_special_tokens):
        assert ids == [123]
        return "转写"


def test_transcribe_accepts_a_strided_mono_waveform():
    interleaved = np.arange(320, dtype=np.float32).reshape(-1, 2)
    waveform = interleaved[:, 0]
    assert not waveform.flags.c_contiguous
    policy = WhisperPolicy(ContiguousRunner(), tokenizer=Tokenizer(), language="zh")
    assert policy.transcribe(waveform)["text"] == "转写"


def test_unknown_language_is_rejected():
    try:
        WhisperPolicy(ContiguousRunner(), tokenizer=Tokenizer(), language="klingon")
    except ValueError:
        return
    raise AssertionError("WhisperPolicy accepted an unsupported language")


def test_empty_waveform_is_rejected():
    policy = WhisperPolicy(ContiguousRunner(), tokenizer=Tokenizer(), language="zh")
    try:
        policy.transcribe(np.zeros(0, dtype=np.float32))
    except ValueError as exc:
        assert "waveform must not be empty" in str(exc)
        return
    raise AssertionError("WhisperPolicy accepted an empty waveform")


def test_missing_tokenizer_files_are_reported_before_importing_transformers(tmp_path):
    from apxinf.policies.impls.whisper import _load_tokenizer

    try:
        _load_tokenizer(tmp_path)
    except FileNotFoundError as exc:
        message = str(exc)
        assert "tokenizer_dir=" in message
        assert str(tmp_path) in message
        return
    raise AssertionError("_load_tokenizer accepted a directory without tokenizer files")


def _install_fake_transformers(monkeypatch, tmp_path, tokenizer):
    import sys
    import types

    fake_transformers = types.ModuleType("transformers")

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kwargs):
            assert path in (str(tmp_path), str(tmp_path.resolve()))
            assert kwargs == {"local_files_only": True}
            return tokenizer

    fake_transformers.AutoTokenizer = _AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)


def _whisper_special_ids(**overrides):
    ids = {
        "<|endoftext|>": 50257,
        "<|startoftranscript|>": 50258,
        "<|zh|>": 50260,
        "<|transcribe|>": 50360,
        "<|notimestamps|>": 50364,
    }
    ids.update(overrides)
    return ids


def test_low_vocab_tokenizer_is_rejected(tmp_path, monkeypatch):
    from apxinf.policies.impls.whisper import _load_tokenizer

    (tmp_path / "tokenizer.json").write_text("{}")

    class _FakeTokenizer:
        vocab_size = 10

    _install_fake_transformers(monkeypatch, tmp_path, _FakeTokenizer())
    try:
        _load_tokenizer(tmp_path)
    except ValueError as exc:
        assert "vocab_size=10" in str(exc)
        return
    raise AssertionError("_load_tokenizer accepted a low-vocabulary tokenizer")


def test_foreign_vocabulary_tokenizer_is_rejected(tmp_path, monkeypatch):
    from apxinf.policies.impls.whisper import _load_tokenizer

    (tmp_path / "tokenizer.json").write_text("{}")

    class _FakeTokenizer:
        vocab_size = 32000

        def __len__(self):
            return 32000

        def convert_tokens_to_ids(self, token):
            return _whisper_special_ids().get(token)

    _install_fake_transformers(monkeypatch, tmp_path, _FakeTokenizer())
    try:
        _load_tokenizer(tmp_path)
    except ValueError as exc:
        message = str(exc)
        assert "32000" in message
        assert "51866" in message
        return
    raise AssertionError("_load_tokenizer accepted a non-Whisper vocabulary")


def test_tokenizer_with_wrong_special_token_id_is_rejected(tmp_path, monkeypatch):
    from apxinf.policies.impls.whisper import _load_tokenizer

    (tmp_path / "tokenizer.json").write_text("{}")
    special_ids = _whisper_special_ids(**{"<|transcribe|>": 50359})

    class _FakeTokenizer:
        vocab_size = 51865

        def __len__(self):
            return 51866

        def convert_tokens_to_ids(self, token):
            return special_ids.get(token)

    _install_fake_transformers(monkeypatch, tmp_path, _FakeTokenizer())
    try:
        _load_tokenizer(tmp_path)
    except ValueError as exc:
        message = str(exc)
        assert "<|transcribe|>" in message
        assert "50359" in message
        assert "50360" in message
        return
    raise AssertionError("_load_tokenizer accepted a tokenizer with wrong special ids")


def test_valid_whisper_tokenizer_is_accepted(tmp_path, monkeypatch):
    from apxinf.policies.impls.whisper import _load_tokenizer

    (tmp_path / "tokenizer.json").write_text("{}")
    special_ids = _whisper_special_ids()

    class _FakeTokenizer:
        vocab_size = 51865

        def __len__(self):
            return 51866

        def convert_tokens_to_ids(self, token):
            return special_ids.get(token)

    tokenizer = _FakeTokenizer()
    _install_fake_transformers(monkeypatch, tmp_path, tokenizer)
    assert _load_tokenizer(tmp_path) is tokenizer


def test_tokenizer_with_extra_tokens_is_rejected(tmp_path, monkeypatch):
    from apxinf.policies.impls.whisper import _load_tokenizer

    (tmp_path / "tokenizer.json").write_text("{}")
    special_ids = _whisper_special_ids()

    class _FakeTokenizer:
        vocab_size = 50257

        def __len__(self):
            return 51867

        def convert_tokens_to_ids(self, token):
            return special_ids.get(token)

    _install_fake_transformers(monkeypatch, tmp_path, _FakeTokenizer())
    try:
        _load_tokenizer(tmp_path)
    except ValueError as exc:
        message = str(exc)
        assert "51867" in message
        assert "51866" in message
        return
    raise AssertionError("_load_tokenizer accepted a tokenizer with extra tokens")


def test_stereo_waveform_is_rejected():
    class RejectingRunner(ContiguousRunner):
        def transcribe(self, waveform, **kwargs):
            raise AssertionError("stereo waveform must be rejected before upload")

    policy = WhisperPolicy(RejectingRunner(), tokenizer=Tokenizer(), language="zh")
    try:
        policy.transcribe(np.zeros((160, 2), dtype=np.float32))
    except ValueError as exc:
        message = str(exc)
        assert "one-dimensional" in message
        assert "mono" in message
        return
    raise AssertionError("WhisperPolicy accepted a stereo waveform")


def test_oversized_waveform_is_rejected():
    policy = WhisperPolicy(ContiguousRunner(), tokenizer=Tokenizer(), language="zh")
    try:
        policy.transcribe(np.zeros(480001, dtype=np.float32))
    except ValueError as exc:
        assert "480000" in str(exc)
        return
    raise AssertionError("WhisperPolicy accepted an oversized waveform")


def test_non_finite_waveform_is_rejected():
    class RejectingRunner(ContiguousRunner):
        def transcribe(self, waveform, **kwargs):
            raise AssertionError("non-finite waveform must be rejected before upload")

    policy = WhisperPolicy(RejectingRunner(), tokenizer=Tokenizer(), language="zh")
    for bad in (np.nan, np.inf, -np.inf):
        waveform = np.zeros(320, dtype=np.float32)
        waveform[7] = bad
        try:
            policy.transcribe(waveform)
        except ValueError as exc:
            assert "non-finite" in str(exc)
        else:
            raise AssertionError(f"WhisperPolicy accepted a waveform with {bad}")


def test_non_positive_max_new_tokens_is_rejected():
    class RejectingRunner(ContiguousRunner):
        def transcribe(self, waveform, **kwargs):
            raise AssertionError("invalid max_new_tokens must be rejected before upload")

    policy = WhisperPolicy(RejectingRunner(), tokenizer=Tokenizer(), language="zh")
    waveform = np.arange(0, 320, 2, dtype=np.float32)
    for bad in (0, -1):
        try:
            policy.transcribe(waveform, max_new_tokens=bad)
        except ValueError as exc:
            assert "at least 1" in str(exc)
        else:
            raise AssertionError(f"WhisperPolicy accepted max_new_tokens={bad}")


def test_default_language_is_english_and_override_is_forwarded():
    calls = []

    class RecordingRunner(ContiguousRunner):
        def transcribe(self, waveform, **kwargs):
            calls.append(kwargs)
            return {"token_ids": [123], "stopped_reason": "eos", "valid_tokens": 1}

    waveform = np.arange(0, 320, 2, dtype=np.float32)
    policy = WhisperPolicy(RecordingRunner(), tokenizer=Tokenizer())
    assert policy.language == "en"
    policy.transcribe(waveform)
    assert calls[-1]["language"] == "en"
    assert calls[-1]["task"] == "transcribe"
    assert "max_new_tokens" not in calls[-1]
    policy.transcribe(waveform, language="zh", max_new_tokens=17)
    assert calls[-1]["language"] == "zh"
    assert calls[-1]["max_new_tokens"] == 17


def test_from_pretrained_reports_missing_tokenizer_files(tmp_path):
    try:
        WhisperPolicy.from_pretrained(tmp_path, model_runner=ContiguousRunner())
    except FileNotFoundError as exc:
        message = str(exc)
        assert "tokenizer_dir=" in message
        assert str(tmp_path.resolve()) in message
        return
    raise AssertionError("from_pretrained accepted a checkpoint without tokenizer files")


def test_from_pretrained_validates_tokenizer_before_loading_runner(tmp_path, monkeypatch):
    import sys
    import types

    (tmp_path / "tokenizer.json").write_text("{}")

    class _FakeTokenizer:
        vocab_size = 10

    _install_fake_transformers(monkeypatch, tmp_path, _FakeTokenizer())

    fake_runner_module = types.ModuleType("apxinf_py")

    class _AsrRunner:
        @staticmethod
        def load(*args, **kwargs):
            raise AssertionError("runner must not load when the tokenizer is invalid")

    fake_runner_module.AsrRunner = _AsrRunner
    monkeypatch.setitem(sys.modules, "apxinf_py", fake_runner_module)
    try:
        WhisperPolicy.from_pretrained(tmp_path)
    except ValueError as exc:
        assert "vocab_size=10" in str(exc)
        return
    raise AssertionError("from_pretrained accepted an invalid tokenizer")


def test_init_rejects_mismatched_runner_family_and_vocab():
    class Qwen3Runner(ContiguousRunner):
        model_type = "qwen3_asr"
        vocab_size = 151936
        languages = ("Chinese",)

    try:
        WhisperPolicy(Qwen3Runner(), tokenizer=Tokenizer(), language="Chinese")
    except ValueError as exc:
        assert "whisper" in str(exc)
        assert "qwen3_asr" in str(exc)
    else:
        raise AssertionError("WhisperPolicy accepted a qwen3_asr runner")

    class MissingTypeRunner(ContiguousRunner):
        model_type = None

    try:
        WhisperPolicy(MissingTypeRunner(), tokenizer=Tokenizer(), language="zh")
    except ValueError as exc:
        assert "model_type" in str(exc)
    else:
        raise AssertionError("WhisperPolicy accepted a runner without model_type")

    class WrongVocabRunner(ContiguousRunner):
        vocab_size = 32000

    try:
        WhisperPolicy(WrongVocabRunner(), tokenizer=Tokenizer(), language="zh")
    except ValueError as exc:
        assert "32000" in str(exc)
        assert "51866" in str(exc)
    else:
        raise AssertionError("WhisperPolicy accepted a runner with wrong vocab_size")


def test_init_rejects_non_whisper_tokenizer():
    class BadTokenizer:
        vocab_size = 32000

        def __len__(self):
            return 32000

        def convert_tokens_to_ids(self, token):
            return None

        def decode(self, ids, *, skip_special_tokens):
            return "bad"

    try:
        WhisperPolicy(ContiguousRunner(), tokenizer=BadTokenizer(), language="zh")
    except ValueError as exc:
        assert "32000" in str(exc)
        assert "51866" in str(exc)
    else:
        raise AssertionError("WhisperPolicy accepted a non-Whisper tokenizer")


def test_from_pretrained_rejects_wrong_checkpoint_family_before_loading_runner(
    tmp_path, monkeypatch
):
    import json
    import sys
    import types

    ckpt = tmp_path / "qwen3_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"model_type": "qwen3_asr"}))
    tok_dir = tmp_path / "whisper_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}")
    _install_fake_transformers(monkeypatch, tok_dir, Tokenizer())

    fake_runner_module = types.ModuleType("apxinf_py")

    class _AsrRunner:
        @staticmethod
        def load(*args, **kwargs):
            raise AssertionError("runner must not load when checkpoint family mismatches")

    fake_runner_module.AsrRunner = _AsrRunner
    monkeypatch.setitem(sys.modules, "apxinf_py", fake_runner_module)
    try:
        WhisperPolicy.from_pretrained(ckpt, tokenizer_dir=tok_dir, language="Chinese")
    except ValueError as exc:
        assert "qwen3_asr" in str(exc)
    else:
        raise AssertionError("from_pretrained accepted a non-Whisper checkpoint")


def test_from_pretrained_rejects_mismatched_injected_runner(tmp_path, monkeypatch):
    tok_dir = tmp_path / "whisper_tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}")
    _install_fake_transformers(monkeypatch, tok_dir, Tokenizer())

    class Qwen3Runner(ContiguousRunner):
        model_type = "qwen3_asr"
        vocab_size = 151936
        languages = ("Chinese",)

    try:
        WhisperPolicy.from_pretrained(
            tmp_path,
            tokenizer_dir=tok_dir,
            model_runner=Qwen3Runner(),
            language="Chinese",
        )
    except ValueError as exc:
        assert "qwen3_asr" in str(exc)
    else:
        raise AssertionError("from_pretrained accepted a mismatched injected runner")


def test_omitted_max_new_tokens_adapts_to_prepared_runner_while_explicit_fails():
    class PreparedRunner(ContiguousRunner):
        def __init__(self, cap):
            self.cap = cap

        def transcribe(self, waveform, **kwargs):
            if "max_new_tokens" in kwargs and kwargs["max_new_tokens"] > self.cap:
                raise RuntimeError(
                    f"whisper request max_new_tokens {kwargs['max_new_tokens']} exceeds prepared {self.cap}"
                )
            return {"token_ids": [123], "stopped_reason": "eos", "valid_tokens": 1}

    waveform = np.arange(0, 320, 2, dtype=np.float32)
    policy = WhisperPolicy(PreparedRunner(444), tokenizer=Tokenizer(), language="zh")
    assert policy.transcribe(waveform)["text"] == "转写"
    try:
        policy.transcribe(waveform, max_new_tokens=512)
    except RuntimeError as exc:
        assert "exceeds prepared 444" in str(exc)
    else:
        raise AssertionError("explicit max_new_tokens=512 was not forwarded to runner")
