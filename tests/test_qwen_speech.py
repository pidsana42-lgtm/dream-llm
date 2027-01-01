"""Offline checks of native hybrid attention, speech calibration and checkpoint reload."""
import copy
import json
import wave

import pytest
import torch
import transformers as hf
from tokenizers import Tokenizer as BackendTokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from dream_subspace import (
    RealPacked2BitLinear,
    fast_generate,
    load_dreamsplit_2bit,
    pack_model_dreamsplit_2bit,
    quantize_model_dream,
    save_dreamsplit_2bit,
    sample_bos_dreams,
)
from dream_subspace.architecture import auto_model_class, speech_layers
from dream_subspace.cli import main as cli
from dream_subspace.moe_split import RealPacked2BitSharedCoreMoE
from dream_subspace.speech import speech_calibration_batches


class Tokenizer:
    bos_token_id = 1
    eos_token_id = 2


def native(name):
    cls = getattr(hf, name, None)
    if cls is None:
        pytest.skip(f"{name} is unavailable with Transformers {hf.__version__}")
    return cls


def qwen_config(family, *, wrapper=False):
    settings = dict(
        vocab_size=48, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_conv_kernel_dim=3, bos_token_id=1, eos_token_id=2, pad_token_id=0,
        max_position_embeddings=128,
    )
    if family == "Qwen3_5":
        settings.update(intermediate_size=48, layer_types=["linear_attention", "full_attention"])
    elif family == "Qwen3_5Moe":
        settings.update(
            layer_types=["linear_attention", "full_attention"], num_experts=4,
            num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        )
    else:
        settings.update(
            layer_types=["linear_attention", "indexed_attention"], hc_count=2, hc_lowrank=8,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32,
            shared_expert_intermediate_size=32, indexer_n_heads=2, indexer_head_dim=8,
            indexer_budget=8, indexer_compress_ratio=2,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
        if family == "Qwen4":
            for name in ("num_experts", "num_experts_per_tok", "moe_intermediate_size",
                         "shared_expert_intermediate_size", "hc_count", "hc_lowrank"):
                settings.pop(name)
            settings["intermediate_size"] = 48
        if family == "Qwen4Exp":
            settings.update(ple_layer_ids=[1], heads_per_ngram=2, ngram_vocab_size_base=19,
                            make_ngram_vocab_size_divisible_by=4, num_mtp_layers=1,
                            split_ngram_parts=2, indexer_kv_heads=1)
    config = native(f"{family}TextConfig")(**settings)
    if wrapper:
        config = native(f"{family}Config")(
            text_config=config, vision_config={"depth": 1, "hidden_size": 16, "num_heads": 2,
                                               "intermediate_size": 32, "out_hidden_size": 32},
            image_token_id=45, video_token_id=46,
        )
    return config


@pytest.mark.parametrize("family,wrapper", [
    ("Qwen3_5", True), ("Qwen3_5Moe", False), ("Qwen4", False),
    ("Qwen4Moe", True), ("Qwen4Exp", True),
])
def test_qwen_hybrid_packing_and_generation(family, wrapper, tmp_path):
    torch.manual_seed(13)
    config = qwen_config(family, wrapper=wrapper)
    model = auto_model_class(config).from_config(config).eval()
    ids = torch.tensor([[1, 4, 5, 6, 7]])
    mask = torch.ones_like(ids)
    torch.testing.assert_close(
        fast_generate(model, ids, attention_mask=mask, eos_token_id=[], max_new_tokens=2),
        model.generate(ids, attention_mask=mask, eos_token_id=[], max_new_tokens=2),
    )
    with pytest.raises(ValueError, match="hybrid Qwen"):
        fast_generate(model, ids, max_new_tokens=2, compile=True)
    include_moe = family.endswith("Moe") or family == "Qwen4Exp"
    simulated = copy.deepcopy(model)
    if include_moe:
        with pytest.warns(UserWarning, match="3D MoE expert tensors present=True"):
            quantize_model_dream(simulated, Tokenizer(), n_dreams=2, seq_len=6, batch_size=2,
                                 min_dim=4, group_size=16)
    else:
        quantize_model_dream(simulated, Tokenizer(), n_dreams=2, seq_len=6, batch_size=2,
                             min_dim=4, group_size=16)
    assert torch.isfinite(simulated(ids, attention_mask=mask, use_cache=False).logits).all()
    pack_model_dreamsplit_2bit(
        model, Tokenizer(), rank=4, group_size=16, min_dim=4,
        n_dreams=2, seq_len=6, batch_size=2, include_moe=include_moe,
    )
    assert any(isinstance(module, RealPacked2BitLinear) for module in model.modules())
    if include_moe:
        assert sum(isinstance(m, RealPacked2BitSharedCoreMoE) for m in model.modules()) == 4
    expected = model(ids, attention_mask=mask, use_cache=False).logits
    assert torch.isfinite(expected).all()
    expected_tokens = fast_generate(model, ids, attention_mask=mask,
                                    eos_token_id=[], max_new_tokens=2)
    config_path = tmp_path / "config"
    config.save_pretrained(config_path)
    path = tmp_path / "packed.pt"
    save_dreamsplit_2bit(model, path, model_id=str(config_path))
    loaded = load_dreamsplit_2bit(path)
    torch.testing.assert_close(loaded(ids, attention_mask=mask, use_cache=False).logits, expected)
    assert torch.equal(fast_generate(loaded, ids, attention_mask=mask,
                                     eos_token_id=[], max_new_tokens=2), expected_tokens)



def test_packed_reload_preserves_explicitly_cast_rotary_buffers(tmp_path):
    torch.manual_seed(19)
    config = qwen_config("Qwen4Moe", wrapper=True)
    model = auto_model_class(config).from_config(config).half().eval()
    pack_model_dreamsplit_2bit(
        model, Tokenizer(), rank=4, group_size=16, min_dim=4,
        n_dreams=2, seq_len=6, batch_size=2, include_moe=True,
    )
    ids = torch.tensor([[1, 4, 5, 6, 7]])
    expected = model(ids, use_cache=False).logits
    config_path = tmp_path / "config"
    config.save_pretrained(config_path)
    checkpoint = tmp_path / "packed.pt"
    save_dreamsplit_2bit(model, checkpoint, model_id=str(config_path))
    restored = load_dreamsplit_2bit(checkpoint)
    rotary = "model.language_model.rotary_emb.inv_freq"
    assert model.get_buffer(rotary).dtype == torch.float16
    torch.testing.assert_close(restored.get_buffer(rotary), model.get_buffer(rotary), atol=0, rtol=0)
    torch.testing.assert_close(restored(ids, use_cache=False).logits, expected, atol=0, rtol=0)


def test_bos_only_calibration_accepts_one_token():
    model = hf.GPT2LMHeadModel(hf.GPT2Config(vocab_size=48, n_embd=16, n_head=2, n_layer=1))
    dreams = sample_bos_dreams(model, Tokenizer(), n_seqs=2, seq_len=1)
    assert [row.tolist() for row in dreams] == [[1], [1]]
    quantize_model_dream(model.eval(), Tokenizer(), seq_len=1, n_dreams=2, group_size=8, min_dim=4)

def whisper(max_source_positions=8):
    config = hf.WhisperConfig(
        vocab_size=48, num_mel_bins=8, d_model=16, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=24,
        decoder_ffn_dim=24, max_source_positions=max_source_positions, max_target_positions=32, pad_token_id=0,
        bos_token_id=1, eos_token_id=2, decoder_start_token_id=1, suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    model = hf.WhisperForConditionalGeneration(config).eval()
    return model, {
        "input_features": torch.randn(1, 8, 2 * max_source_positions),
        "decoder_input_ids": torch.tensor([[1, 5, 8, 3]]),
    }


def qwen_asr():
    config = native("Qwen3ASRConfig")(
        audio_config=dict(
            num_mel_bins=8, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=24,
            d_model=16, n_window=50, output_dim=16, n_window_infer=100, downsample_hidden_size=8,
        ),
        text_config=hf.Qwen3Config(
            vocab_size=48, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8, eos_token_id=2, pad_token_id=0,
        ),
        audio_token_id=3, pad_token_id=0, eos_token_id=2,
    )
    model = auto_model_class(config).from_config(config).eval()
    features = torch.randn(1, 8, 100)
    mask = torch.ones((1, 100), dtype=torch.long)
    with torch.no_grad():
        encoded = model.get_audio_features(features, mask).pooler_output
    return model, {
        "input_features": features, "input_features_mask": mask,
        "input_ids": torch.tensor([[1, *([3] * encoded.shape[0]), 4, 5]]),
    }


def ctc(family, hidden_size=16):
    features = family == "Wav2Vec2Bert"
    extra = (
        {"feature_projection_input_dim": 16}
        if features else {
            "conv_dim": (8, 8), "conv_stride": (2, 2), "conv_kernel": (3, 3),
            "num_conv_pos_embeddings": 8, "num_conv_pos_embedding_groups": 4,
        }
    )
    config = native(f"{family}Config")(
        hidden_size=hidden_size, intermediate_size=hidden_size * 2, num_hidden_layers=1,
        num_attention_heads=2, mask_time_prob=0.0, vocab_size=12, **extra,
    )
    model = auto_model_class(config).from_config(config).eval()
    batch = {"input_features": torch.randn(1, 12, 16)} if features else {"input_values": torch.randn(1, 64)}
    return model, batch


@pytest.mark.parametrize("factory", [
    whisper, qwen_asr, pytest.param(lambda: ctc("Wav2Vec2"), id="Wav2Vec2"),
    pytest.param(lambda: ctc("Hubert"), id="HuBERT"), pytest.param(lambda: ctc("WavLM"), id="WavLM"),
    pytest.param(lambda: ctc("Wav2Vec2Bert"), id="Wav2Vec2Bert"),
    pytest.param(lambda: ctc("Wav2Vec2Conformer"), id="Wav2Vec2Conformer"),
])
def test_speech_stacks_quantize_pack_and_reload(factory, tmp_path):
    torch.manual_seed(42)
    model, batch = factory()
    simulated = copy.deepcopy(model)
    with pytest.raises(ValueError, match="needs audio inputs"):
        quantize_model_dream(simulated)
    quantize_model_dream(simulated, calibration_batches=[batch], min_dim=4, group_size=8)
    for original, quantized in zip(speech_layers(model), speech_layers(simulated), strict=True):
        assert any(not torch.equal(old, new) for old, new in zip(
            original.parameters(), quantized.parameters(), strict=True,
        ))
    assert torch.isfinite(simulated(**batch).logits).all()
    pack_model_dreamsplit_2bit(model, calibration_batches=[batch], min_dim=4, group_size=8, rank=4)
    for stack_layer in speech_layers(model):
        assert any(isinstance(m, RealPacked2BitLinear) for m in stack_layer.modules())
    expected = model(**batch).logits
    assert torch.isfinite(expected).all()
    config_path = tmp_path / "config"
    model.config.save_pretrained(config_path)
    path = tmp_path / "packed.pt"
    generation_config = getattr(model, "generation_config", None)
    if generation_config is not None:
        generation_config.suppress_tokens = [7]
    save_dreamsplit_2bit(model, path, model_id=str(config_path))
    loaded = load_dreamsplit_2bit(path)
    torch.testing.assert_close(loaded(**batch).logits, expected)
    if generation_config is not None:
        assert loaded.generation_config.suppress_tokens == [7]


def write_wav(path, samples):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
        pcm = (5000 * torch.sin(torch.arange(2 * samples) * 0.04)).to(torch.int16)
        wav.writeframes(pcm.numpy().astype("<i2").tobytes())


def test_ctc_cli_checkpoints_from_pcm_wav(tmp_path, capsys):
    model, _ = ctc("Wav2Vec2", hidden_size=64)
    extractor = hf.Wav2Vec2FeatureExtractor(sampling_rate=16000)
    model_path = tmp_path / "model"
    model.save_pretrained(model_path)
    vocab_path = tmp_path / "vocab.json"
    tokens = ["<pad>", "<s>", "</s>", "<unk>", "|", *"ABCDEFG"]
    vocab_path.write_text(json.dumps({token: index for index, token in enumerate(tokens)}))
    processor = hf.Wav2Vec2Processor(extractor, hf.Wav2Vec2CTCTokenizer(str(vocab_path)))
    processor.save_pretrained(model_path)
    path = tmp_path / "clip.wav"
    write_wav(path, 64)
    batch, = speech_calibration_batches(model, extractor, [path])
    assert batch["input_values"].shape == batch["attention_mask"].shape == (1, 64)
    args = ["--model", str(model_path), "--audio", str(path), "--group-size", "16"]
    simulated_path = tmp_path / "simulated"
    assert cli(["quant", *args, "--save", str(simulated_path)]) == 0
    logged = capsys.readouterr().err
    assert "Loading checkpoint...\n" in logged
    assert "Preparing calibration data...\n" in logged
    assert "Quantizing blocks 0/1 (0%) | ETA estimating...\n" in logged
    assert "Quantizing blocks 1/1 (100%) | ETA 00:00\n" in logged
    assert "Saving checkpoint...\n" in logged
    assert "\r" not in "\n".join(line for line in logged.split("\n") if "Quantizing blocks" in line)
    simulated = hf.AutoModelForCTC.from_pretrained(simulated_path).eval()
    assert torch.isfinite(simulated(**batch).logits).all()
    capsys.readouterr()
    packed_path = tmp_path / "packed.pt"
    assert cli(["split", *args, "--rank", "4", "--no-progress", "--save", str(packed_path)]) == 0
    logged = capsys.readouterr().err
    assert all(phase not in logged for phase in (
        "Loading checkpoint...", "Preparing calibration data...", "Packing blocks", "Saving checkpoint...",
    ))
    assert torch.isfinite(load_dreamsplit_2bit(packed_path)(**batch).logits).all()


def test_whisper_calibration_uses_native_decoder_tokens(tmp_path):
    model, _ = whisper(50)
    extractor = hf.WhisperFeatureExtractor(feature_size=8, sampling_rate=16000, chunk_length=1)
    path = tmp_path / "clip.wav"
    write_wav(path, 1920)
    batch, = speech_calibration_batches(model, extractor, [path], max_new_tokens=2)
    assert batch["input_features"].shape == (1, 8, 100)
    assert batch["decoder_input_ids"][0, 0].item() == model.config.decoder_start_token_id
    pack_model_dreamsplit_2bit(model, calibration_batches=[batch], min_dim=4, group_size=8, rank=4)
    assert torch.isfinite(model(**batch).logits).all()


def test_qwen_asr_calibration_uses_native_processor_and_generator(tmp_path):
    model, _ = qwen_asr()
    vocab = {"[pad]": 0, "[bos]": 1, "[eos]": 2, "[audio]": 3, "[start]": 4,
             "[stop]": 5, "[unk]": 6, "assistant": 7}
    backend = BackendTokenizer(WordLevel(vocab, unk_token="[unk]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[pad]", bos_token="[bos]", eos_token="[eos]",
        unk_token="[unk]", model_specific_special_tokens={
            "audio_token": "[audio]", "audio_bos_token": "[start]", "audio_eos_token": "[stop]",
        },
    )
    extractor = native("Qwen3ASRFeatureExtractor")(feature_size=8)
    processor = native("Qwen3ASRProcessor")(
        extractor, tokenizer,
        chat_template=("[bos] [start][audio][stop] assistant "
                       "{{ messages[-1].content[0].text }}"),
    )
    clip = tmp_path / "clip.wav"
    write_wav(clip, 10000)
    batch, = speech_calibration_batches(model, processor, [clip], max_new_tokens=2)
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert "input_features_mask" in batch
    assert torch.isfinite(model(**batch).logits).all()
