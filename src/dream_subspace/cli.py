"""Command-line interface for Dream Subspace."""
from __future__ import annotations

import argparse
import sys

import torch
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

from dream_subspace import __version__
from dream_subspace.architecture import auto_model_class, is_speech_model
from dream_subspace.quant import quantize_model_dream
from dream_subspace.speech import speech_calibration_batches
from dream_subspace.split import pack_model_dreamsplit_2bit, save_dreamsplit_2bit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dream-subspace",
        description="Dream Subspace: model-generated calibration and LLM subspace tools",
    )
    parser.add_argument("--version", action="version", version=f"dream-subspace {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_q = sub.add_parser("quant", help="Simulated DreamQuant or DreamAWQ with BOS or audio calibration")
    p_q.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    p_q.add_argument("--method", choices=["dreamawq", "dreamquant"], default="dreamawq")
    p_q.add_argument("--bits", type=int, default=3, choices=[2, 3, 4])
    p_q.add_argument("--group-size", type=int, default=128)
    p_q.add_argument("--n-dreams", type=int, default=64)
    p_q.add_argument("--layer-path", default=None, help="Custom dotted decoder ModuleList path")
    p_q.add_argument("--save", default=None, help="Optional output directory to save quantized checkpoint")

    p_s = sub.add_parser("split", help="Real bit-packed 2-bit DreamSplit with a shared INT8 core")
    p_s.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    p_s.add_argument("--rank", type=int, default=64)
    p_s.add_argument("--group-size", type=int, default=64)
    p_s.add_argument("--n-dreams", type=int, default=64)
    p_s.add_argument("--include-moe", action="store_true", help="Also bit-pack the experts of sparse MoE blocks")
    p_s.add_argument("--layer-path", default=None, help="Custom dotted decoder ModuleList path")
    p_s.add_argument("--save", default=None, help="Optional path (.pt) to save loadable DreamSplit checkpoint")
    for command in (p_q, p_s):
        command.add_argument("--audio", action="append", metavar="WAV",
                             help="Unlabeled calibration WAV for a speech checkpoint (repeatable)")
        command.add_argument("--seq-len", type=int, default=128,
                             help="BOS sample length, or maximum new decoder tokens per audio clip")

    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    config = AutoConfig.from_pretrained(args.model)
    speech = is_speech_model(config)
    if bool(args.audio) != speech:
        parser.error("Speech checkpoints require --audio; text checkpoints use BOS calibration")
    if args.seq_len < 1:
        parser.error("--seq-len must be positive")
    processor = AutoProcessor.from_pretrained(args.model) if speech else AutoTokenizer.from_pretrained(args.model)
    # Use `torch_dtype=` for compatibility across transformers 4.45 through 5.x!
    model = auto_model_class(config).from_pretrained(
        args.model, config=config, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device).eval()
    calibration = (
        speech_calibration_batches(model, processor, args.audio, max_new_tokens=args.seq_len)
        if speech else None
    )
    tokenizer = None if speech else processor

    if args.cmd == "quant":
        quantize_model_dream(
            model, tokenizer, bits=args.bits, group_size=args.group_size, method=args.method,
            n_dreams=args.n_dreams, seq_len=args.seq_len, layer_path=args.layer_path,
            calibration_batches=calibration,
        )
        print(f"Quantized {args.model} via {args.method} (W{args.bits}G{args.group_size}).")
        if args.save:
            model.save_pretrained(args.save)
            processor.save_pretrained(args.save)
            print(f"Saved quantized checkpoint to {args.save}")
    elif args.cmd == "split":
        pack_model_dreamsplit_2bit(
            model, tokenizer, rank=args.rank, group_size=args.group_size,
            n_dreams=args.n_dreams, seq_len=args.seq_len,
            include_moe=args.include_moe, layer_path=args.layer_path, calibration_batches=calibration,
        )
        calibration_source = "audio" if speech else "BOS samples"
        print(f"Packed {args.model} into 2-bit residual + INT8 core (r={args.rank}, {calibration_source}).")
        if args.save:
            save_dreamsplit_2bit(model, args.save, model_id=args.model)
            print(f"Saved loadable DreamSplit checkpoint to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
