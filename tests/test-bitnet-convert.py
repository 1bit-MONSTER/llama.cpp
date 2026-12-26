import json, os, shutil, sys, tempfile, subprocess as sp
from pathlib import Path
import torch
from safetensors.torch import save_file

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "gguf-py"))
import gguf

torch.manual_seed(4892)
for act in (None, "relu2", "silu", "bogus"):
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        src = base / "bitnet"
        src.mkdir()
        cfg = dict(
            model_type="llama" if act == "silu" else "bitnet",
            architectures=[
                "BitNetForCausalLM" if act == "relu2" else "BitnetForCausalLM"
            ],
            vocab_size=50257,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=64,
            rms_norm_eps=1e-5,
            tie_word_embeddings=True,
            bos_token_id=50256,
            eos_token_id=50256,
        )
        if act:
            cfg["hidden_act"] = act
        (src / "config.json").write_text(json.dumps(cfg))
        for name in ("merges.txt", "tokenizer_config.json", "vocab.json"):
            shutil.copy(root / "tests/data/gpt2-tokenizer" / name, src / name)
        from transformers import GPT2TokenizerFast

        GPT2TokenizerFast(
            vocab_file=str(src / "vocab.json"), merges_file=str(src / "merges.txt")
        ).save_pretrained(src)
        t = {
            "model.embed_tokens.weight": torch.randn(50257, 64),
            "model.norm.weight": torch.ones(64),
        }
        for n, shape in [
            ("input_layernorm", (64,)),
            ("post_attention_layernorm", (64,)),
            (
                "self_attn." + ("attn_sub_norm" if act == "relu2" else "inner_attn_ln"),
                (64,),
            ),
            ("mlp." + ("ffn_sub_norm" if act == "relu2" else "ffn_layernorm"), (128,)),
            ("mlp.gate_proj", (128, 64)),
            ("mlp.up_proj", (128, 64)),
            ("mlp.down_proj", (64, 128)),
        ] + [("self_attn." + k + "_proj", (64, 64)) for k in "qkvo"]:
            t["model.layers.0." + n + ".weight"] = torch.randn(*shape)
        save_file(t, str(src / "model.safetensors"))
        dst = base / "out.gguf"
        r = sp.run(
            [
                sys.executable,
                str(root / "convert_hf_to_gguf.py"),
                "--outtype",
                "f32",
                "--outfile",
                str(dst),
                str(src),
            ],
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONPATH=str(root / "gguf-py")),
        )
        if act == "bogus":
            assert (
                r.returncode
                and "unsupported BitNet hidden activation: bogus" in r.stderr
            ), r.stderr[-500:]
            print("unknown activation refused during conversion")
            continue
        assert not r.returncode, r.stderr[-750:]
        reader = gguf.GGUFReader(dst)
        key = reader.get_field("bitnet.hidden_activation")
        assert (key.contents() if key else None) == act, (
            act,
            key.contents() if key else None,
        )
        names = {t.name for t in reader.tensors}
        assert {"blk.0.attn_sub_norm.weight", "blk.0.ffn_sub_norm.weight"} <= names
        assert reader.get_field("tokenizer.ggml.model").contents() == "gpt2"
        print(act, len(names), "tensors, activation metadata, BPE, aliases passed")
