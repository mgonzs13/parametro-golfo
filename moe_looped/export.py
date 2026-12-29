"""Exportación de checkpoints MoE looped a mi propia clase HF con trust_remote_code."""
import json
import shutil
from pathlib import Path

from safetensors.torch import save_file
from transformers import PreTrainedTokenizerFast

from moe_looped.model import MoELoopedForCausalLM

ROOT = Path(__file__).resolve().parents[1]
MODEL_SRC = Path(__file__).resolve().with_name("model.py")
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"


def save_hf(net, out) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = net.config
    config.auto_map = {
        "AutoConfig": "modeling_moe_looped.MoELoopedConfig",
        "AutoModelForCausalLM": "modeling_moe_looped.MoELoopedForCausalLM",
    }
    hf = MoELoopedForCausalLM(config)
    hf.load_state_dict({"model." + k: v for k, v in net.state_dict().items()}, strict=True)
    state = {k: v.detach().cpu().contiguous() for k, v in hf.state_dict().items()}
    save_file(state, out / "model.safetensors")
    cfg = config.to_dict()
    cfg["architectures"] = ["MoELoopedForCausalLM"]
    cfg["auto_map"] = config.auto_map
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(MODEL_SRC, out / "modeling_moe_looped.py")
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )
    tok.save_pretrained(out)
