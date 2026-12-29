import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_looped.export import save_hf  # noqa: E402
from moe_looped.flops import assert_budget, flops_report  # noqa: E402
from moe_looped.model import (  # noqa: E402
    MoELoopedConfig,
    MoELoopedLM,
    parameter_counts,
)
from moe_looped.train import load_resume, parse_args, run_config  # noqa: E402


def small_config():
    return MoELoopedConfig(
        vocab_size=64,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=4,
        intermediate_size=64,
        moe_intermediate_size=48,
        num_experts=3,
        dense_pre=1,
        moe_layers=2,
        dense_post=1,
        loops=2,
        max_position_embeddings=16,
    )


class ModeloTest(unittest.TestCase):
    def test_parametros_exactos(self):
        torch.manual_seed(0)
        with torch.device("meta"):
            net = MoELoopedLM(MoELoopedConfig())
        self.assertEqual(
            parameter_counts(net),
            {"total": 97215792, "active_unique": 67724592, "executed": 87416144},
        )

    def test_forma_y_auxiliar(self):
        net = MoELoopedLM(small_config())
        logits, aux = net(torch.randint(0, 64, (2, 8)))
        self.assertEqual(tuple(logits.shape), (2, 8, 64))
        self.assertTrue(torch.isfinite(aux))

    def test_causalidad(self):
        net = MoELoopedLM(small_config()).eval()
        a = torch.randint(0, 64, (1, 8))
        b = a.clone()
        b[:, 5:] = (b[:, 5:] + 1) % 64
        with torch.no_grad():
            la, _ = net(a)
            lb, _ = net(b)
        torch.testing.assert_close(la[:, :5], lb[:, :5])

    def test_gradiente_del_router(self):
        net = MoELoopedLM(small_config())
        logits, aux = net(torch.randint(0, 64, (2, 8)))
        (logits.float().mean() + aux).backward()
        routers = [p for n, p in net.named_parameters() if "router" in n]
        self.assertEqual(len(routers), 2 * 2)  # 2 capas MoE, 2 pesos (weight/bias)
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in routers))


class ExportTest(unittest.TestCase):
    def test_export_roundtrip(self):
        net = MoELoopedLM(small_config()).eval()
        with tempfile.TemporaryDirectory() as d:
            save_hf(net, Path(d))
            loaded = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True).eval()
            idx = torch.randint(0, 64, (1, 8))
            with torch.no_grad():
                want, _ = net(idx)
                got = loaded(idx).logits
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
            self.assertTrue((Path(d) / "modeling_moe_looped.py").exists())
            self.assertTrue((Path(d) / "tokenizer.json").exists())


class TrainTest(unittest.TestCase):
    def test_rutas_y_reanudacion(self):
        base = ROOT / "resultados/moe_looped"
        self.assertEqual(parse_args([]).salida, base / "minigolfo/moe-loop-gqa2-e4-d800-s101")
        self.assertEqual(
            parse_args(["--etapa", "golfo"]).salida,
            base / "golfo/moe-loop-gqa2-e4-d800-s101",
        )
        args = parse_args(["--variante", "prueba", "--semilla", "102", "--pasos", "40"])
        self.assertEqual(args.salida, base / "minigolfo/prueba-s102-p40")

    def test_config_incompatible(self):
        args = parse_args(["--pasos", "40"])
        cfg = run_config(args, 1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "resume.pt"
            torch.save(
                {"config": cfg, "total": 40, "step": 10, "elapsed": 0.5, "model": {}, "opt": {}},
                p,
            )
            with self.assertRaisesRegex(ValueError, "microbatch"):
                load_resume(p, {**cfg, "microbatch": 4}, 40)
            with self.assertRaisesRegex(ValueError, "modelo_sha256"):
                load_resume(p, {**cfg, "modelo_sha256": "otro"}, 40)


class FlopsTest(unittest.TestCase):
    def test_flops_minigolfo(self):
        r = flops_report(87416144, 3906 * 128 * 1000)
        self.assertEqual(r["flops_6nd"], 262231648100352000)
        self.assertEqual(r["flops_attention"], 27673876758528000)
        self.assertEqual(r["flops_total"], 289905524858880000)
        self.assertEqual(r["margin"], 10094475141120000)
        self.assertTrue(r["ok"])

    def test_puerta_presupuesto(self):
        r = flops_report(200_000_000, 3906 * 128 * 1000)
        with self.assertRaisesRegex(ValueError, "presupuesto de FLOPs"):
            assert_budget(r)


if __name__ == "__main__":
    unittest.main()
