import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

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
from moe_looped import train  # noqa: E402
from moe_looped.train import (  # noqa: E402
    budget_report,
    build_optimizer,
    load_resume,
    parse_args,
    run_config,
)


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

    def test_init_residual_no_toca_qkv(self):
        torch.manual_seed(0)
        net = MoELoopedLM(small_config())
        for name, p in net.named_parameters():
            if name.endswith((".q_proj.weight", ".k_proj.weight", ".v_proj.weight")):
                self.assertGreater(p.std().item(), 0.012, name)
            elif name.endswith((".proj.weight", ".down.weight")):
                self.assertLess(p.std().item(), 0.012, name)

    def test_auxiliar_es_suma_de_router(self):
        net = MoELoopedLM(small_config())
        calls = []
        handles = [
            block.router.register_forward_hook(lambda m, i, o: calls.append(o.detach()))
            for block in net.central
        ]
        try:
            logits, aux = net(torch.randint(0, 64, (2, 8)))
        finally:
            for h in handles:
                h.remove()
        self.assertEqual(len(calls), 2 * 2)  # 2 capas MoE × 2 pasadas
        expected = torch.zeros((), device=aux.device)
        for scores in calls:
            probs = scores.float().softmax(-1)
            top_i = probs.argmax(-1)
            onehot = torch.nn.functional.one_hot(top_i, num_classes=3).to(probs.dtype)
            expected = expected + (probs.mean(0) * onehot.mean(0) * 3).sum()
        torch.testing.assert_close(aux, expected)

    def test_16_llamadas_en_config_por_defecto(self):
        with torch.device("meta"):
            net = MoELoopedLM(MoELoopedConfig())
        self.assertEqual(len(net.central) * net.central[0].loops, 16)

    @unittest.skipUnless(torch.cuda.is_available(), "requiere CUDA")
    def test_grouped_mm_equivale_a_fallback(self):
        if not hasattr(torch.nn.functional, "grouped_mm"):
            self.skipTest("torch sin grouped_mm")
        torch.manual_seed(0)
        net = MoELoopedLM(small_config()).cuda().to(torch.bfloat16).eval()
        x = torch.randint(0, 64, (2, 8), device="cuda")
        for b in net.central:
            self.assertTrue(hasattr(b, "_use_grouped"))
            b._use_grouped = True
        logits1, aux1 = net(x)
        (logits1.float().mean() + aux1).backward()
        grads1 = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
        net.zero_grad(set_to_none=True)
        for b in net.central:
            b._use_grouped = False
        logits2, aux2 = net(x)
        (logits2.float().mean() + aux2).backward()
        grads2 = {n: p.grad for n, p in net.named_parameters() if p.grad is not None}
        torch.testing.assert_close(logits1, logits2, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(aux1, aux2, rtol=2e-2, atol=2e-2)
        self.assertEqual(set(grads1), set(grads2))
        for name in grads1:
            torch.testing.assert_close(grads1[name], grads2[name], rtol=5e-2, atol=5e-2)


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

    def test_optimizador_sin_decay_en_condicionamiento(self):
        net = MoELoopedLM(small_config())
        opt = build_optimizer(net)
        decay = {
            id(p)
            for g in opt.param_groups
            if g["weight_decay"] > 0
            for p in g["params"]
        }
        for block in net.central:
            self.assertNotIn(id(block.escala), decay)
            self.assertNotIn(id(block.sesgo), decay)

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
            for field in ("arquitectura", "calendario_sha256", "optimizador_sha256"):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    load_resume(p, {**cfg, field: "otro"}, 40)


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

    def test_presupuesto_golfo(self):
        r = budget_report(87416144, "golfo")
        self.assertEqual(r["flops_total"], 1159696320000000000)
        self.assertEqual(r["budget"], 1200000000000000000)
        self.assertTrue(r["ok"])

    def test_puerta_no_se_evade_con_pasos_cortos(self):
        with tempfile.TemporaryDirectory() as d, patch.object(
            train, "parse_args", return_value=types.SimpleNamespace(
                etapa="minigolfo", variante="x", semilla=101, salida=Path(d),
                microbatch=2, pasos=1, no_compile=True
            )
        ), patch.object(train, "load_resume", return_value=None), patch.object(
            train.torch.cuda, "set_device"
        ), patch.object(train, "MoELoopedLM") as model_cls, patch.object(
            train, "parameter_counts", return_value={"total": 1, "active_unique": 1, "executed": 1}
        ), patch.object(
            train, "budget_report", return_value={
                "ok": False, "flops_total": 310000000000000000,
                "budget": 300000000000000000,
            }
        ), patch.object(train, "load_rows", side_effect=AssertionError("load_rows llamado")):
            model_cls.return_value.cuda.return_value = object()
            with self.assertRaisesRegex(ValueError, "presupuesto de FLOPs"):
                train.main()


if __name__ == "__main__":
    unittest.main()
