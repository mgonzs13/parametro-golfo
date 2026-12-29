# MoE looped para minigolfo — Plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar y validar con una prueba corta el modelo `moe_loop` con GQA-2, QK-Norm, RMSNorm, SwiGLU denso, 4 expertos y `d_interno=800`, MoE looped ×2 en 8 de las 12 capas, exportable a Hugging Face y con auditoría de FLOPs.

**Architecture:** Transformer causal de 12 capas con atención GQA-2, QK-Norm y RMSNorm en todas las capas; 4 bloques densos (capas 1–2 y 11–12) con SwiGLU de oculta 2048 y 8 bloques con atención normal más una subcapa MoE looped (capas 3–10) con expertos GELU. El MoE tiene top-1 sobre 4 expertos más un experto compartido, con pesos compartidos entre las dos pasadas de cada capa. Se entrena con la receta del baseline y se exporta como `PreTrainedModel` propio.

**Tech Stack:** Python 3.12, PyTorch 2.14, transformers 4.57–4.x, lm-eval 0.4.13, pyarrow, unittest.

**Spec:** `docs/superpowers/specs/2026-12-29-moe-looped-design.md`

## Global Constraints

- Dataset: `rubenfb23/parametro-golfo-train`, revisión `afaac338583a34e7437504a26f2bfb12f7424285`, sin barajar; minigolfo = 500.000 filas; golfo = 2.000.000 filas.
- Tokenizador oficial: `tokenizer/spanislm-16k-baseline/tokenizer.json`; vocabulario 16.384; `<bos>=0`, `<eos>=1`.
- Entrada `tokens[:-1]`, objetivo `tokens[1:]`; contexto 1.000; lote 128 bloques.
- Receta: AdamW, β=(0,9, 0,95), weight decay 0,1 en matrices, lr 6e-4, warmup 2 %, coseno hasta 10 %, clip 1,0, BF16, semilla 101, `torch.compile`.
- Minigolfo: 3.906 pasos = 499.968.000 tokens; golfo: 15.625 pasos. Presupuesto: `3e17` FLOPs.
- Checkpoints: 10/25/50/75/100 %, en `ck_010`, `ck_025`, `ck_050`, `ck_075`, `ck_100`.
- Parámetros esperados: totales `97215792`; activos únicos `67724592`; ejecutados/token `87416144`.
- FLOPs esperados en minigolfo: `flops_6nd=262231648100352000`, `flops_attention=27673876758528000`, `flops_total=289905524858880000`, margen `10094475141120000`.
- Modelo HF propio con `trust_remote_code=True`; evaluación con `prefix_token_id=1`; no ejecutar minigolfo completo sin validar antes la prueba corta con el usuario.
- No modificar `baseline/` ni el examen.

## Review Focus

- **Causalidad:** cambiar tokens futuros no debe alterar logits pasados, aun con dos pasadas MoE y condicionamiento por loop.
- **Auxiliar del router:** la pérdida auxiliar debe acumularse en las 16 llamadas (8 capas × 2 pasadas) y llegar al grafo de gradientes, sin alterar los logits de evaluación.
- **Puerta de FLOPs:** el entrenador debe abortar antes del primer paso si el recuento exacto supera `3e17`; un `--pasos` corto no debe desactivar la comprobación.
- **Roundtrip HF:** cargar el checkpoint exportado con `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` debe reproducir exactamente los logits del modelo de entrenamiento, incluido el loop y las dos pasadas.
- **Reanudación:** cambiar arquitectura, `microbatch`, calendario u optimizador debe rechazar `resume.pt` con un mensaje que nombre el campo cambiado.

---

### Task 1: Modelo `MoELoopedLM` y recuento de parámetros

**Files:**
- Create: `moe_looped/__init__.py`
- Create: `moe_looped/model.py`
- Create: `moe_looped/test_moe_looped.py`

**Interfaces:**
- Produce: `MoELoopedConfig(PretrainedConfig)` con defaults del spec.
- Produce: `MoELoopedLM(config: MoELoopedConfig) -> nn.Module`; `forward(idx: LongTensor[B,T]) -> tuple[Tensor[B,T,V], Tensor]` (logits en el dtype de entrada o float, auxiliar escalar en float32).
- Produce: `MoELoopedForCausalLM(PreTrainedModel)` con `forward(input_ids, attention_mask=None, labels=None) -> CausalLMOutput` usando `self.model = MoELoopedLM(config)`.
- Produce: `parameter_counts(net: MoELoopedLM) -> dict[str, int]` con claves `total`, `active_unique`, `executed`.

- [ ] **Step 1: Escribir los tests que fallan**

En `moe_looped/test_moe_looped.py`, con `unittest`:

```python
def small_config():
    return MoELoopedConfig(vocab_size=64, hidden_size=32, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, num_hidden_layers=4, intermediate_size=64,
        moe_intermediate_size=48, num_experts=3, dense_pre=1, moe_layers=2,
        dense_post=1, loops=2, max_position_embeddings=16)

def test_parametros_exactos(self):
    torch.manual_seed(0)
    with torch.device("meta"):
        net = MoELoopedLM(MoELoopedConfig())
    self.assertEqual(parameter_counts(net), {
        "total": 97215792, "active_unique": 67724592, "executed": 87416144})

def test_forma_y_auxiliar(self):
    net = MoELoopedLM(small_config())
    logits, aux = net(torch.randint(0, 64, (2, 8)))
    self.assertEqual(tuple(logits.shape), (2, 8, 64))
    self.assertTrue(torch.isfinite(aux))

def test_causalidad(self):
    net = MoELoopedLM(small_config()).eval()
    a = torch.randint(0, 64, (1, 8)); b = a.clone(); b[:, 5:] = (b[:, 5:] + 1) % 64
    with torch.no_grad():
        la, _ = net(a); lb, _ = net(b)
    torch.testing.assert_close(la[:, :5], lb[:, :5])

def test_gradiente_del_router(self):
    net = MoELoopedLM(small_config())
    logits, aux = net(torch.randint(0, 64, (2, 8)))
    (logits.float().mean() + aux).backward()
    routers = [p for n, p in net.named_parameters() if "router" in n]
    self.assertEqual(len(routers), 2 * 2)  # 2 capas MoE, 2 pesos (weight/bias)
    self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in routers))
```

- [ ] **Step 2: Ejecutar los tests para verlos fallar**

Run: `python moe_looped/test_moe_looped.py`
Expected: FAIL porque `moe_looped/model.py` no existe.

- [ ] **Step 3: Implementar `moe_looped/model.py`**

Incluir:
- `rope_cache(length, head_dim, device, base=10000.0)`, `rotate(x, cos, sin)`.
- `RMSNorm` propio con peso de `width` (sin bias, eps=1e-6) para todas las normalizaciones; `QK-Norm` = RMSNorm por cabeza con peso de `head_dim` (compartido entre cabezas) aplicado a Q y K antes de RoPE.
- `Block`: atención GQA-2 con `qkv` separado (`q: 768→768`, `k: 768→2*64`, `v: 768→2*64`, con bias), `proj: 768→768` con bias; SDPA causal con `enable_gqa=True` y K/V repetidas por `repeat_interleave(num_attention_heads // num_key_value_heads, dim=1)` si hace falta; SwiGLU denso sin bias: `gate: 768→2048`, `up: 768→2048`, `down: 2048→768`, salida `down(silu(gate(x)) * up(x))`.
- `MoEBlock`: `ln1`, atención GQA-2 con QK-Norm; `ln_moe = RMSNorm(width)`; por pasada `escala` y `sesgo` vectores `width` (`nn.Parameter`) y `alpha` escalar (`nn.Parameter` inicializado a 1.0); `router = nn.Linear(width, num_experts)` **con bias**; `shared = nn.Sequential(Linear(width, moe_intermediate_size, bias=False), GELU, Linear(moe_intermediate_size, width, bias=False))` o equivalente; `experts = nn.ModuleList` de MLPs GELU sin bias de `moe_intermediate_size=800`.
  - Forward:
    ```text
    h = ln_moe(x) * (1 + escala[k]) + sesgo[k]
    scores = router(h).float()
    p = scores.softmax(-1)
    top_p, top_i = p.max(-1)
    MoE(h) = shared(h) + top_p.unsqueeze(-1) * expert_{top_i}(h)
    balance += (p.mean(0) * F.one_hot(top_i, E).float().mean(0) * E).sum()
    x = x + alpha[k] * MoE(h)
    ```
  - Router y MLPs se ejecutan en float32/bf16 según autocast; los logits de salida usan `F.linear(self.ln(x), self.emb.weight)` compartido.
- `MoELoopedLM`: `emb`, `pre` (2 bloques dense), `central` (8 `MoEBlock`), `post` (2 bloques dense), `ln` final RMSNorm; cos/sin RoPE como buffers no persistentes; `forward` devuelve `(logits, aux)` y `aux` es la suma de las 16 pérdidas de balanceo (sin multiplicar por 0,001; el factor vive en `train.py`).
- `MoELoopedConfig` con los defaults exactos del spec; `MoELoopedForCausalLM` con `self.model = MoELoopedLM(config)`, `get_input_embeddings`/`get_output_embeddings` devolviendo `self.model.emb` y `CausalLMOutput`; registrar ambos para auto class.
- `parameter_counts(net)`: `total = sum(p.numel())`; `active_unique = total - moe_layers*(experts-1)*2*width*d_inner` (usando la config del modelo); `executed = active_unique + moe_layers*(loops-1)*(ln_moe + router + 2*2*width*d_inner)` con `ln_moe = width` (RMSNorm), `router = width*experts + experts` (los parámetros de condicionamiento son distintos por pasada y ya están en `active_unique`). Verificar que con la config por defecto da los tres valores de Global Constraints.

- [ ] **Step 4: Ejecutar los tests para verlos pasar**

Run: `python moe_looped/test_moe_looped.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add moe_looped/__init__.py moe_looped/model.py moe_looped/test_moe_looped.py
git commit -m "feat: add MoE looped model with GQA-2 and parameter counts"
```

---

### Task 2: Auditoría de FLOPs y puerta de presupuesto

**Files:**
- Create: `moe_looped/flops.py`
- Modify: `moe_looped/test_moe_looped.py`

**Interfaces:**
- Consumes: `parameter_counts()` de Task 1.
- Produce: `flops_report(executed_params: int, tokens: int, *, layers=12, heads=12, head_dim=64, context=1000, budget=300_000_000_000_000_000) -> dict` con claves `tokens`, `flops_6nd`, `flops_attention`, `flops_total`, `budget`, `margin`, `ok`.
- Produce: `assert_budget(report: dict) -> None`; lanza `ValueError` si `report["ok"]` es falso.

- [ ] **Step 1: Escribir los tests que fallan**

Añadir en `moe_looped/test_moe_looped.py`:

```python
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
```

- [ ] **Step 2: Ejecutar los tests para verlos fallar**

Run: `python moe_looped/test_moe_looped.py`
Expected: FAIL porque `moe_looped/flops.py` no existe.

- [ ] **Step 3: Implementar `moe_looped/flops.py`**

Fórmulas exactas:
- `flops_6nd = 6 * executed_params * tokens`.
- `flops_attention = 3 * (context * (context + 1) // 2) * 2 * head_dim * heads * layers * (tokens // context + (1 if tokens % context else 0))` (QK y AV causales directos; ×3 por ida y vuelta). Para `tokens=499968000` y `context=1000` debe dar `27673876758528000`.
- `flops_total = flops_6nd + flops_attention`; `margin = budget - flops_total`; `ok = margin >= 0`.
- `assert_budget` lanza `ValueError(f"presupuesto de FLOPs superado: {report['flops_total']} > {report['budget']}")`.

- [ ] **Step 4: Verificar los tests**

Run: `python moe_looped/test_moe_looped.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add moe_looped/flops.py moe_looped/test_moe_looped.py
git commit -m "feat: add FLOP budget audit for MoE looped"
```

---

### Task 3: Exportación a Hugging Face y roundtrip

**Files:**
- Create: `moe_looped/export.py`
- Modify: `moe_looped/test_moe_looped.py`

**Interfaces:**
- Consumes: `MoELoopedLM`, `MoELoopedConfig`, `MoELoopedForCausalLM` de Task 1.
- Produce: `save_hf(net: MoELoopedLM, out: Path) -> None`; escribe `config.json`, `model.safetensors`, `modeling_moe_looped.py`, y el tokenizador oficial en `out`.

- [ ] **Step 1: Escribir el test que falla**

```python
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
```

- [ ] **Step 2: Ejecutar el test para verlo fallar**

Run: `python moe_looped/test_moe_looped.py`
Expected: FAIL porque `save_hf` no existe.

- [ ] **Step 3: Implementar `moe_looped/export.py`**

- Copiar `moe_looped/model.py` a `out/modeling_moe_looped.py`.
- Instanciar `MoELoopedForCausalLM(net.config)`, cargar `state_dict` con prefijo `model.` (`{"model." + k: v for k, v in net.state_dict().items()}`), configurar `auto_map`:
  - `AutoConfig`: `modeling_moe_looped.MoELoopedConfig`
  - `AutoModelForCausalLM`: `modeling_moe_looped.MoELoopedForCausalLM`
- Guardar con `save_pretrained(out)` o `safetensors.torch.save_file`; escribir `config.json` con los campos de arquitectura y `auto_map`; copiar `tokenizer/spanislm-16k-baseline/tokenizer.json` y crear tokenizer `PreTrainedTokenizerFast` con `bos_token="<bos>"`, `eos_token="<eos>"` y guardarlo en `out`.
- No usar rutas relativas dentro de `modeling_moe_looped.py`: debe ser autocontenido (solo imports de torch/transformers).

- [ ] **Step 4: Verificar el roundtrip**

Run: `python moe_looped/test_moe_looped.py`
Expected: PASS (incluido `test_export_roundtrip`).

- [ ] **Step 5: Commit**

```bash
git add moe_looped/export.py moe_looped/test_moe_looped.py
git commit -m "feat: export MoE looped checkpoints to Hugging Face format"
```

---

### Task 4: Entrenador, configuración y reanudación

**Files:**
- Create: `moe_looped/train.py`
- Modify: `moe_looped/test_moe_looped.py`

**Interfaces:**
- Consumes: `MoELoopedLM`, `MoELoopedConfig`, `parameter_counts` (Task 1); `flops_report`, `assert_budget` (Task 2); `save_hf` (Task 3).
- Produce: `parse_args(argv=None)`, `run_config(args, world) -> dict`, `load_resume(path, config, total) -> dict | None`, `lr_at(step, total)`, `build_optimizer(net)`, `load_rows(stage)`, `main()`.

- [ ] **Step 1: Escribir los tests que fallan**

```python
def test_rutas_y_reanudacion(self):
    base = ROOT / "resultados/moe_looped"
    self.assertEqual(parse_args([]).salida, base / "minigolfo/moe-loop-gqa2-e4-d800-s101")
    self.assertEqual(parse_args(["--etapa", "golfo"]).salida, base / "golfo/moe-loop-gqa2-e4-d800-s101")
    args = parse_args(["--variante", "prueba", "--semilla", "102", "--pasos", "40"])
    self.assertEqual(args.salida, base / "minigolfo/prueba-s102-p40")

def test_config_incompatible(self):
    args = parse_args(["--pasos", "40"])
    cfg = run_config(args, 1)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "resume.pt"
        torch.save({"config": cfg, "total": 40, "step": 10, "elapsed": 0.5,
                    "model": {}, "opt": {}}, p)
        with self.assertRaisesRegex(ValueError, "microbatch"):
            load_resume(p, {**cfg, "microbatch": 4}, 40)
        with self.assertRaisesRegex(ValueError, "modelo_sha256"):
            load_resume(p, {**cfg, "modelo_sha256": "otro"}, 40)
```

- [ ] **Step 2: Ejecutar los tests para verlos fallar**

Run: `python moe_looped/test_moe_looped.py`
Expected: FAIL porque `moe_looped/train.py` no existe.

- [ ] **Step 3: Implementar `moe_looped/train.py`**

- Copiar la estructura de `baseline/train.py` y adaptarla:
  - `STAGES = {"minigolfo": {"tokens": 500_000_000, "ficheros": 1}, "golfo": {"tokens": 2_000_000_000, "ficheros": 4}}`.
  - `BATCH=128`, `CTX=1000`, `SEED=101`, `LR=6e-4`, `BETAS=(0.9, 0.95)`, `WEIGHT_DECAY=0.1`, `CLIP=1.0`, `WARMUP=0.02`, `FLOOR=0.1`, `CHECKPOINTS=(0.10,0.25,0.50,0.75,1.00)`.
  - Defaults: `--variante moe-loop-gqa2-e4-d800`, `--microbatch 2`, `--no-compile` opcional, `--etapa minigolfo`, `--pasos`.
  - `run_config`: incluir `etapa`, `variante`, `semilla`, `pasos`, `dataset`, `revision`, `arquitectura` completa (dimensiones, GQA, expertos, `d_interno`, loops), `modelo_sha256` del fuente de `model.py`, `calendario_sha256`, `optimizador_sha256`, `vocab`, `contexto`, `lote`, `microbatch`, `gpus`, `compile`, `lr`, `betas`, `weight_decay`, `clip`, `warmup`, `floor`.
  - `load_resume`: rechazar si falta `config`, si cambia cualquier campo o si cambia `total`; mensaje que liste los campos cambiados.
  - `main`: construir `MoELoopedLM(MoELoopedConfig())`; antes del primer paso calcular `parameter_counts(net)`, `flops_report(executed, total * BATCH * CTX)` y llamar a `assert_budget`. Entrenar con `loss = F.cross_entropy(...) + 0.001 * aux`, escalando por `len(chunk) / BATCH`; `torch.autocast("cuda", dtype=torch.bfloat16)`; recorte de gradiente; guardar `log.jsonl`, `resumen.json` y `resume.pt`; en cada corte llamar a `save_hf(net, out / f"ck_{cut:03d}")`.
  - `resumen.json` debe incluir `parametros` (total), `parametros_activos` (active_unique), `parametros_ejecutados` (executed), `flops_6nd`, `flops_attention`, `flops_total`, `presupuesto_flops`, `tokens`, `horas_gpu`, `tokens_por_s`, `vram_max_gb`, `dataset`, `revision`, `torch`, `parcial`.
  - Aceptar 1 GPU o DDP como el baseline; `--microbatch` bajo para 8 GB.

- [ ] **Step 4: Verificar tests y comprobación de sintaxis**

Run: `python -m py_compile moe_looped/train.py moe_looped/model.py moe_looped/flops.py moe_looped/export.py && python moe_looped/test_moe_looped.py`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add moe_looped/train.py moe_looped/test_moe_looped.py
git commit -m "feat: add MoE looped trainer with resume and FLOP gate"
```

---

### Task 5: README, suite completa y prueba corta

**Files:**
- Create: `moe_looped/README.md`
- Modify: `moe_looped/test_moe_looped.py` si hace falta para ejecutar la suite completa.

**Interfaces:**
- Consumes: todo lo anterior.

- [ ] **Step 1: Escribir `moe_looped/README.md`**

Incluir: arquitectura (GQA-2, QK-Norm, RMSNorm, SwiGLU denso, 8 capas MoE looped, E=4, `d_interno=800`, router lineal con bias, 2 pasadas, auxiliar 0.001), tabla de parámetros y FLOPs, comando de prueba corta, comando de evaluación con `lm-eval` y `prefix_token_id=1`, y advertencia de no lanzar minigolfo completo sin validar la prueba corta.

- [ ] **Step 2: Ejecutar verificaciones del repositorio**

Run:
```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python moe_looped/test_moe_looped.py
```
Expected: `Tokenizador verificado`, `RESULTADO: ok`, todos los tests PASS.

- [ ] **Step 3: Prueba corta en la GPU**

Run (con `.venv` activado y `datos/` presente):
```bash
python moe_looped/train.py --pasos 40 --microbatch 2 --no-compile
```
Expected: termina sin NaN; imprime `log.jsonl` y `resumen.json`; `resumen["parcial"] is True`; `parametros` = `97215792`; pérdida inicial y final finitas; medir tokens/s y VRAM. Repetir con `torch.compile` si la memoria y el tiempo lo permiten. No lanzar minigolfo completo: informar al usuario de los resultados y esperar su validación.

- [ ] **Step 4: Commit final**

```bash
git add moe_looped/README.md moe_looped/test_moe_looped.py
git commit -m "docs: document MoE looped variant and smoke-test workflow"
```
