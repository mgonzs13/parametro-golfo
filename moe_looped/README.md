# MoE looped para Minigolfo

Variante experimental del baseline: Transformer causal de 12 capas con atención **GQA-2**, **QK-Norm**, **RMSNorm**, **SwiGLU** en los bloques densos y una subcapa **MoE looped** en las capas 3–10. La atención se ejecuta una sola vez por capa; el MoE se repite dos veces con los mismos pesos.

## Arquitectura

- 12 capas, ancho 768, 12 cabezas de 64 dimensiones; GQA con 2 cabezas K/V.
- Capas 1–2 y 11–12: bloque denso con RMSNorm, atención GQA-2 + QK-Norm y SwiGLU `768 → 2048 → 768` (sin bias).
- Capas 3–10: bloque con atención GQA-2 + QK-Norm y subcapa MoE looped ×2.
- MoE: router lineal `768 → 4` con bias, top-1 con softmax, sin descarte por capacidad; un experto compartido y 4 expertos enrutados con MLP GELU `768 → 800 → 768` sin bias.
- `escala[k]` y `sesgo[k]`: vectores de 768 por pasada; `alpha[k]`: escalar por pasada inicializado a 1,0. Pesos del router, compartido y expertos compartidos entre las dos pasadas y entre capas no.
- Pérdida auxiliar de balanceo: `0,001 × suma(balance)` sobre las 16 llamadas al router (8 capas × 2 pasadas).
- Embedding compartido entrada/salida `16.384 × 768`; contexto 1.000; RoPE θ = 10.000; RMSNorm eps = 1e-6; QK-Norm RMSNorm por cabeza sobre Q y K antes de RoPE.
- Inicialización residual: las salidas de `proj`, `down` y expertos usan `N(0, 0.02 / sqrt(2 × 20))` con `20 = 12` bloques + `8` segundas pasadas MoE (std ≈ 0,00316); Q/K/V y el resto usan `N(0, 0.02)`.
- Logging: `log.jsonl` guarda `perdida`, `aux_balanceo` (media de la suma de balanceo) y `expertos` (fracción de tokens por experto); `resumen.json` guarda los FLOPs de la etapa completa y los de la ejecución parcial si la hay.

## Parámetros y FLOPs

| Concepto | Valor |
|---|---:|
| Parámetros totales únicos | 97.215.792 |
| Parámetros activos únicos/token | 67.724.592 |
| Parámetros ejecutados/token (2 pasadas MoE) | 87.416.144 |
| Expertos no elegidos (inactivos) | 29.491.200 |
| `6 × N_ejecutado × D` en minigolfo | 2,622316 × 10¹⁷ (87,41 %) |
| Atención QK/AV explícita | 2,767388 × 10¹⁶ (9,22 %) |
| Total estimado | 2,899055 × 10¹⁷ (96,64 %) |
| Margen frente a `3 × 10¹⁷` | 1,009448 × 10¹⁶ (3,36 %) |

El entrenador calcula el presupuesto de la **etapa completa** antes del primer paso (incluso con `--pasos` corto) y aborta si supera el límite de la etapa: `3 × 10¹⁷` en minigolfo y `1,2 × 10¹⁸` en golfo. El golfo de esta arquitectura suma `1,159696 × 10¹⁸` FLOPs estimados (margen ~3,36 %).

## Entorno

Desde la raíz:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' torch pyarrow safetensors
```

## Entrenamiento

```bash
python moe_looped/train.py --pasos 40 --microbatch 2 --no-compile
```

Salida por defecto: `resultados/moe_looped/minigolfo/moe-loop-gqa2-e4-d800-s101-p40/` (con `--pasos`). Para minigolfo completo, quita `--pasos`; para golfo, añade `--etapa golfo`. Usa `--microbatch` según la VRAM disponible y `--salida` para una carpeta concreta. Cada checkpoint se guarda en formato Hugging Face propio (`config.json`, `model.safetensors`, `modeling_moe_looped.py` y tokenizador oficial) y se puede cargar con `trust_remote_code=True`.

En una **RTX 4080 SUPER de 16 GB**, usa `--microbatch 8` como punto de partida y sube a 12 o 16 si `nvidia-smi` deja margen; si hay OOM, baja a 4. Para medir antes de lanzar:

```bash
python moe_looped/train.py --pasos 40 --microbatch 8
```

El tiempo total aproximado se estima con los `tokens_por_s` de esa prueba: `horas ≈ 500_000_000 / tokens_por_s / 3600` para minigolfo (×4 para golfo). El bloque final `resumen.json` guarda la medición de VRAM y tokens/s.

> No lanzar minigolfo completo hasta validar la prueba corta y revisar pérdida, tokens/s, VRAM y balance de expertos.

## Evaluación

Con `lm-eval[hf]==0.4.13` y `transformers>=4.57,<5`:

```bash
run=resultados/moe_looped/minigolfo/moe-loop-gqa2-e4-d800-s101
lm_eval --model hf \
  --model_args pretrained=$run/ck_100,prefix_token_id=1,trust_remote_code=True \
  --tasks spanislm_bpb_heldout \
  --include_path evals/bpb_heldout/tasks \
  --batch_size 1 \
  --output_path resultados/eval/moe-loop/ck_100
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/eval/moe-loop/ck_100
```

Para una prueba de carga, añade `--limit 2` y usa otra carpeta de salida; el agregador oficial rechaza `--limit` y recuentos incompletos. El modelo requiere `--batch_size 1` (no admite relleno a la izquierda) y `trust_remote_code=True`; si usas el evaluador automático de los cinco checkpoints, p. ej.:

```bash
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/moe_looped/minigolfo/moe-loop-gqa2-e4-d800-s101 \
  --salida resultados/eval-moe-loop --model-args-extra trust_remote_code=True --batch-size 1
```

Repite con `ck_010`, `ck_025`, `ck_050`, `ck_075` y `ck_100`. La métrica principal es el BPB ponderado `0,40×ES + 0,20×CA + 0,20×GL + 0,20×EU`; COPA e IberoBench son opcionales y no entran en la métrica principal.
