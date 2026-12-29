# Diseño: MoE looped para minigolfo

Fecha: 2026-12-29
Estado: aprobado por el usuario (GQA-2 + E=4 + d_interno=800 + QK-Norm + RMSNorm + SwiGLU denso)

## 1. Intención y porqué

Probar una arquitectura **Transformer causal looped con subcapa MoE** dentro de las reglas de Parámetro golfo. El objetivo es conseguir la mejor BPB ponderada posible en minigolfo con el mismo presupuesto de cómputo y los mismos datos, tokenizador y examen que el baseline, y dejar una implementación reproducible y exportable a Hugging Face para evaluar con lm-eval.

La idea central es separar dos ejes:
- **Recurrencia solo en el MoE**: la atención se ejecuta una vez por capa; la subcapa MoE se ejecuta dos veces compartiendo pesos.
- **Capacidad total con coste activo controlado**: más expertos y MLP algo más ancho, manteniendo top-1 sin capacidad fija.

## 2. Objetivos y no-objetivos

### Objetivos
- Implementar un modelo causal de 12 capas con 8 capas MoE looped y 4 capas densas.
- Mantener el modelo por debajo de `3 × 10¹⁷` FLOPs en minigolfo con el recuento exacto de operaciones.
- Entrenar con el dataset oficial en orden y el tokenizador oficial, sin cambiar el examen.
- Guardar cinco checkpoints (10/25/50/75/100 %) en formato Hugging Face evaluables con lm-eval.
- Publicar parámetros totales y activos, FLOPs, tokens, tiempo, VRAM y evolución de pérdida.

### No-objetivos
- No es un envío al leaderboard ni una ejecución completa de golfo en esta primera entrega.
- No se cambia el examen, el tokenizador, los datos ni los pesos de evaluación.
- No se optimiza aún con XSA, gated attention, sliding window, MLA ni optimizadores alternativos.
- No se busca comparar aisladamente cada componente con ablaciones formales.

## 3. Restricciones duras

- Dataset: `rubenfb23/parametro-golfo-train`, revisión `afaac338583a34e7437504a26f2bfb12f7424285`, las primeras 500.000 filas para minigolfo y 2.000.000 para golfo, sin barajar.
- Tokenizador: `tokenizer/spanislm-16k-baseline/tokenizer.json` (16.384 tokens, `<bos>=0`, `<eos>=1`, sin padding).
- Secuencia: entrada `tokens[:-1]`, objetivo `tokens[1:]`; contexto 1.000.
- Examen: `evals/bpb_heldout`, `prefix_token_id=1`, pesos 0,40/0,20/0,20/0,20.
- Presupuesto: `3 × 10¹⁷` FLOPs en minigolfo; no hay límite duro de parámetros totales (100 M es orientativo), pero deben reportarse parámetros totales y activos.
- Checkpoints en los mismos porcentajes que el baseline.

## 4. Arquitectura

### 4.1 Configuración global
- Vocabulario: 16.384.
- Dimensión: 768.
- Cabezas de atención: 12; `head_dim=64`; GQA con 2 cabezas K/V (6 query heads por grupo).
- Capas: 12.
  - Capas 1–2: bloque dense del baseline.
  - Capas 3–10: bloque con atención GQA-2 y subcapa MoE looped ×2.
  - Capas 11–12: bloque dense.
- Contexto: 1.000 tokens.
- Embeddings: matriz compartida entrada/salida (`16.384 × 768`).
- Normalización: **RMSNorm** (sin bias, eps = 1e-6) en lugar de LayerNorm en todos los bloques; RMSNorm final antes de la proyección de salida.
- **QK-Norm**: RMSNorm por cabeza sobre Q y K (peso aprendido de `head_dim=64` compartido entre cabezas, eps = 1e-6), aplicada antes de RoPE, en las 12 capas.
- RoPE: θ = 10.000, aplicado a Q y K en cada capa.
- Activación: **SwiGLU** en los 4 bloques densos (oculta 2.048, sin bias); GELU en los expertos MoE (para no romper el presupuesto).
- Salida: logits sobre vocabulario con la matriz de embeddings compartida.
- Sin bias en proyecciones MoE y en SwiGLU; se mantiene el bias estándar de QKV y proyección de atención como en el baseline.

### 4.2 Bloque dense (capas 1–2 y 11–12)
Mismo esquema que el bloque del baseline, pero con atención GQA-2, RMSNorm, QK-Norm y SwiGLU denso:
1. `x = x + Attn(RMSNorm1(x))` con GQA-2 causal, QK-Norm y RoPE.
2. `x = x + SwiGLU(RMSNorm2(x))`, con `gate: 768→2048`, `up: 768→2048`, `down: 2048→768`, sin bias; `down(silu(gate(x)) * up(x))`.

### 4.3 Bloque MoE looped (capas 3–10)
1. `x1 = x + Attn(RMSNorm1(x))` con GQA-2 causal, QK-Norm y RoPE. La atención se ejecuta **una sola vez**.
2. Para `k = 0, 1`:
   - `h = RMSNorm_moe(x) * (1 + escala[k]) + sesgo[k]`
   - `router_logits = Linear_router(h)` (`768 → 4`)
   - `p = softmax(router_logits, dim=-1)`, `idx = argmax(p)`
   - `MoE(h) = Experto_compartido(h) + p[idx] * Experto_idx(h)`
   - `x = x + alpha[k] * MoE(h)`
3. El router, el experto compartido y los 4 expertos **comparten pesos entre las dos pasadas `k=0` y `k=1`**, pero no entre capas distintas.

Detalles:
- `escala[k]` y `sesgo[k]` son vectores de dimensión 768 por capa y por pasada (`k=0,1`); `alpha[k]` es un escalar por capa y por pasada. El inicializador de `alpha` se fija a 1.0 y el implementador lo documenta en el README de la variante.
- Cada experto y el compartido tienen `d_interno=800`: `Linear(768, 800)` sin bias + GELU + `Linear(800, 768)` sin bias.
- Router: `Linear(768, 4)` **con bias** (parámetros `768 × 4 + 4 = 3.076`); sin descarte por capacidad; todos los tokens eligen un experto.
- Pérdida auxiliar de balanceo: para cada llamada de router (8 capas × 2 pasadas = 16 llamadas), `balance = sum(mean(p) * frac) * 4` con `frac` la frecuencia de cada índice; total `0,001 × suma(balance)` añadido a la pérdida de entropía cruzada.
- No hay atención adicional en el router; se mantiene el router lineal para la primera versión.

### 4.4 Inicialización
- Normal(0, 0.02) en embeddings y lineales; biases a cero.
- Pesos de RMSNorm y QK-Norm inicializados a 1.0.
- En proyecciones de salida de residuales (`proj`, `down`, proyecciones de expertos) usar la escala del baseline adaptada al número de bloques ejecutados; documentar el valor exacto.

## 5. Parámetros y presupuesto

### 5.1 Parámetros

| Concepto | Parámetros |
|---|---:|
| Embedding compartido (16.384 × 768) | 12.582.912 |
| RMSNorm final (768) | 768 |
| 4 bloques densos × 6.098.304 | 24.393.216 |
| 8 bloques MoE × 7.529.862 | 60.238.896 |
| **Total únicos** | **97.215.792** |
| Expertos no elegidos (8 capas × 3 expertos × 2 × 768 × 800) | 29.491.200 |
| **Activos únicos por token** | **67.724.592** |
| **Ejecutados por token (2 pasadas MoE)** | **87.416.144** |

Nota: `d_interno=800`, `E=4`, `top-1`, 2 pasadas por capa MoE; QK-Norm, RMSNorm y SwiGLU denso incluidos.

### 5.2 FLOPs de referencia en minigolfo

- Tokens: `3.906 × 128 × 1.000 = 499.968.000`.
- `6 × N_ejecutado × D = 2,622316 × 10¹⁷` (87,41 % del presupuesto).
- Matriz de atención causal QK/AV, estimada con 3× el coste directo de ida y vuelta: `2,767388 × 10¹⁶` (9,22 %).
- Total estimado: `2,899055 × 10¹⁷` (96,64 %).
- Margen: `~1,01 × 10¹⁶` (3,36 %).

**Puerta obligatoria antes del primer paso**: el entrenador implementará un recuento exacto de operaciones (proyecciones, atención, router, expertos activos, pasadas MoE, pérdida de balanceo, y lo que corresponda documentar) y abortará si supera `3 × 10¹⁷`. Si el recuento exacto supera el límite, no se cambia la arquitectura silenciosamente: se avisa al usuario y se decide entre reducir a GQA-1/`d_interno` menor u otra alternativa.

## 6. Entrenamiento

- Receta base del baseline para aislar el cambio arquitectónico:
  - AdamW, β=(0,9, 0,95), weight decay 0,1 en matrices, 0 en el resto.
  - LR 6 × 10⁻⁴, warmup 2 %, coseno hasta 10 %.
  - CLIP 1,0, BF16, semilla 101.
  - Lote 128 bloques de 1.000 tokens.
  - Minigolfo: 3.906 pasos. Golfo: 15.625 pasos (no se ejecuta ahora).
  - `torch.compile` activado; `microbatch` inicial 2 por la VRAM de 8 GB, ajustable al alza si cabe.
- Guardar `log.jsonl`, `resumen.json`, `resume.pt` y checkpoints `ck_010`, `ck_025`, `ck_050`, `ck_075`, `ck_100` con la misma estructura que el baseline.
- Nombres de variante: `moe-loop-gqa2-e4-d800`, semilla 101.
- Código en una carpeta propia `moe_looped/` para no romper `baseline/`; puede reutilizar el cargador de datos y el tokenizador oficiales.

## 7. Exportación y evaluación

- Exportar cada checkpoint como modelo Hugging Face `PreTrainedModel` propio (config + `modeling_*.py` + tokenizador), con `trust_remote_code=True`.
- La arquitectura HF debe reproducir exactamente el forward del modelo entrenado, incluidas las 2 pasadas MoE y el condicionamiento por pasada.
- Prueba de carga con `lm_eval --limit 2` y carpeta de salida nueva.
- Evaluación oficial de los cinco checkpoints con:
  - `lm_eval[hf]==0.4.13`, `transformers>=4.57,<5`, `datasets<4.5`.
  - `prefix_token_id=1`.
  - `--tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks`.
  - `bpb_ponderado.py` para el agregado.
- No ejecutar COPA ni IberoBench en esta primera entrega salvo petición expresa.

## 8. Verificación y pruebas

Antes de la ejecución completa:
- Test de número exacto de parámetros (totales, activos únicos, ejecutados) frente a la tabla de la sección 5.1.
- Test de forma de logits y de invariancia causal (cambiar tokens futuros no cambia logits pasados).
- Test de que el router recibe gradiente y que la pérdida auxiliar se acumula en las 16 llamadas.
- Test de exportación/recarga HF: mismo forward con los mismos pesos antes y después de exportar.
- Auditoría de FLOPs con aborto si se supera el presupuesto.
- Prueba corta de 40 pasos antes de lanzar minigolfo completo; registrar pérdida inicial/final, tokens/s y VRAM.

## 9. Riesgos conocidos

- **Margen de FLOPs estrecho** (~3,4 %): cualquier añadido posterior debe pasar la auditoría.
- **Router con 4 expertos y solo 500 M tokens**: puede quedar desbalanceado o especializarse poco; vigilar pérdida de balanceo y distribución de tokens por experto en la prueba corta.
- **VRAM en 8 GB**: el modelo queda en 97,2 M de parámetros totales, similar al baseline; el coste de memoria del MoE looped y `torch.compile` hay que medirlo. Empezar con microbatch 2 y subir si cabe.
- **Exportación HF**: al ser un modelo propio con loops, requiere `trust_remote_code`; hay que revisar el código exportado antes de habilitarlo.
- **Comparabilidad**: el resultado mezcla cambio de atención (GQA-2), MoE y loop; no permitirá atribuir la mejora a un solo componente.

## 10. Qué queda al implementador

- Crear `moe_looped/model.py`, `moe_looped/train.py`, exportación HF, tests y `README.md` de la variante.
- Implementar el recuento exacto de FLOPs y la puerta de aborto.
- Decidir detalles menores de inicialización no fijados aquí (valor exacto de `alpha`, escala residual) y documentarlos.
- Ajustar `microbatch` y verificar que la prueba de 40 pasos entrena estable.
- No hacer la ejecución completa de minigolfo hasta validar la prueba corta con el usuario.
