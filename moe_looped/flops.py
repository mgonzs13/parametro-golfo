"""Auditoría de FLOPs para el MoE looped."""

BUDGET = 300_000_000_000_000_000


def flops_report(
    executed_params,
    tokens,
    *,
    layers=12,
    heads=12,
    head_dim=64,
    context=1000,
    budget=BUDGET,
):
    """Devuelve el recuento estimado de FLOPs de entrenamiento.

    Incluye 6*N*D sobre los parámetros ejecutados por token y el término
    explícito de atención causal QK/AV (×3 por ida y vuelta).
    """
    flops_6nd = 6 * executed_params * tokens
    n_seqs = tokens // context + (1 if tokens % context else 0)
    pairs = context * (context + 1) // 2
    # Por par (q,k): 2*d*H para QK + 2*d*H para AV; ×3 para training.
    flops_attention = 3 * pairs * 4 * head_dim * heads * layers * n_seqs
    total = flops_6nd + flops_attention
    margin = budget - total
    return {
        "tokens": tokens,
        "flops_6nd": flops_6nd,
        "flops_attention": flops_attention,
        "flops_total": total,
        "budget": budget,
        "margin": margin,
        "ok": margin >= 0,
    }


def assert_budget(report):
    if not report["ok"]:
        raise ValueError(
            f"presupuesto de FLOPs superado: {report['flops_total']} > {report['budget']}"
        )
