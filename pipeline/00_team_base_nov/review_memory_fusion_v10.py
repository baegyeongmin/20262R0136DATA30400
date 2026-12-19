"""v9 with the fitted Qwen3-8B feature weights scaled by 1.5 (public 0.85184, 2026-12-10).

Dev, 4-fold query CV x seeds 42/7/99, after the team balancer: x1 1600/1602/1583, x1.5 1603/1599/1594,
x2 1597/1592/1591; public x1 0.85074, x1.5 0.85184, x2 0.84802.
"""
import review_memory_fusion_v1 as v1
import review_memory_fusion_v4 as v4
import review_memory_fusion_v6 as v6
import review_memory_fusion_v8 as v8
import review_memory_fusion_v9 as v9

OUT = v1.ROOT / "output/submission_20261210_review_memory_fusion_v10/2025320605_final.csv"


def linear_score(pool, raw):  # runs in the child process, so set the scale there
    v9.Q8_SCALE = 1.5
    return v9.linear_score(pool, raw)


if __name__ == "__main__":
    v4.build(OUT, v6.target_weights, lambda pool, raw: v8.linear_transform(pool, raw, linear_score))
