"""canonical experiment ID ↔ 显示 ID 映射（来源必须是冻结矩阵，不能反向构造）。"""
from __future__ import annotations

BEST = {"Shared14": "IR", "UVSPEC15": "Raman"}


def display_name(row: dict) -> str:
    """由矩阵行推导 C2 基线显示名；训练型显示名即 canonical ID。"""
    task, seed = row["task"], int(row["seed"])
    cfg = row["fusion_architecture"]
    if row["trained"].startswith("yes"):
        return row["experiment_id"]
    if cfg == "best_single":
        return f"BEST_SINGLE|{BEST[task]}|{task}|S{seed}"
    mods = row["modalities"].replace("|", "+")
    return f"PROBAVG|{mods}|{task}|S{seed}"


def build_canonical_map(matrix: dict, extra_ids: list[str] | None = None,
                        phase: str = "C2", expected: int = 72) -> dict[str, str]:
    """返回 {canonical_id: display_name}，并校验数量与 ID 来源。"""
    out: dict[str, str] = {}
    for row in matrix.values():
        if row["phase"] != phase:
            continue
        eid = row["experiment_id"]
        if eid in out:
            raise ValueError(f"duplicate canonical id: {eid}")
        out[eid] = display_name(row)
    if len(out) != expected:
        raise ValueError(f"canonical map size {len(out)} != {expected} for phase {phase}")
    if len(set(out.values())) != expected:
        raise ValueError("display names are not unique")
    for e in (extra_ids or []):
        if e not in out:
            raise ValueError(f"{e} not in matrix")
    return out


def reverse_map(canon: dict[str, str]) -> dict[str, str]:
    return {v: k for k, v in canon.items()}
