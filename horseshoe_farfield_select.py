"""Выбор farfield-файла horseshoe по геометрическим параметрам."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_CST_PRO = Path(__file__).resolve().parents[1] / "CST_Pro"
if str(_CST_PRO) not in sys.path:
    sys.path.insert(0, str(_CST_PRO))

from horseshoe_results_index import (
    DEFAULT_RESULTS_ROOT,
    find_farfield_file,
    find_run,
    list_farfield_files,
    nearest_value,
    scan_runs,
    unique_axis_values,
)


def farfield_path_widget(
    *,
    with_eps: bool,
    default_root: Path = DEFAULT_RESULTS_ROOT,
    key_prefix: str = "",
) -> str | None:
    st.sidebar.header("Прогон horseshoe")
    root_str = st.sidebar.text_input(
        "Папка results_modeling_ignor",
        value=str(default_root),
        key=f"{key_prefix}ff_root",
    )
    root = Path(root_str)
    runs = scan_runs(root, with_eps=with_eps)
    runs = [r for r in runs if list_farfield_files(r.path)]
    if not runs:
        st.sidebar.warning("Нет папок с farfield .txt")
        return None

    mx_vals = [int(v) for v in unique_axis_values(runs, "mx")]
    my_vals = [int(v) for v in unique_axis_values(runs, "my")]
    r_vals = unique_axis_values(runs, "r_outer_mm")
    t_vals = unique_axis_values(runs, "thickness_mm")

    mx = st.sidebar.selectbox("MX", mx_vals, key=f"{key_prefix}ff_mx")
    my = st.sidebar.selectbox("MY", my_vals, key=f"{key_prefix}ff_my")
    r_outer = st.sidebar.selectbox(
        "R outer, мм",
        r_vals,
        format_func=lambda v: f"{v:g}",
        key=f"{key_prefix}ff_rout",
    )
    thickness = st.sidebar.selectbox(
        "Толщина, мм",
        t_vals,
        format_func=lambda v: f"{v:g}",
        key=f"{key_prefix}ff_thick",
    )

    eps: int | None = None
    if with_eps:
        eps_vals = [int(v) for v in unique_axis_values(runs, "eps")]
        eps = st.sidebar.selectbox("ε подложки", eps_vals, key=f"{key_prefix}ff_eps")

    run = find_run(
        runs,
        mx=mx,
        my=my,
        r_outer_mm=float(r_outer),
        thickness_mm=float(thickness),
        eps=eps,
    )
    if run is None:
        st.sidebar.error("Прогон с такими параметрами не найден")
        return None

    ff_files = list_farfield_files(run.path)
    if not ff_files:
        st.sidebar.error(f"Нет farfield .txt в {run.path}")
        return None

    freqs = [f for f, _ in ff_files]
    freq = st.sidebar.selectbox(
        "Частота, ГГц",
        freqs,
        format_func=lambda v: f"{v:g}",
        key=f"{key_prefix}ff_freq",
    )
    path = find_farfield_file(run.path, float(freq))
    if path is None:
        st.sidebar.error("Файл farfield для выбранной частоты не найден")
        return None

    st.sidebar.caption(f"Папка: `{run.name}`")
    st.sidebar.caption(f"Файл: `{path.name}`")
    return str(path)
