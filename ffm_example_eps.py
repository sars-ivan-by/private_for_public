"""Streamlit: ДН horseshoe для серии _eps (ε × частота)."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from ffm_example import (
    component_linear,
    load_farfield,
    make_cartesian_cut_figure,
    make_full_circle_polar_figure,
    make_surface_figure,
    nearest_index,
    phi_cut_closed,
    scaled_values,
    theta_cut_full_circle,
    upsample_for_surface,
    visible_components,
)
from horseshoe_farfield_select import farfield_path_widget

DEFAULT_FARFIELD = Path(__file__).resolve().parent / "new_example.txt"


def main() -> None:
    st.set_page_config(page_title="CST Farfield ε-sweep", layout="wide")
    st.title("ДН horseshoe: ε подложки и частота")

    st.sidebar.header("Источник")
    source_mode = st.sidebar.radio(
        "Режим",
        ["Horseshoe _eps (по параметрам)", "Файл вручную"],
        horizontal=True,
        key="eps_source_mode",
    )

    farfield_path: str | None = None
    if source_mode == "Horseshoe _eps (по параметрам)":
        farfield_path = farfield_path_widget(with_eps=True, key_prefix="eps_")
        if farfield_path is None:
            st.info("Выберите параметры прогона _eps в боковой панели.")
            return
    else:
        farfield_path = st.sidebar.text_input(
            "Путь к .txt (Plot Data) или .ffs",
            value=str(DEFAULT_FARFIELD),
            key="eps_manual_path",
        )

    if not Path(farfield_path).is_file():
        st.error(f"Файл не найден: {farfield_path}")
        return

    try:
        data = load_farfield(farfield_path)
    except Exception as exc:
        st.error(f"Ошибка чтения файла ДН: {exc}")
        return

    components = visible_components(data["fields"])
    st.sidebar.header("Отображение")
    default_component = (
        "Directivity"
        if "Directivity" in components
        else ("Combined" if "Combined" in components else components[0])
    )
    component_name = st.sidebar.selectbox(
        "Компонента",
        components,
        index=components.index(default_component),
        key="eps_component",
    )
    scale = st.sidebar.radio(
        "Шкала", ["Линейная", "dB (отн.)"], horizontal=True, key="eps_scale"
    )
    plot_mode = st.sidebar.selectbox(
        "Тип графика",
        [
            "3D-поверхность",
            "Срез по θ (полярный)",
            "Срез по φ (полярный)",
            "Срез по θ (декартов)",
            "Срез по φ (декартов)",
            "Карта θ–φ",
        ],
        key="eps_plot_mode",
    )

    theta_deg = data["theta_deg"]
    phi_deg = data["phi_deg"]
    is_directivity = component_name in ("Directivity", "Directivity_dBi")
    linear = component_linear(data, component_name)
    values = scaled_values(linear, scale, is_directivity=is_directivity)
    if is_directivity:
        radial_label = "D, dBi" if scale.startswith("dB") else "D (лин.)"
    else:
        radial_label = "|E| (отн. dB)" if scale.startswith("dB") else "|E|"

    freq = data["frequency_ghz"]
    freq_text = f"{freq:.4g} ГГц" if freq is not None else "—"
    source_fmt = data.get("source_format", "")
    fmt_label = {
        "cst_plot_txt": "CST Plot Data (.txt)",
        "ffs": "ASCII source (.ffs)",
    }.get(source_fmt, source_fmt or "текст")
    st.caption(
        f"**{data['name']}** · {freq_text} · "
        f"сетка {data['n_theta']}×{data['n_phi']} · "
        f"θ: {theta_deg[0]:.0f}…{theta_deg[-1]:.0f}° · "
        f"φ: {phi_deg[0]:.0f}…{phi_deg[-1]:.0f}° · "
        f"формат: {fmt_label}"
    )

    if plot_mode == "3D-поверхность":
        surf_linear, surf_theta, surf_phi = upsample_for_surface(
            linear, theta_deg, phi_deg
        )
        fig = make_surface_figure(
            surf_theta,
            surf_phi,
            surf_linear,
            title=f"3D ДН: {component_name}",
            color_scale=scale,
            z_label=radial_label,
            is_directivity=is_directivity,
        )
        st.plotly_chart(fig, use_container_width=True)

    elif plot_mode == "Срез по θ (полярный)":
        phi_cut = st.sidebar.slider(
            "φ, град (фикс.)",
            float(phi_deg[0]),
            360.0,
            0.0,
            key="eps_theta_polar_phi",
        )
        phi_idx = nearest_index(phi_deg, phi_cut)
        cut = values[phi_idx]
        angle_axis, cut_closed = theta_cut_full_circle(theta_deg, cut)
        fig = make_full_circle_polar_figure(
            angle_axis,
            cut_closed,
            title=f"Срез по θ при φ={phi_deg[phi_idx]:.2f}° (0…360°)",
            radial_title=radial_label,
        )
        st.plotly_chart(fig, use_container_width=True)

    elif plot_mode == "Срез по φ (полярный)":
        theta_cut = st.sidebar.slider(
            "θ, град (фикс.)",
            float(theta_deg[0]),
            float(theta_deg[-1]),
            90.0,
            key="eps_phi_polar_theta",
        )
        theta_idx = nearest_index(theta_deg, theta_cut)
        cut = values[:, theta_idx]
        phi_axis, cut_closed = phi_cut_closed(phi_deg, cut)
        fig = make_full_circle_polar_figure(
            phi_axis,
            cut_closed,
            title=f"Срез по φ при θ={theta_deg[theta_idx]:.2f}° (0…360°)",
            radial_title=radial_label,
        )
        st.plotly_chart(fig, use_container_width=True)

    elif plot_mode == "Срез по θ (декартов)":
        phi_cut = st.sidebar.slider(
            "φ, град (фикс.)",
            float(phi_deg[0]),
            360.0,
            0.0,
            key="eps_theta_cart_phi",
        )
        phi_idx = nearest_index(phi_deg, phi_cut)
        cut = values[phi_idx]
        angle_axis, cut_closed = theta_cut_full_circle(theta_deg, cut)
        fig = make_cartesian_cut_figure(
            angle_axis,
            cut_closed,
            title=f"Срез по θ при φ={phi_deg[phi_idx]:.2f}°",
            x_title="угол, град (0…360)",
            y_title=radial_label,
        )
        st.plotly_chart(fig, use_container_width=True)

    elif plot_mode == "Срез по φ (декартов)":
        theta_cut = st.sidebar.slider(
            "θ, град (фикс.)",
            float(theta_deg[0]),
            float(theta_deg[-1]),
            90.0,
            key="eps_phi_cart_theta",
        )
        theta_idx = nearest_index(theta_deg, theta_cut)
        cut = values[:, theta_idx]
        phi_axis, cut_closed = phi_cut_closed(phi_deg, cut)
        fig = make_cartesian_cut_figure(
            phi_axis,
            cut_closed,
            title=f"Срез по φ при θ={theta_deg[theta_idx]:.2f}°",
            x_title="φ, град (0…360)",
            y_title=radial_label,
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        fig = go.Figure(
            data=go.Heatmap(
                x=theta_deg,
                y=phi_deg,
                z=values,
                colorscale="Viridis",
                colorbar={"title": radial_label},
            )
        )
        fig.update_layout(
            title=f"Карта θ–φ: {component_name}",
            xaxis_title="θ, град",
            yaxis_title="φ, град",
            height=650,
            margin=dict(l=40, r=20, b=40, t=50),
        )
        st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
