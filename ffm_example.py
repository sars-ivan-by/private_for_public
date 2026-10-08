"""Streamlit: текстовый экспорт дальней зоны CST (.txt Plot Data, .ffs)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

_CST_PRO = Path(__file__).resolve().parents[1] / "CST_Pro"
if str(_CST_PRO) not in sys.path:
    sys.path.insert(0, str(_CST_PRO))

from ffm_parser import read_farfield

DEFAULT_FARFIELD = Path(__file__).resolve().parent / "new_example.txt"
DB_FLOOR = -40.0
HIDDEN_COMPONENTS = frozenset({"Directivity_dBi"})


@st.cache_data(show_spinner=False)
def load_farfield(path: str, _parser_rev: str = "v10") -> dict:
    return read_farfield(path)


def visible_components(fields: dict) -> list[str]:
    return [name for name in fields if name not in HIDDEN_COMPONENTS]


def component_linear(data: dict, component_name: str) -> np.ndarray:
    comp = data["fields"][component_name]
    if component_name == "Directivity_dBi":
        return 10.0 ** (comp["re"] / 10.0)
    return linear_magnitude(comp)


def angular_cut_closed(
    angles_deg: np.ndarray,
    values: np.ndarray,
    *,
    mirror_to_360: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Замкнуть угловую ось на 360°. Для меридиана (θ 0…180°) — зеркало на 180…360°."""
    angles = np.asarray(angles_deg, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if angles.size == 0:
        return angles, vals
    if mirror_to_360 and angles[-1] <= 180.0 + 1e-6:
        angles = np.concatenate([angles, 360.0 - angles[-2:0:-1]])
        vals = np.concatenate([vals, vals[-2:0:-1]])
    if angles[-1] < 360.0 - 1e-6:
        angles = np.append(angles, 360.0)
        vals = np.append(vals, vals[0])
    return angles, vals


def phi_cut_closed(
    phi_deg: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return angular_cut_closed(phi_deg, values, mirror_to_360=False)


def theta_cut_full_circle(
    theta_deg: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return angular_cut_closed(theta_deg, values, mirror_to_360=True)


def make_full_circle_polar_figure(
    angles_deg: np.ndarray,
    values: np.ndarray,
    title: str,
    radial_title: str,
) -> go.Figure:
    return make_polar_cut_figure(
        angles_deg,
        values,
        title=title,
        radial_title=radial_title,
        sector=(0.0, 360.0),
        close_full_circle=False,
    )


def linear_magnitude(component: dict[str, np.ndarray]) -> np.ndarray:
    return np.hypot(component["re"], component["im"])


def scaled_values(
    linear: np.ndarray,
    scale: str,
    *,
    is_directivity: bool = False,
) -> np.ndarray:
    if scale == "Линейная":
        return linear
    if is_directivity:
        safe = np.maximum(linear, 10.0 ** (DB_FLOOR / 10.0))
        return np.maximum(10.0 * np.log10(safe), DB_FLOOR)
    peak = np.max(linear)
    if peak <= 0:
        return linear
    db = 20.0 * np.log10(np.maximum(linear / peak, 10.0 ** (DB_FLOOR / 20.0)))
    return np.maximum(db, DB_FLOOR)


def nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(values - target)))


def close_phi_seam(values: np.ndarray) -> np.ndarray:
    if values.shape[0] < 2:
        return values
    return np.vstack([values, values[:1]])


def upsample_for_surface(
    linear: np.ndarray,
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    *,
    n_theta: int = 181,
    n_phi: int = 360,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upsample coarse monitor grids for smoother 3D surfaces."""
    if linear.shape[0] >= n_phi and linear.shape[1] >= n_theta:
        return linear, theta_deg, phi_deg

    from scipy.interpolate import RegularGridInterpolator

    theta_f = np.linspace(float(theta_deg[0]), float(theta_deg[-1]), n_theta)
    phi_f = np.linspace(float(phi_deg[0]), 360.0, n_phi, endpoint=False)
    interp = RegularGridInterpolator(
        (phi_deg, theta_deg),
        linear,
        bounds_error=False,
        fill_value=0.0,
    )
    phi_grid, theta_grid = np.meshgrid(phi_f, theta_f, indexing="ij")
    pts = np.column_stack([phi_grid.ravel(), theta_grid.ravel()])
    upsampled = interp(pts).reshape(n_phi, n_theta)
    return upsampled, theta_f, phi_f


def make_surface_figure(
    theta_deg: np.ndarray,
    phi_deg: np.ndarray,
    linear: np.ndarray,
    title: str,
    color_scale: str,
    z_label: str,
    is_directivity: bool = False,
) -> go.Figure:
    peak = float(np.max(linear))
    if peak <= 0:
        peak = 1.0
    radius = linear / peak

    phi_closed = np.append(phi_deg, phi_deg[0] + 360.0)
    radius_closed = close_phi_seam(radius)
    color_closed = close_phi_seam(
        color_scale_array(linear, color_scale, is_directivity=is_directivity)
    )

    theta_rad = np.deg2rad(theta_deg)
    phi_rad = np.deg2rad(phi_closed)
    theta_grid, phi_grid = np.meshgrid(theta_rad, phi_rad, indexing="xy")

    x = radius_closed * np.sin(theta_grid) * np.cos(phi_grid)
    y = radius_closed * np.sin(theta_grid) * np.sin(phi_grid)
    z = radius_closed * np.cos(theta_grid)

    fig = go.Figure(
        data=[
            go.Surface(
                x=x,
                y=y,
                z=z,
                surfacecolor=color_closed,
                colorscale="Viridis",
                cmin=float(np.min(color_closed)),
                cmax=float(np.max(color_closed)),
                colorbar={"title": z_label},
            )
        ]
    )
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title="X",
            yaxis_title="Y",
            zaxis_title="Z",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=50),
        height=700,
    )
    return fig


def color_scale_array(linear: np.ndarray, scale: str, is_directivity: bool = False) -> np.ndarray:
    if scale == "Линейная":
        return linear
    return scaled_values(linear, "dB (отн.)", is_directivity=is_directivity)


def phi_cut_closed(
    phi_deg: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Замкнуть азимутальный срез: φ 0…360° (последняя точка = φ=0)."""
    phi = np.asarray(phi_deg, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)
    if phi.size == 0:
        return phi, vals
    if phi[-1] < 360.0 - 1e-6:
        phi = np.append(phi, 360.0)
        vals = np.append(vals, vals[0])
    return phi, vals


def make_polar_cut_figure(
    angles_deg: np.ndarray,
    values: np.ndarray,
    title: str,
    radial_title: str,
    sector: tuple[float, float] | None,
    close_full_circle: bool = False,
) -> go.Figure:
    angles = np.asarray(angles_deg, dtype=np.float64)
    radii = np.asarray(values, dtype=np.float64)
    if angles.shape != radii.shape:
        raise ValueError(
            f"Число углов ({len(angles)}) не совпадает с числом точек ({len(radii)})"
        )

    if close_full_circle and sector is not None:
        angles = np.append(angles, sector[1])
        radii = np.append(radii, radii[0])

    polar_layout: dict = dict(
        radialaxis=dict(title=radial_title),
        angularaxis=dict(
            direction="clockwise",
            rotation=90,
            thetaunit="degrees",
        ),
    )
    if sector is not None:
        polar_layout["sector"] = list(sector)

    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=radii,
                theta=angles,
                mode="lines",
                fill="toself",
                thetaunit="degrees",
                name=title,
            )
        ]
    )
    fig.update_layout(
        title=title,
        polar=polar_layout,
        height=550,
        margin=dict(l=40, r=40, b=40, t=60),
    )
    return fig


def make_cartesian_cut_figure(
    angles_deg: np.ndarray,
    values: np.ndarray,
    title: str,
    x_title: str,
    y_title: str,
) -> go.Figure:
    fig = go.Figure(
        data=[go.Scatter(x=angles_deg, y=values, mode="lines")],
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=450,
        margin=dict(l=40, r=20, b=40, t=50),
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="CST Farfield Viewer", layout="wide")
    st.title("Диаграмма направленности из CST")

    st.sidebar.header("Источник")
    source_mode = st.sidebar.radio(
        "Режим",
        ["Horseshoe (по параметрам)", "Файл вручную"],
        horizontal=True,
    )

    farfield_path: str | None = None
    if source_mode == "Horseshoe (по параметрам)":
        from horseshoe_farfield_select import farfield_path_widget

        farfield_path = farfield_path_widget(with_eps=False)
        if farfield_path is None:
            st.info("Выберите параметры прогона в боковой панели.")
            return
    else:
        default_path = str(DEFAULT_FARFIELD)
        farfield_path = st.sidebar.text_input(
            "Путь к .txt (Plot Data) или .ffs",
            value=default_path,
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
    )
    scale = st.sidebar.radio("Шкала", ["Линейная", "dB (отн.)"], horizontal=True)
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
        f"формат: {fmt_label} · "
        "оба среза: полная окружность 0…360°"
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
        if source_fmt == "cst_plot_txt":
            st.info(
                "Данные из CST Plot Data (Farfield → Export Plot Data as ASCII). "
                "Форма лепестка нормирована по пику; цвет — та же шкала."
            )
        else:
            st.info("Форма лепестка масштабируется по нормированной амплитуде; цвет — та же шкала.")

    elif plot_mode == "Срез по θ (полярный)":
        # фиксированный φ, ось 0…360° (меридиан θ 0…180° + зеркало)
        phi_cut = st.sidebar.slider(
            "φ, град (фикс.)",
            float(phi_deg[0]),
            360.0,
            0.0,
            key="theta_polar_phi",
        )
        phi_idx = nearest_index(phi_deg, phi_cut)
        cut = values[phi_idx]
        if len(cut) != len(theta_deg):
            st.error(
                f"Несогласованная сетка: срез по θ содержит {len(cut)} точек, "
                f"а углов θ — {len(theta_deg)}. Перечитайте файл (кэш обновится)."
            )
            return
        angle_axis, cut_closed = theta_cut_full_circle(theta_deg, cut)
        fig = make_full_circle_polar_figure(
            angle_axis,
            cut_closed,
            title=f"Срез по θ при φ={phi_deg[phi_idx]:.2f}° (0…360°)",
            radial_title=radial_label,
        )
        st.plotly_chart(fig, use_container_width=True)

    elif plot_mode == "Срез по φ (полярный)":
        # фиксированный θ, ось φ 0…360°
        theta_cut = st.sidebar.slider(
            "θ, град (фикс.)",
            float(theta_deg[0]),
            float(theta_deg[-1]),
            90.0,
            key="phi_polar_theta",
        )
        theta_idx = nearest_index(theta_deg, theta_cut)
        cut = values[:, theta_idx]
        if len(cut) != len(phi_deg):
            st.error(
                f"Несогласованная сетка: срез по φ содержит {len(cut)} точек, "
                f"а углов φ — {len(phi_deg)}. Перечитайте файл (кэш обновится)."
            )
            return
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
            key="theta_cart_phi",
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
            key="phi_cart_theta",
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

    with st.expander("Сводка по файлу"):
        st.json(
            {
                "name": data["name"],
                "frequency_ghz": data["frequency_ghz"],
                "n_theta": data["n_theta"],
                "n_phi": data["n_phi"],
                "theta_step_deg": data["theta_step_deg"],
                "phi_step_deg": data["phi_step_deg"],
                "active_flags": data["active_flags"],
                "source_format": source_fmt,
                "components": components,
            }
        )


if __name__ == "__main__":
    main()
