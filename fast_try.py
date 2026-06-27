import streamlit as st
import numpy as np
import plotly.graph_objects as go

st.set_page_config(layout="wide")
st.title("Динамический 3D Анализ: Смена Ролей Переменных")

# --- 1. ВЫБОР РОЛЕЙ ДЛЯ ОСЕЙ ---
st.sidebar.header("Выбор отображения осей")
all_variables = ["Сетка X", "Сетка Y", "Частота", "Амплитуда"]

# Выбор для оси X
x_axis = st.sidebar.selectbox("Что отображать на оси X графика?", all_variables, index=0)

# Для оси Y исключаем то, что уже выбрано на X
remaining_for_y = [v for v in all_variables if v != x_axis]
y_axis = st.sidebar.selectbox("Что отображать на оси Y графика?", remaining_for_y, index=0)

# Константами становятся те переменные, которые НЕ выбраны на оси X и Y
constants = [v for v in all_variables if v != x_axis and v != y_axis]

# --- 2. ДИНАМИЧЕСКИЕ УПРАВЛЯЮЩИЕ КОНСТАНТЫ ---
st.sidebar.header("Управляющие константы")

# Разрешение сетки для осей
grid_res = st.sidebar.slider("Разрешение сетки (объем данных)", 50, 500, 150, 50)

# Инициализируем значения по умолчанию для всех 4 параметров
params = {
    "Сетка X": 0.0,
    "Сетка Y": 0.0,
    "Частота": 1.0,
    "Амплитуда": 1.0
}

# Настройки диапазонов для слайдеров констант
slider_configs = {
    "Сетка X": {"min": -5.0, "max": 5.0, "step": 0.1, "default": 0.0},
    "Сетка Y": {"min": -5.0, "max": 5.0, "step": 0.1, "default": 0.0},
    "Частота": {"min": 0.1, "max": 5.0, "step": 0.1, "default": 1.0},
    "Амплитуда": {"min": 0.5, "max": 5.0, "step": 0.1, "default": 1.0}
}

# Создаем слайдеры ТОЛЬКО для тех параметров, которые сейчас являются константами
for const_name in constants:
    cfg = slider_configs[const_name]
    params[const_name] = st.sidebar.slider(
        f"Фиксированная {const_name}",
        min_value=cfg["min"],
        max_value=cfg["max"],
        value=cfg["default"],
        step=cfg["step"]
    )

# --- 3. ГЕНЕРАЦИЯ ДАННЫХ И МАТРИЦ ---
# Создаем линейные массивы для выбранных осей
x_linspace = np.linspace(slider_configs[x_axis]["min"], slider_configs[x_axis]["max"], grid_res)
y_linspace = np.linspace(slider_configs[y_axis]["min"], slider_configs[y_axis]["max"], grid_res)

# Строим 2D сетки (массивы) для осей графика
axis_X_grid, axis_Y_grid = np.meshgrid(x_linspace, y_linspace)

# Распределяем массивы и константы для финального расчета функции Z
# Если переменная — это ось, она передается как матрица. Если константа — как число.
calc_data = {}
for name in all_variables:
    if name == x_axis:
        calc_data[name] = axis_X_grid
    elif name == y_axis:
        calc_data[name] = axis_Y_grid
    else:
        calc_data[name] = params[name]

# Извлекаем финальные компоненты для формулы
X_final = calc_data["Сетка X"]
Y_final = calc_data["Сетка Y"]
freq_final = calc_data["Частота"]
amp_final = calc_data["Амплитуда"]

# --- 4. РАСЧЕТ МАТЕМАТИЧЕСКОЙ ФУНКЦИИ ---
# Формула работает корректно, даже если freq_final или amp_final стали матрицами!
Z = amp_final * np.sin(freq_final * np.sqrt(X_final**2 + Y_final**2))

# --- 5. ВИЗУАЛИЗАЦИЯ (PLOTLY) ---
fig = go.Figure(data=[go.Surface(z=Z, x=axis_X_grid, y=axis_Y_grid, colorscale='Viridis')])

# Динамически подписываем оси и заголовок
fig.update_layout(
    title=f"3D Поверхность: Ось X = {x_axis}, Ось Y = {y_axis}",
    width=900, height=750,
    scene=dict(
        xaxis_title=x_axis,
        yaxis_title=y_axis,
        zaxis_title="Результат Z",
    ),
    margin=dict(l=0, r=0, b=0, t=50)
)

st.plotly_chart(fig, use_container_width=True)
