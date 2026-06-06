"""
配置常量模块
============
定义项目所有全局常量：网格尺寸、颜色主题、物理参数等。
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np

# ============================================================
# 窗口与布局
# ============================================================
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
WINDOW_TITLE = "PyroPixel — Aerodynamic Heating Simulator"

PANEL_WIDTH = 340          # 右侧控制面板宽度
GRID_VIEW_WIDTH = WINDOW_WIDTH - PANEL_WIDTH
GRID_VIEW_HEIGHT = WINDOW_HEIGHT

# ============================================================
# 网格(编辑器/模拟)配置
# ============================================================
GRID_COLS = 80             # 列数 (X方向)
GRID_ROWS = 60             # 行数 (Y方向)
DEFAULT_CELL_SIZE = 8      # 默认单元格显示像素大小

# 自动计算单元格大小以填满视图
CELL_SIZE = min(
    GRID_VIEW_WIDTH // GRID_COLS,
    GRID_VIEW_HEIGHT // GRID_ROWS,
)
# 网格在视图中的偏移(居中)
GRID_OFFSET_X = (GRID_VIEW_WIDTH - GRID_COLS * CELL_SIZE) // 2
GRID_OFFSET_Y = (GRID_VIEW_HEIGHT - GRID_ROWS * CELL_SIZE) // 2

# ============================================================
# 物理参数
# ============================================================
SEA_LEVEL_DENSITY = 1.225      # kg/m³ 海平面空气密度
SCALE_HEIGHT = 8500.0          # m 大气标高
GRAVITY = 9.81                 # m/s²

AMBIENT_TEMP = 300.0           # K 环境温度 (27°C)
MAX_TEMP_DISPLAY = 3000.0      # K 热力图最大显示温度
MIN_TEMP_DISPLAY = 300.0       # K 热力图最小显示温度

STAGNATION_HEATING_COEFF = 1.83e-4  # 驻点加热系数 (简化 Sutton-Graves)
THERMAL_DIFFUSIVITY = 0.15     # 热扩散系数
SPECIFIC_HEAT = 900.0          # J/(kg·K) 比热容 (近似铝合金)
MATERIAL_DENSITY = 2700.0      # kg/m³ (近似铝合金)
CELL_MASS = MATERIAL_DENSITY * 0.01  # 每个像素单元质量 (假设厚度0.01m)

# 对流冷却系数 (简化)
COOLING_COEFF = 0.02           # 向环境的散热速率

# ============================================================
# 模拟默认参数
# ============================================================
DEFAULT_VELOCITY = 500.0       # m/s
DEFAULT_ALTITUDE = 0.0         # m
DEFAULT_ANGLE_OF_ATTACK = 0.0  # 度

VELOCITY_MIN = 50.0
VELOCITY_MAX = 3000.0
ALTITUDE_MIN = 0.0
ALTITUDE_MAX = 100000.0        # 100 km (卡门线附近)
AOA_MIN = -30.0
AOA_MAX = 30.0

# ============================================================
# 色彩主题 (暗色专业工程风格)
# ============================================================
@dataclass(frozen=True)
class Colors:
    """暗色工程主题配色"""
    # 背景
    BG_DARK = (13, 17, 28)           # 深背景
    BG_PANEL = (22, 27, 44)          # 面板背景
    BG_CONTROL = (30, 36, 56)        # 控件背景

    # 强调色
    ACCENT_BLUE = (64, 128, 255)     # 主强调色
    ACCENT_ORANGE = (255, 150, 50)   # 警告/高亮
    ACCENT_GREEN = (50, 200, 100)    # 运行状态
    ACCENT_RED = (220, 60, 60)       # 停止/高温

    # 文字
    TEXT_PRIMARY = (220, 225, 235)
    TEXT_SECONDARY = (150, 160, 180)
    TEXT_MUTED = (90, 100, 120)

    # 网格
    GRID_LINE = (35, 42, 62)         # 网格线
    GRID_MAJOR = (50, 60, 85)        # 主网格线
    GRID_BG = (18, 22, 35)           # 网格背景

    # 按钮
    BTN_NORMAL = (45, 55, 80)
    BTN_HOVER = (65, 78, 110)
    BTN_ACTIVE = (80, 95, 130)
    BTN_DISABLED = (30, 36, 50)

    # 滑块
    SLIDER_TRACK = (40, 48, 70)
    SLIDER_FILL = (60, 90, 180)
    SLIDER_HANDLE = (100, 150, 240)

    # 编辑器
    EDITOR_CURSOR = (255, 255, 255, 80)     # 光标半透明
    EDITOR_SYMMETRY = (64, 200, 255, 60)    # 对称预览


# ============================================================
# 热力图色阶
# ============================================================
# 归一化温度 → RGB 映射表 (预计算以提高性能)
def build_heatmap_lut(steps: int = 256) -> np.ndarray:
    """
    构建热力图查找表。
    蓝(冷) → 青 → 绿 → 黄 → 红 → 白(极热)
    """
    lut = np.zeros((steps, 3), dtype=np.float32)
    t = np.linspace(0.0, 1.0, steps)

    # 6段色阶
    # 0.00 - 0.20: 深蓝 → 青
    # 0.20 - 0.40: 青 → 绿
    # 0.40 - 0.60: 绿 → 黄
    # 0.60 - 0.80: 黄 → 红
    # 0.80 - 1.00: 红 → 白
    segments = [
        (0.00, 0.20, np.array([0.0, 0.0, 0.5]), np.array([0.0, 0.8, 1.0])),   # 深蓝 → 青
        (0.20, 0.40, np.array([0.0, 0.8, 1.0]), np.array([0.0, 1.0, 0.3])),    # 青 → 绿
        (0.40, 0.55, np.array([0.0, 1.0, 0.3]), np.array([1.0, 1.0, 0.0])),    # 绿 → 黄
        (0.55, 0.75, np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.3, 0.0])),    # 黄 → 橙红
        (0.75, 1.00, np.array([1.0, 0.3, 0.0]), np.array([1.0, 1.0, 1.0])),    # 橙红 → 白
    ]

    for t_start, t_end, c_start, c_end in segments:
        mask = (t >= t_start) & (t <= t_end)
        frac = (t[mask] - t_start) / (t_end - t_start)
        frac = frac[:, np.newaxis]
        lut[mask] = c_start + frac * (c_end - c_start)

    return lut


HEATMAP_LUT = build_heatmap_lut()
