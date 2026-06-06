"""
像素编辑器模块
==============
提供网格画布，支持笔刷/橡皮擦工具和对称模式。
用户在此绘制火箭截面形状。
"""

import numpy as np
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional, Tuple, Callable

from config import (
    GRID_COLS, GRID_ROWS, CELL_SIZE,
    GRID_OFFSET_X, GRID_OFFSET_Y,
    GRID_VIEW_WIDTH, GRID_VIEW_HEIGHT,
)


class Tool(Enum):
    """编辑工具枚举"""
    BRUSH = auto()       # 绘制像素
    ERASER = auto()      # 擦除像素
    FILL = auto()        # 填充连接区域


class SymmetryMode(Enum):
    """对称模式枚举"""
    NONE = 0
    HORIZONTAL = 1     # 水平对称 (左右镜像)
    VERTICAL = 2       # 垂直对称 (上下镜像)
    BOTH = 3           # 双向对称


@dataclass
class EditorState:
    """编辑器状态数据类"""
    grid: np.ndarray                    # 火箭形状网格 (0=空, 1=实体)
    tool: Tool = Tool.BRUSH
    symmetry: SymmetryMode = SymmetryMode.NONE
    brush_size: int = 1                 # 笔刷半径 (像素)
    is_modified: bool = False           # 自上次保存后是否有修改

    @classmethod
    def create_empty(cls) -> 'EditorState':
        return cls(grid=np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8))


class PixelEditor:
    """
    像素编辑器
    ---------
    管理火箭形状的绘制和编辑操作。
    """

    def __init__(self):
        self.state = EditorState.create_empty()
        self._on_grid_changed: list[Callable[[], None]] = []

        # 预设火箭形状模板
        self._presets = self._build_presets()

    def _build_presets(self) -> dict:
        """构建预设火箭形状"""
        presets = {}
        grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.uint8)

        # 预设1: 经典火箭 (尖头锥形)
        g = grid.copy()
        cx = GRID_COLS // 2
        cy = GRID_ROWS // 2
        # 鼻锥 (上半部分)
        for row in range(5, cy - 2):
            half_width = max(2, int((row - 5) * 0.35))
            for col in range(cx - half_width, cx + half_width + 1):
                if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
                    g[row, col] = 1
        # 机身 (圆柱部分)
        body_half = 10
        for row in range(cy - 2, cy + 20):
            for col in range(cx - body_half, cx + body_half + 1):
                if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
                    g[row, col] = 1
        # 尾翼 (简单的三角翼)
        for row in range(cy + 15, cy + 23):
            wing_half = body_half + (row - cy - 15)
            for col in range(cx - wing_half, cx + wing_half + 1):
                if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
                    g[row, col] = 1
        presets["经典火箭"] = g.copy()

        # 预设2: 钝头再入舱
        g = grid.copy()
        for row in range(8, cy + 5):
            half = max(6, int((row - 5) * 0.8)) if row < cy else 14
            for col in range(cx - half, cx + half + 1):
                if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
                    g[row, col] = 1
        # 圆顶
        for row in range(3, 8):
            half = max(2, int(6 * np.sqrt(1 - ((8 - row) / 6) ** 2)))
            for col in range(cx - half, cx + half + 1):
                if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
                    g[row, col] = 1
        presets["再入舱"] = g.copy()

        # 预设3: 细长导弹
        g = grid.copy()
        for row in range(8, cy + 22):
            half = 4
            if row < 15:
                half = max(1, int((row - 8) * 0.4))
            elif row > cy + 18:
                half = max(1, int((cy + 22 - row) * 0.6))
            for col in range(cx - half, cx + half + 1):
                if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
                    g[row, col] = 1
        presets["导弹"] = g.copy()

        return presets

    # ================================================================
    # 网格操作
    # ================================================================

    def load_preset(self, name: str) -> None:
        """加载预设形状"""
        if name in self._presets:
            self.state.grid = self._presets[name].copy()
            self.state.is_modified = True
            self._notify_changed()

    def clear_grid(self) -> None:
        """清空网格"""
        self.state.grid.fill(0)
        self.state.is_modified = True
        self._notify_changed()

    def paint_at(self, grid_x: int, grid_y: int) -> None:
        """在指定网格位置绘制/擦除"""
        tool = self.state.tool
        radius = self.state.brush_size
        symmetry = self.state.symmetry
        value = 1 if tool in (Tool.BRUSH, Tool.FILL) else 0

        if tool == Tool.FILL:
            self._flood_fill(grid_x, grid_y, value)
        else:
            self._paint_circle(grid_x, grid_y, radius, value)

        # 应用对称
        if symmetry == SymmetryMode.HORIZONTAL:
            self._paint_circle(GRID_COLS - 1 - grid_x, grid_y, radius, value)
        elif symmetry == SymmetryMode.VERTICAL:
            self._paint_circle(grid_x, GRID_ROWS - 1 - grid_y, radius, value)
        elif symmetry == SymmetryMode.BOTH:
            self._paint_circle(GRID_COLS - 1 - grid_x, grid_y, radius, value)
            self._paint_circle(grid_x, GRID_ROWS - 1 - grid_y, radius, value)
            self._paint_circle(GRID_COLS - 1 - grid_x, GRID_ROWS - 1 - grid_y, radius, value)

        self.state.is_modified = True
        self._notify_changed()

    def _paint_circle(self, cx: int, cy: int, radius: int, value: int) -> None:
        """以(cx,cy)为中心绘制圆形区域"""
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius:
                    px, py = cx + dx, cy + dy
                    if 0 <= px < GRID_COLS and 0 <= py < GRID_ROWS:
                        self.state.grid[py, px] = value

    def _flood_fill(self, start_x: int, start_y: int, value: int) -> None:
        """泛洪填充"""
        if not (0 <= start_x < GRID_COLS and 0 <= start_y < GRID_ROWS):
            return

        target = self.state.grid[start_y, start_x]
        if target == value:
            return

        stack = [(start_x, start_y)]
        self.state.grid[start_y, start_x] = value

        while stack:
            x, y = stack.pop()
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < GRID_COLS and 0 <= ny < GRID_ROWS:
                    if self.state.grid[ny, nx] == target:
                        self.state.grid[ny, nx] = value
                        stack.append((nx, ny))

    # ================================================================
    # 坐标转换
    # ================================================================

    def screen_to_grid(self, screen_x: int, screen_y: int) -> Tuple[Optional[int], Optional[int]]:
        """屏幕坐标 → 网格坐标"""
        gx = (screen_x - GRID_OFFSET_X) // CELL_SIZE
        gy = (screen_y - GRID_OFFSET_Y) // CELL_SIZE
        if 0 <= gx < GRID_COLS and 0 <= gy < GRID_ROWS:
            return gx, gy
        return None, None

    def is_in_grid(self, screen_x: int, screen_y: int) -> bool:
        """判断屏幕坐标是否在网格区域内"""
        gx, gy = self.screen_to_grid(screen_x, screen_y)
        return gx is not None

    # ================================================================
    # 回调机制
    # ================================================================

    def on_changed(self, callback: Callable[[], None]) -> None:
        """注册网格变化回调"""
        self._on_grid_changed.append(callback)

    def _notify_changed(self) -> None:
        """通知所有观察者网格已变化"""
        for cb in self._on_grid_changed:
            cb()

    # ================================================================
    # 属性访问
    # ================================================================
    @property
    def presets(self) -> list:
        return list(self._presets.keys())

    @property
    def grid(self) -> np.ndarray:
        return self.state.grid

    @property
    def tool(self) -> Tool:
        return self.state.tool

    @tool.setter
    def tool(self, t: Tool) -> None:
        self.state.tool = t

    @property
    def symmetry(self) -> SymmetryMode:
        return self.state.symmetry

    @symmetry.setter
    def symmetry(self, s: SymmetryMode) -> None:
        self.state.symmetry = s

    @property
    def brush_size(self) -> int:
        return self.state.brush_size

    @brush_size.setter
    def brush_size(self, size: int) -> None:
        self.state.brush_size = max(1, min(10, size))
