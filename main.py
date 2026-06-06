"""
主程序入口
==========
整合编辑器、物理模拟、GPU渲染和控制面板。
架构: Pygame窗口 → ModernGL离屏渲染 → 合成到Pygame Surface → UI叠加
"""

import sys
import math
from enum import Enum, auto
from typing import Optional, Tuple

import numpy as np
import pygame
import moderngl

from config import (
    WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE,
    GRID_COLS, GRID_ROWS, CELL_SIZE,
    GRID_OFFSET_X, GRID_OFFSET_Y,
    GRID_VIEW_WIDTH, GRID_VIEW_HEIGHT,
    PANEL_WIDTH,
    MIN_TEMP_DISPLAY, MAX_TEMP_DISPLAY,
    AMBIENT_TEMP,
    Colors,
    HEATMAP_LUT,
    DEFAULT_VELOCITY, DEFAULT_ALTITUDE, DEFAULT_ANGLE_OF_ATTACK,
    VELOCITY_MIN, VELOCITY_MAX,
    ALTITUDE_MIN, ALTITUDE_MAX,
)
from editor import PixelEditor, Tool, SymmetryMode
from simulation import Simulation
from renderer import GPURenderer


# ================================================================
# 应用模式
# ================================================================
class AppMode(Enum):
    EDIT = auto()        # 编辑模式: 绘制火箭形状
    SIMULATE = auto()    # 模拟模式: 运行气动加热


# ================================================================
# UI 组件
# ================================================================

class Slider:
    """自定义滑块组件"""

    def __init__(self, x: int, y: int, width: int, height: int,
                 min_val: float, max_val: float, initial: float,
                 label: str = "", fmt: str = ".1f"):
        self.rect = pygame.Rect(x, y, width, height)
        self.min = min_val
        self.max = max_val
        self.value = initial
        self.label = label
        self.fmt = fmt
        self.dragging = False
        self.hover = False

    @property
    def frac(self) -> float:
        return (self.value - self.min) / (self.max - self.min) if self.max > self.min else 0.0

    def handle_event(self, event: pygame.event.Event) -> bool:
        """处理事件，返回True表示值已改变"""
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.dragging = True
                self._update_from_mouse(event.pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
            if self.dragging:
                self._update_from_mouse(event.pos[0])
                return True
        return False

    def _update_from_mouse(self, mx: int) -> None:
        frac = np.clip((mx - self.rect.x) / self.rect.width, 0.0, 1.0)
        self.value = self.min + frac * (self.max - self.min)

    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        """绘制滑块"""
        # 标签
        label_surf = font.render(
            f"{self.label}: {self.value:{self.fmt}}", True, Colors.TEXT_SECONDARY
        )
        screen.blit(label_surf, (self.rect.x, self.rect.y - 18))

        # 轨道
        track_rect = pygame.Rect(
            self.rect.x, self.rect.y + self.rect.height // 2 - 3,
            self.rect.width, 6
        )
        pygame.draw.rect(screen, Colors.SLIDER_TRACK, track_rect, border_radius=3)

        # 填充
        fill_width = int(self.rect.width * self.frac)
        if fill_width > 0:
            fill_rect = pygame.Rect(
                self.rect.x, self.rect.y + self.rect.height // 2 - 3,
                fill_width, 6
            )
            pygame.draw.rect(screen, Colors.SLIDER_FILL, fill_rect, border_radius=3)

        # 手柄
        handle_cx = self.rect.x + fill_width
        handle_cy = self.rect.y + self.rect.height // 2
        handle_color = Colors.SLIDER_HANDLE if (self.dragging or self.hover) else Colors.BTN_NORMAL
        pygame.draw.circle(screen, handle_color, (handle_cx, handle_cy), 8)
        pygame.draw.circle(screen, Colors.TEXT_PRIMARY, (handle_cx, handle_cy), 8, 1)


class Button:
    """自定义按钮组件"""

    def __init__(self, x: int, y: int, width: int, height: int,
                 text: str, color: Tuple = None, toggle: bool = False):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.color = color or Colors.BTN_NORMAL
        self.toggle = toggle
        self.toggled = False
        self.hover = False
        self.just_clicked = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        """返回True表示被点击"""
        self.just_clicked = False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.just_clicked = True
                if self.toggle:
                    self.toggled = not self.toggled
                return True
        elif event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
        return False

    def draw(self, screen: pygame.Surface, font: pygame.font.Font,
             disabled: bool = False) -> None:
        """绘制按钮"""
        # 选择颜色
        if disabled:
            bg = Colors.BTN_DISABLED
            fg = Colors.TEXT_MUTED
        elif self.toggled:
            bg = Colors.ACCENT_BLUE
            fg = Colors.TEXT_PRIMARY
        elif self.hover:
            bg = Colors.BTN_HOVER
            fg = Colors.TEXT_PRIMARY
        else:
            bg = self.color
            fg = Colors.TEXT_PRIMARY

        pygame.draw.rect(screen, bg, self.rect, border_radius=5)
        pygame.draw.rect(screen, Colors.GRID_MAJOR, self.rect, 1, border_radius=5)

        text_surf = font.render(self.text, True, fg)
        text_rect = text_surf.get_rect(center=self.rect.center)
        screen.blit(text_surf, text_rect)


class ToggleGroup:
    """互斥切换按钮组"""

    def __init__(self):
        self.buttons: list[Button] = []
        self._active_index: int = 0

    def add(self, btn: Button) -> None:
        btn.toggle = True
        self.buttons.append(btn)
        if len(self.buttons) == 1:
            btn.toggled = True

    def handle_event(self, event: pygame.event.Event) -> Optional[int]:
        """返回选中的按钮索引或None"""
        for i, btn in enumerate(self.buttons):
            if btn.handle_event(event):
                self._active_index = i
                # 取消其他按钮
                for j, other in enumerate(self.buttons):
                    other.toggled = (j == i)
                return i
        return None

    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        for btn in self.buttons:
            btn.draw(screen, font)

    @property
    def active_index(self) -> int:
        return self._active_index


# ================================================================
# 主应用类
# ================================================================

class RocketSimApp:
    """
    主应用程序
    ----------
    整合所有子系统: 编辑器、模拟器、渲染器、UI面板。
    """

    def __init__(self):
        # --- 初始化 Pygame ---
        pygame.init()
        pygame.display.set_caption(WINDOW_TITLE)

        # 使用非OPENGL模式以便绘制自定义UI
        self.screen = pygame.display.set_mode(
            (WINDOW_WIDTH, WINDOW_HEIGHT),
            pygame.DOUBLEBUF | pygame.HWSURFACE,
        )

        self.clock = pygame.time.Clock()
        self.running = True
        self.mode = AppMode.EDIT

        # --- 初始化 ModernGL (离屏渲染) ---
        try:
            self.gl_ctx = moderngl.create_standalone_context()
            self.gl_available = True
            print("[OK] ModernGL 独立上下文创建成功")
        except Exception as e:
            print(f"[WARN] ModernGL 不可用，回退到CPU渲染: {e}")
            self.gl_ctx = None
            self.gl_available = False

        # --- 子系统 ---
        self.editor = PixelEditor()
        self.simulation = Simulation()
        self.renderer: Optional[GPURenderer] = None

        if self.gl_available:
            try:
                self.renderer = GPURenderer(self.gl_ctx)
                print("[OK] GPU 渲染器初始化成功")
            except Exception as e:
                print(f"[WARN] GPU 渲染器初始化失败: {e}")
                self.gl_available = False

        # 连接回调
        self.editor.on_changed(self._on_grid_changed)
        self.simulation.on_temperature_changed(self._on_temp_changed)

        # --- GPU 渲染目标 ---
        self._grid_px_w = GRID_COLS * CELL_SIZE
        self._grid_px_h = GRID_ROWS * CELL_SIZE
        self._fbo: Optional[moderngl.Framebuffer] = None
        self._fbo_color: Optional[moderngl.Texture] = None
        self._grid_surface: Optional[pygame.Surface] = None

        if self.gl_available:
            self._setup_fbo()

        # --- UI 字体 (优先使用中文字体) ---
        self._font_small = self._get_font(18)
        self._font_normal = self._get_font(22)
        self._font_title = self._get_font(28)
        self._font_mono = self._get_font(16, monospace=True)

        self._setup_ui()

        # --- 鼠标状态 ---
        self._mouse_grid_pos: Tuple[Optional[int], Optional[int]] = (None, None)
        self._mouse_drawing = False
        self._mouse_erasing = False

        # --- 消息提示 ---
        self._toast_message: str = ""
        self._toast_timer: float = 0.0

    @staticmethod
    def _get_font(size: int, monospace: bool = False) -> pygame.font.Font:
        """获取支持中文的系统字体"""
        # 中文字体优先级
        chinese_fonts = [
            'Microsoft YaHei',      # 微软雅黑
            'DengXian',             # 等线
            'SimHei',               # 黑体
            'FangSong',             # 仿宋
            'KaiTi',                # 楷体
            'SimSun',               # 宋体
        ]
        # 等宽模式: 中文字体优先 (因为数据区有中文标签)
        mono_fonts = [
            'SimHei',               # 黑体 (等宽中文)
            'DengXian',             # 等线
            'Microsoft YaHei',      # 微软雅黑
            'Consolas',             # 英文等宽回退
        ]

        candidates = mono_fonts if monospace else chinese_fonts

        for name in candidates:
            try:
                font = pygame.font.SysFont(name, size)
                test = font.render('中', True, (255, 255, 255))
                if test.get_width() > 5:
                    return font
            except Exception:
                continue

        return pygame.font.Font(None, size)

    def _setup_fbo(self) -> None:
        """创建离屏渲染目标 (尺寸精确匹配网格像素区域)"""
        if not self.gl_available:
            return

        # FBO大小 = 网格像素尺寸, 避免坐标偏移问题
        self._grid_px_w = GRID_COLS * CELL_SIZE
        self._grid_px_h = GRID_ROWS * CELL_SIZE
        self._fbo_color = self.gl_ctx.texture((self._grid_px_w, self._grid_px_h), 4, dtype='u1')
        self._fbo = self.gl_ctx.framebuffer(
            color_attachments=[self._fbo_color],
        )
        self._grid_surface = pygame.Surface((self._grid_px_w, self._grid_px_h))

    def _setup_ui(self) -> None:
        """初始化UI组件 (新布局: 编辑工具紧凑排列 + 终端式控制台)"""
        px = GRID_VIEW_WIDTH + 15  # 面板起始X

        # --- 行1: 模式选择 ---
        self.mode_group = ToggleGroup()
        self.btn_edit_mode = Button(px, 8, 150, 30, "[E] 编辑模式")
        self.btn_sim_mode = Button(px + 155, 8, 150, 30, "[S] 模拟模式")
        self.btn_edit_mode.toggled = True
        self.mode_group.add(self.btn_edit_mode)
        self.mode_group.add(self.btn_sim_mode)

        # --- 编辑工具区 (紧凑排列) ---
        y = 44
        self._edit_tools_y = y
        # 工具 + 对称同行
        self.tool_group = ToggleGroup()
        btn_w = 98
        self.btn_brush = Button(px, y, btn_w, 24, "[B]笔刷")
        self.btn_eraser = Button(px + btn_w + 3, y, btn_w, 24, "[E]橡皮")
        self.btn_fill = Button(px + (btn_w + 3) * 2, y, btn_w, 24, "[G]填充")
        self.tool_group.add(self.btn_brush)
        self.tool_group.add(self.btn_eraser)
        self.tool_group.add(self.btn_fill)

        y = 72
        self.symmetry_group = ToggleGroup()
        sym_w = 72
        self.btn_sym_none = Button(px, y, sym_w, 22, "无")
        self.btn_sym_h = Button(px + sym_w + 3, y, sym_w, 22, "水平")
        self.btn_sym_v = Button(px + (sym_w + 3) * 2, y, sym_w, 22, "垂直")
        self.btn_sym_both = Button(px + (sym_w + 3) * 3, y, sym_w, 22, "双向")
        self.symmetry_group.add(self.btn_sym_none)
        self.symmetry_group.add(self.btn_sym_h)
        self.symmetry_group.add(self.btn_sym_v)
        self.symmetry_group.add(self.btn_sym_both)

        # 笔刷大小 + 预设同行
        y = 100
        self.brush_slider = Slider(px, y + 16, 300, 16, 1, 10, 1, "笔刷大小", ".0f")

        y = 138
        self.preset_btns: list[Button] = []
        preset_names = self.editor.presets
        pbtn_w = min(95, 300 // max(len(preset_names), 1))
        for i, name in enumerate(preset_names):
            short_name = name.replace("火箭", "").replace(" ", "") if len(name) > 4 else name
            self.preset_btns.append(
                Button(px + i * pbtn_w, y, pbtn_w - 4, 24, short_name)
            )

        y = 166
        self.btn_clear = Button(px, y, 145, 26, "X 清除画布", Colors.ACCENT_RED)
        self.btn_clear_sim = Button(px + 150, y, 150, 26, "T 重置温度")

        # --- 终端式控制台区域 ---
        self._console_y = 200
        self._console_rect = pygame.Rect(px - 8, self._console_y, PANEL_WIDTH - 4, 400)

        # 控制台内的滑块 (V/H/AoA + 时间倍速)
        cy = self._console_y + 22
        self.velocity_slider = Slider(
            px, cy + 18, 300, 16,
            VELOCITY_MIN, VELOCITY_MAX, DEFAULT_VELOCITY,
            "速度 (m/s)", ".0f"
        )
        cy += 34
        self.altitude_slider = Slider(
            px, cy + 18, 300, 16,
            ALTITUDE_MIN, ALTITUDE_MAX, DEFAULT_ALTITUDE,
            "高度 (m)", ".0f"
        )
        cy += 34
        self.aoa_slider = Slider(
            px, cy + 18, 300, 16,
            -30, 30, 0,
            "攻角 (deg)", ".1f"
        )
        cy += 34
        self.time_scale_slider = Slider(
            px, cy + 18, 300, 16,
            0.1, 10.0, 1.0,
            "时间倍速", ".1f"
        )
        # 控制台内的按钮
        cy += 42
        self.btn_play = Button(px, cy, 90, 28, "> 运行", Colors.ACCENT_GREEN)
        self.btn_pause = Button(px + 95, cy, 90, 28, "|| 暂停")
        self.btn_reset = Button(px + 190, cy, 95, 28, "<- 重置")

        # --- 热力图图例 ---
        self._legend_y = 608
        self._legend_rect = pygame.Rect(px, self._legend_y, 300, 70)

        # --- 底部状态栏 ---
        self._status_rect = pygame.Rect(0, WINDOW_HEIGHT - 30, WINDOW_WIDTH, 30)

    # ================================================================
    # 事件处理
    # ================================================================

    def handle_events(self) -> None:
        """处理所有事件"""
        self._mouse_grid_pos = self._get_grid_mouse_pos()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.KEYDOWN:
                self._handle_keydown(event)

            # ---- UI 事件 ----
            ui_handled = self._handle_ui_events(event)
            if ui_handled:
                continue

            # ---- 编辑器鼠标事件 ----
            self._handle_editor_events(event)

    def _handle_keydown(self, event: pygame.event.Event) -> None:
        """处理键盘事件"""
        if event.key == pygame.K_ESCAPE:
            self.running = False
        elif event.key == pygame.K_SPACE:
            # 空格切换运行/暂停
            self.simulation.running = not self.simulation.running
        elif event.key == pygame.K_TAB:
            # TAB切换模式
            self._toggle_mode()
        elif event.key == pygame.K_b:
            self.editor.tool = Tool.BRUSH
            self._sync_tool_buttons()
        elif event.key == pygame.K_e:
            self.editor.tool = Tool.ERASER
            self._sync_tool_buttons()
        elif event.key == pygame.K_g:
            self.editor.tool = Tool.FILL
            self._sync_tool_buttons()
        elif event.key == pygame.K_r:
            self.simulation.reset()

    def _handle_ui_events(self, event: pygame.event.Event) -> bool:
        """处理UI事件，返回True表示事件已被UI消费"""
        px = GRID_VIEW_WIDTH

        # 模式切换
        old_mode_idx = self.mode_group.active_index
        mode_idx = self.mode_group.handle_event(event)
        if mode_idx is not None and mode_idx != old_mode_idx:
            if mode_idx == 0:
                self.mode = AppMode.EDIT
                self.simulation.running = False
            else:
                self.mode = AppMode.SIMULATE
            return True

        if self.mode == AppMode.EDIT:
            # 工具切换
            old_tool = self.tool_group.active_index
            tool_idx = self.tool_group.handle_event(event)
            if tool_idx is not None and tool_idx != old_tool:
                tool_map = {0: Tool.BRUSH, 1: Tool.ERASER, 2: Tool.FILL}
                self.editor.tool = tool_map.get(tool_idx, Tool.BRUSH)
                return True

            # 对称模式
            old_sym = self.symmetry_group.active_index
            sym_idx = self.symmetry_group.handle_event(event)
            if sym_idx is not None and sym_idx != old_sym:
                sym_map = {0: SymmetryMode.NONE, 1: SymmetryMode.HORIZONTAL,
                           2: SymmetryMode.VERTICAL, 3: SymmetryMode.BOTH}
                self.editor.symmetry = sym_map.get(sym_idx, SymmetryMode.NONE)
                return True

            # 笔刷大小
            if self.brush_slider.handle_event(event):
                self.editor.brush_size = int(self.brush_slider.value)
                return True

            # 预设形状
            for i, btn in enumerate(self.preset_btns):
                if btn.handle_event(event):
                    names = self.editor.presets
                    if i < len(names):
                        self.editor.load_preset(names[i])
                        self._toast(f"已加载预设: {names[i]}")
                    return True

        # 飞行参数 (两种模式都可用)
        for slider in [self.velocity_slider, self.altitude_slider, self.aoa_slider]:
            if slider.handle_event(event):
                self._sync_flight_params()
                return True

        # 时间倍速
        if self.time_scale_slider.handle_event(event):
            self.simulation.time_scale = self.time_scale_slider.value
            return True

        # 播放/暂停/重置
        if self.btn_play.handle_event(event):
            if self.mode == AppMode.SIMULATE:
                self.simulation.running = True
                self._toast("模拟运行中...")
            return True

        if self.btn_pause.handle_event(event):
            self.simulation.running = False
            self._toast("模拟已暂停")
            return True

        if self.btn_reset.handle_event(event):
            self.simulation.reset()
            self.simulation.running = False
            self._sync_flight_params()
            self._toast("模拟已重置")
            return True

        if self.btn_clear.handle_event(event):
            self.editor.clear_grid()
            self._toast("画布已清除")
            return True

        if self.btn_clear_sim.handle_event(event):
            self.simulation.reset()
            self._toast("温度已重置为环境温度")
            return True

        return False

    def _handle_editor_events(self, event: pygame.event.Event) -> None:
        """处理编辑器鼠标事件"""
        if self.mode != AppMode.EDIT:
            return

        gx, gy = self._mouse_grid_pos
        in_grid = gx is not None

        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and in_grid:  # 左键
                self._mouse_drawing = True
                self.editor.paint_at(gx, gy)
            elif event.button == 3 and in_grid:  # 右键
                self._mouse_erasing = True
                # 临时切换到橡皮擦
                saved_tool = self.editor.tool
                self.editor.tool = Tool.ERASER
                self.editor.paint_at(gx, gy)
                self.editor.tool = saved_tool

        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self._mouse_drawing = False
            elif event.button == 3:
                self._mouse_erasing = False

        elif event.type == pygame.MOUSEMOTION:
            if self._mouse_drawing and in_grid:
                self.editor.paint_at(gx, gy)
            elif self._mouse_erasing and in_grid:
                saved_tool = self.editor.tool
                self.editor.tool = Tool.ERASER
                if in_grid:
                    self.editor.paint_at(gx, gy)
                self.editor.tool = saved_tool

    # ================================================================
    # 更新循环
    # ================================================================

    def update(self, dt: float) -> None:
        """每帧更新"""
        # 同步飞行参数
        self._sync_flight_params()

        # 运行模拟
        if self.mode == AppMode.SIMULATE:
            self.simulation.update(dt, self.editor.grid)

        # 更新toast计时器
        if self._toast_timer > 0:
            self._toast_timer -= dt

    # ================================================================
    # 渲染
    # ================================================================

    def render(self) -> None:
        """渲染整个画面"""
        # 1. 背景
        self.screen.fill(Colors.BG_DARK)

        # 2. 网格视图
        self._render_grid_view()

        # 2.5 分隔线
        pygame.draw.line(
            self.screen, Colors.GRID_MAJOR,
            (GRID_VIEW_WIDTH, 0), (GRID_VIEW_WIDTH, WINDOW_HEIGHT), 2
        )

        # 3. UI面板
        self._render_ui_panel()

        # 4. 状态栏
        self._render_status_bar()

        # 5. Toast消息
        self._render_toast()

        # 6. 提交到屏幕
        pygame.display.flip()

    def _render_grid_view(self) -> None:
        """渲染网格视图 (GPU 或 CPU 回退)"""
        if self.gl_available and self.renderer is not None:
            self._render_grid_gpu()
        else:
            self._render_grid_cpu()

        # 边框 (围绕网格像素区域)
        border_rect = pygame.Rect(
            GRID_OFFSET_X - 1, GRID_OFFSET_Y - 1,
            GRID_COLS * CELL_SIZE + 2, GRID_ROWS * CELL_SIZE + 2
        )
        pygame.draw.rect(self.screen, Colors.TEXT_PRIMARY, border_rect, 1)

    def _render_grid_gpu(self) -> None:
        """GPU渲染: 通过ModernGL FBO渲染到离屏纹理，再转为Pygame Surface"""
        if self._fbo is None or self._grid_surface is None:
            self._render_grid_cpu_to_surface()
            self.screen.blit(self._grid_surface, (GRID_OFFSET_X, GRID_OFFSET_Y))
            return

        try:
            # 更新纹理
            self.renderer.update_temperature_texture(self.simulation.temperature)
            self.renderer.update_rocket_mask(self.editor.grid.astype(np.float32))

            # 渲染到FBO (FBO尺寸 == 网格像素尺寸, 无偏移)
            self._fbo.use()
            self.renderer.resize_viewport(self._grid_px_w, self._grid_px_h)
            self.renderer.render()

            # 读取FBO内容
            data = self._fbo.read(
                viewport=(0, 0, self._grid_px_w, self._grid_px_h),
                components=4, dtype='u1',
            )

            # 转换为Pygame Surface
            # 注意: FBO读回(底行优先) + pygame.frombuffer(顶行优先) 自动抵消,
            # 无需额外翻转
            img = pygame.image.frombuffer(data, (self._grid_px_w, self._grid_px_h), 'RGBA')
            self._grid_surface.blit(img, (0, 0))

        except Exception as e:
            # GPU渲染失败时回退到CPU，渲染到同一surface
            if not hasattr(self, '_gpu_fail_warned'):
                print(f"[WARN] GPU渲染失败，回退到CPU: {e}")
                self._gpu_fail_warned = True
            self._render_grid_cpu_to_surface()

        # 使用偏移量绘制到主屏幕
        self.screen.blit(self._grid_surface, (GRID_OFFSET_X, GRID_OFFSET_Y))

    def _render_grid_cpu_to_surface(self) -> None:
        """CPU渲染到 _grid_surface (网格精确尺寸, 无偏移)"""
        if self._grid_surface is None:
            return
        surf = self._grid_surface
        pw, ph = self._grid_px_w, self._grid_px_h

        # 网格背景
        surf.fill(Colors.GRID_BG)

        # 绘制网格线 (从0开始, 无偏移)
        for col in range(GRID_COLS + 1):
            x = col * CELL_SIZE
            color = Colors.GRID_MAJOR if col % 10 == 0 else Colors.GRID_LINE
            pygame.draw.line(surf, color, (x, 0), (x, ph))

        for row in range(GRID_ROWS + 1):
            y = row * CELL_SIZE
            color = Colors.GRID_MAJOR if row % 10 == 0 else Colors.GRID_LINE
            pygame.draw.line(surf, color, (0, y), (pw, y))

        # 绘制火箭温度热力图
        temp = self.simulation.temperature
        rocket = self.editor.grid

        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if rocket[r, c] == 0:
                    continue
                t_norm = np.clip(
                    (temp[r, c] - MIN_TEMP_DISPLAY) / (MAX_TEMP_DISPLAY - MIN_TEMP_DISPLAY),
                    0.0, 1.0
                )
                idx = int(t_norm * (len(HEATMAP_LUT) - 1))
                color = tuple((HEATMAP_LUT[idx] * 255).astype(int))
                rect = pygame.Rect(
                    c * CELL_SIZE, r * CELL_SIZE,
                    CELL_SIZE, CELL_SIZE
                )
                pygame.draw.rect(surf, color, rect)

        # 编辑器光标
        if self.mode == AppMode.EDIT:
            gx, gy = self._mouse_grid_pos
            if gx is not None:
                cursor_rect = pygame.Rect(
                    gx * CELL_SIZE, gy * CELL_SIZE,
                    CELL_SIZE, CELL_SIZE
                )
                pygame.draw.rect(surf, Colors.ACCENT_BLUE, cursor_rect, 2)

    def _render_grid_cpu(self) -> None:
        """CPU回退渲染: 直接绘制到主屏幕"""
        self._render_grid_cpu_to_surface()
        if self._grid_surface:
            self.screen.blit(self._grid_surface, (GRID_OFFSET_X, GRID_OFFSET_Y))

    def _render_ui_panel(self) -> None:
        """渲染右侧控制面板 (终端式布局)"""
        px = GRID_VIEW_WIDTH + 15
        panel_x = GRID_VIEW_WIDTH

        # ---- 面板背景 ----
        panel_rect = pygame.Rect(panel_x, 0, PANEL_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, Colors.BG_PANEL, panel_rect)

        # ---- 模式切换 ----
        self.mode_group.draw(self.screen, self._font_small)

        # ---- 编辑工具区 (仅在编辑模式) ----
        if self.mode == AppMode.EDIT:
            y = self._edit_tools_y
            self.tool_group.draw(self.screen, self._font_small)
            self.symmetry_group.draw(self.screen, self._font_small)
            self.brush_slider.draw(self.screen, self._font_small)
            for btn in self.preset_btns:
                btn.draw(self.screen, self._font_small)
        self.btn_clear.draw(self.screen, self._font_small)
        self.btn_clear_sim.draw(self.screen, self._font_small)

        # ---- 分隔线 ----
        sep_y = self._console_y - 4
        pygame.draw.line(self.screen, Colors.GRID_MAJOR,
                         (panel_x + 8, sep_y), (panel_x + PANEL_WIDTH - 8, sep_y), 1)

        # ============================================
        #  终端式控制台
        # ============================================
        console = self._console_rect
        # 终端背景
        term_bg = pygame.Rect(console.x - 2, console.y - 2, console.width + 4, console.height + 4)
        pygame.draw.rect(self.screen, (8, 12, 22), term_bg)          # 深黑背景
        pygame.draw.rect(self.screen, Colors.GRID_MAJOR, term_bg, 1) # 边框
        pygame.draw.rect(self.screen, Colors.BG_PANEL, console)      # 内层

        # 终端标题栏
        title_h = 18
        title_rect = pygame.Rect(console.x, console.y, console.width, title_h)
        pygame.draw.rect(self.screen, Colors.GRID_MAJOR, title_rect)
        title_text = self._font_small.render(" SIM CONSOLE v1.0 ", True, Colors.TEXT_PRIMARY)
        self.screen.blit(title_text, (console.x + 4, console.y + 1))

        cy = console.y + title_h + 4

        # --- 飞行参数滑块 (内嵌在终端中) ---
        self.velocity_slider.draw(self.screen, self._font_small)
        self.altitude_slider.draw(self.screen, self._font_small)
        self.aoa_slider.draw(self.screen, self._font_small)
        self.time_scale_slider.draw(self.screen, self._font_small)

        # --- 模拟控制按钮 ---
        cy_btn = console.y + title_h + 4 + 34 * 4 + 2
        self.btn_play.draw(self.screen, self._font_small)
        self.btn_pause.draw(self.screen, self._font_small)
        self.btn_reset.draw(self.screen, self._font_small)

        # --- 实时数据 (终端风格滚动输出) ---
        data_y = cy_btn + 36
        # 分隔线
        pygame.draw.line(self.screen, Colors.GRID_LINE,
                         (console.x + 4, data_y), (console.x + console.width - 4, data_y), 1)

        # 收集数据
        mach = self.simulation.mach_number()
        rho = self.simulation.air_density(self.simulation.flight.altitude)
        q_flux = self.simulation.calculate_heat_flux(
            self.simulation.flight.velocity, self.simulation.flight.altitude
        )
        rocket_mask = self.editor.grid == 1
        pixel_count = int(np.sum(rocket_mask))

        # 终端风格前缀
        prefix = "> "
        info_lines = [
            f"{prefix}V={self.simulation.flight.velocity:6.0f} m/s  H={self.simulation.flight.altitude:6.0f} m  AoA={self.simulation.flight.angle_of_attack:+5.1f} deg",
            f"{prefix}Ma={mach:.3f}  rho={rho:.4f} kg/m3  Q={q_flux:.1f} W/m2",
            f"{prefix}pixels={pixel_count}  t_sim={self.simulation.time_elapsed:.2f}s  x{self.simulation.time_scale:.1f}",
        ]

        if pixel_count > 0:
            rocket_temps = self.simulation.temperature[rocket_mask]
            info_lines.append(
                f"{prefix}T_max={np.max(rocket_temps):6.0f} K  T_avg={np.mean(rocket_temps):6.0f} K"
            )

        status = "RUNNING" if self.simulation.running else "PAUSED"
        status_c = Colors.ACCENT_GREEN if self.simulation.running else Colors.TEXT_MUTED
        info_lines.append(f"{prefix}status=[{status}]")

        data_y += 4
        for line in info_lines:
            surf = self._font_mono.render(line, True, Colors.TEXT_SECONDARY)
            self.screen.blit(surf, (console.x + 6, data_y))
            data_y += 18

        # --- 热力图图例 ---
        ly = self._legend_y
        label_legend = self._font_title.render("温度图例", True, Colors.TEXT_PRIMARY)
        self.screen.blit(label_legend, (px, ly))
        ly += 26

        legend_w = 280
        legend_h = 14
        for i in range(legend_w):
            t = i / legend_w
            idx = int(t * (len(HEATMAP_LUT) - 1))
            color = tuple((HEATMAP_LUT[idx] * 255).astype(int))
            pygame.draw.line(self.screen, color, (px + 5 + i, ly), (px + 5 + i, ly + legend_h))
        pygame.draw.rect(self.screen, Colors.GRID_MAJOR,
                         (px + 5, ly, legend_w, legend_h), 1)

        ly += legend_h + 4
        for t_frac, label in [(0, "300K"), (0.25, "1000K"), (0.5, "1800K"),
                               (0.75, "2400K"), (1.0, "3000K")]:
            lx = px + 5 + int(t_frac * legend_w) - 15
            surf = self._font_small.render(label, True, Colors.TEXT_SECONDARY)
            self.screen.blit(surf, (lx, ly))

    def _render_status_bar(self) -> None:
        """渲染底部状态栏"""
        pygame.draw.rect(self.screen, Colors.BG_PANEL, self._status_rect)
        pygame.draw.line(self.screen, Colors.GRID_MAJOR,
                         (0, WINDOW_HEIGHT - 30),
                         (WINDOW_WIDTH, WINDOW_HEIGHT - 30), 1)

        # 模式
        mode_text = "编辑模式" if self.mode == AppMode.EDIT else "模拟模式"
        mode_color = Colors.ACCENT_BLUE if self.mode == AppMode.EDIT else Colors.ACCENT_ORANGE
        self._draw_status_text(f"模式: {mode_text}", 10, mode_color)

        # 网格坐标
        gx, gy = self._mouse_grid_pos
        if gx is not None:
            self._draw_status_text(f"网格: ({gx}, {gy})", 160, Colors.TEXT_SECONDARY)

        # 火箭像素数
        pixel_count = np.sum(self.editor.grid)
        self._draw_status_text(f"火箭像素: {pixel_count}", 320, Colors.TEXT_SECONDARY)

        # 温度信息
        if self.mode == AppMode.SIMULATE and pixel_count > 0:
            rocket_temps = self.simulation.temperature[self.editor.grid == 1]
            if len(rocket_temps) > 0:
                max_t = np.max(rocket_temps)
                avg_t = np.mean(rocket_temps)
                self._draw_status_text(
                    f"最高温度: {max_t:.0f} K | 平均: {avg_t:.0f} K",
                    500, Colors.ACCENT_RED
                )

        # 运行状态
        if self.mode == AppMode.SIMULATE:
            status = "● 运行中" if self.simulation.running else "○ 已暂停"
            sc = Colors.ACCENT_GREEN if self.simulation.running else Colors.TEXT_MUTED
            self._draw_status_text(status, 1080, sc)

    def _draw_status_text(self, text: str, x: int, color: Tuple) -> None:
        """在状态栏绘制文本"""
        surf = self._font_small.render(text, True, color)
        self.screen.blit(surf, (x, WINDOW_HEIGHT - 25))

    def _render_toast(self) -> None:
        """渲染提示消息"""
        if self._toast_timer <= 0:
            return
        alpha = min(255, int(self._toast_timer * 255))
        surf = self._font_normal.render(self._toast_message, True, Colors.TEXT_PRIMARY)
        surf.set_alpha(alpha)
        self.screen.blit(surf, (GRID_VIEW_WIDTH // 2 - surf.get_width() // 2, 5))

    # ================================================================
    # 辅助方法
    # ================================================================

    def _get_grid_mouse_pos(self) -> Tuple[Optional[int], Optional[int]]:
        """获取鼠标在网格中的坐标"""
        mx, my = pygame.mouse.get_pos()
        if mx < GRID_VIEW_WIDTH:
            return self.editor.screen_to_grid(mx, my)
        return None, None

    def _sync_flight_params(self) -> None:
        """将滑块值同步到模拟器"""
        self.simulation.state.flight.velocity = self.velocity_slider.value
        self.simulation.state.flight.altitude = self.altitude_slider.value
        self.simulation.state.flight.angle_of_attack = self.aoa_slider.value

    def _sync_tool_buttons(self) -> None:
        """同步工具按钮状态"""
        tool_to_idx = {Tool.BRUSH: 0, Tool.ERASER: 1, Tool.FILL: 2}
        idx = tool_to_idx.get(self.editor.tool, 0)
        for i, btn in enumerate(self.tool_group.buttons):
            btn.toggled = (i == idx)
        self.tool_group._active_index = idx

    def _toggle_mode(self) -> None:
        """切换编辑/模拟模式"""
        if self.mode == AppMode.EDIT:
            self.mode = AppMode.SIMULATE
            self.btn_edit_mode.toggled = False
            self.btn_sim_mode.toggled = True
            self.mode_group._active_index = 1
            self.simulation.set_rocket_temperature(self.editor.grid, ambient_only=True)
        else:
            self.mode = AppMode.EDIT
            self.btn_edit_mode.toggled = True
            self.btn_sim_mode.toggled = False
            self.mode_group._active_index = 0
            self.simulation.running = False

    def _toast(self, msg: str, duration: float = 2.0) -> None:
        """显示提示消息"""
        self._toast_message = msg
        self._toast_timer = duration

    def _on_grid_changed(self) -> None:
        """编辑器网格变化回调"""
        self.simulation.set_rocket_temperature(self.editor.grid, ambient_only=True)

    def _on_temp_changed(self) -> None:
        """温度变化回调 (当前不需要额外操作)"""
        pass

    # ================================================================
    # 主循环
    # ================================================================

    def run(self) -> None:
        """运行主循环"""
        while self.running:
            dt = self.clock.tick(60) / 1000.0  # 限制60 FPS, dt 单位为秒

            self.handle_events()
            self.update(dt)
            self.render()

        self.cleanup()

    def cleanup(self) -> None:
        """清理资源"""
        if self.renderer:
            self.renderer.cleanup()
        pygame.quit()
        sys.exit()


# ================================================================
# 程序入口
# ================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("  PyroPixel — 像素火箭气动加热模拟器")
    print("  GPU Accelerated | ModernGL + Pygame")
    print("=" * 60)
    print()
    print("Controls:")
    print("  Left Drag  - Draw pixels")
    print("  Right Drag - Erase pixels")
    print("  TAB        - Toggle Edit/Simulate mode")
    print("  Space      - Run/Pause simulation")
    print("  B/E/G      - Brush/Eraser/Fill tools")
    print("  R          - Reset simulation")
    print("  ESC        - Quit")
    print()
    print("Draw rocket shape in Edit mode, then TAB to Simulate!")
    print("Adjust velocity/altitude/AoA to observe heating effects.")
    print()

    app = RocketSimApp()

    # 加载默认预设以便快速演示
    app.editor.load_preset("经典火箭")
    app._toast("已加载预设: 经典火箭 — 开始编辑或切换到模拟模式！", 4.0)

    app.run()
