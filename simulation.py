"""
物理模拟模块
============
实现气动加热计算。根据飞行速度、高度和攻角，
计算火箭每个像素单元的加热速率和温度变化。
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable

from config import (
    GRID_COLS, GRID_ROWS,
    SEA_LEVEL_DENSITY, SCALE_HEIGHT, GRAVITY,
    AMBIENT_TEMP, MAX_TEMP_DISPLAY,
    STAGNATION_HEATING_COEFF,
    THERMAL_DIFFUSIVITY,
    SPECIFIC_HEAT, CELL_MASS,
    COOLING_COEFF,
    DEFAULT_VELOCITY, DEFAULT_ALTITUDE, DEFAULT_ANGLE_OF_ATTACK,
)


@dataclass
class FlightState:
    """飞行状态参数"""
    velocity: float = DEFAULT_VELOCITY       # m/s
    altitude: float = DEFAULT_ALTITUDE       # m
    angle_of_attack: float = DEFAULT_ANGLE_OF_ATTACK  # 度


@dataclass
class SimState:
    """模拟器内部状态"""
    temperature: np.ndarray                  # 温度网格 (K)
    flight: FlightState = field(default_factory=FlightState)
    running: bool = False                    # 是否正在运行
    time_elapsed: float = 0.0                # 累计模拟时间
    time_scale: float = 1.0                  # 时间倍速

    @classmethod
    def create(cls) -> 'SimState':
        return cls(
            temperature=np.full((GRID_ROWS, GRID_COLS), AMBIENT_TEMP, dtype=np.float32),
        )


class Simulation:
    """
    气动加热模拟器
    --------------
    负责：
    1. 根据飞行参数计算大气密度
    2. 计算驻点加热速率
    3. 计算每个像素单元的热对流和热传导
    4. 应用散热（对流冷却）
    """

    def __init__(self):
        self.state = SimState.create()
        self._rocket_grid: Optional[np.ndarray] = None
        self._on_temperature_changed: list[Callable[[], None]] = []

    # ================================================================
    # 大气模型
    # ================================================================

    @staticmethod
    def air_density(altitude: float) -> float:
        """
        计算给定高度的大气密度 (简化指数大气模型)
        ρ(h) = ρ₀ * exp(-h / H)
        """
        return SEA_LEVEL_DENSITY * np.exp(-altitude / SCALE_HEIGHT)

    @staticmethod
    def speed_of_sound(altitude: float) -> float:
        """
        计算音速 (简化模型，仅依赖高度)
        T(h) ≈ 288.15 - 0.0065 * h (对流层线性递减)
        a = sqrt(γ * R * T)
        """
        # 对流层温度递减率
        temp = 288.15 - 0.0065 * min(altitude, 11000.0)
        # 平流层恒温
        if altitude > 11000:
            temp = 216.65
        return np.sqrt(1.4 * 287.05 * temp)

    def mach_number(self) -> float:
        """计算当前马赫数"""
        a = self.speed_of_sound(self.state.flight.altitude)
        if a < 1e-6:
            return 0.0
        return self.state.flight.velocity / a

    # ================================================================
    # 加热计算
    # ================================================================

    def calculate_heat_flux(self, velocity: float, altitude: float) -> float:
        """
        计算驻点热流密度 (Sutton-Graves 简化形式)
        q_stag = k * sqrt(ρ / r_n) * V³

        简化版: q = C * sqrt(ρ) * V³
        """
        rho = self.air_density(altitude)
        if rho < 1e-10:
            return 0.0
        return STAGNATION_HEATING_COEFF * np.sqrt(rho) * (velocity ** 3)

    def get_flow_direction(self) -> np.ndarray:
        """
        根据攻角计算来流方向向量 (2D)
        返回 (dx, dy) 单位向量
        """
        aoa_rad = np.radians(self.state.flight.angle_of_attack)
        # 默认流动从上到下 (火箭向上飞行)
        # 攻角为正 = 来流偏向右
        dx = np.sin(aoa_rad)
        dy = -np.cos(aoa_rad)
        return np.array([dx, dy])

    def find_exposed_faces(self, rocket: np.ndarray, flow_dir: np.ndarray) -> np.ndarray:
        """
        找寻面向来流的暴露面（前缘）。
        使用NumPy向量化: 向上游方向平移网格，暴露面 = 火箭单元 AND 上游为空。
        """
        rows, cols = rocket.shape
        dx, dy = flow_dir

        # 确定来流方向 (flow_dir 指向来流来源方向)
        dr_main = int(np.sign(dy)) if abs(dy) > 0.01 else 0
        dc_main = int(np.sign(dx)) if abs(dx) > 0.01 else 0
        if dr_main == 0 and dc_main == 0:
            dr_main = -1  # 默认来流从上方

        # 构建上游邻居网格: upstream[r,c] = 1 if 上游邻居(r+dr, c+dc)存在火箭
        upstream_v = np.zeros_like(rocket, dtype=np.float32)
        if dr_main == -1:  # 来流从上方: 上游 = 上方邻居 (r-1, c)
            upstream_v[1:, :] = rocket[:-1, :]
        elif dr_main == 1:  # 来流从下方: 上游 = 下方邻居 (r+1, c)
            upstream_v[:-1, :] = rocket[1:, :]
        else:
            upstream_v[:, :] = rocket[:, :]  # 无垂直分量

        upstream_h = np.zeros_like(rocket, dtype=np.float32)
        if dc_main == -1:  # 来流从左方: 上游 = 左方邻居 (r, c-1)
            upstream_h[:, 1:] = rocket[:, :-1]
        elif dc_main == 1:  # 来流从右方: 上游 = 右方邻居 (r, c+1)
            upstream_h[:, :-1] = rocket[:, 1:]
        else:
            upstream_h[:, :] = rocket[:, :]  # 无水平分量

        # 暴露面: 火箭单元 AND 上游邻居非火箭(被空气包围)
        # 对于对角来流: 需要垂直和水平上游都存在才能遮挡
        rocket_f = rocket.astype(np.float32)
        exposed = rocket_f * (1.0 - upstream_v * upstream_h)

        return exposed

    # ================================================================
    # 模拟步进
    # ================================================================

    def update(self, dt: float, rocket_grid: np.ndarray) -> None:
        """
        执行一个时间步长的模拟。

        参数:
            dt: 时间步长 (秒)
            rocket_grid: 当前火箭形状网格
        """
        if not self.state.running:
            return

        self._rocket_grid = rocket_grid
        flow = self.get_flow_direction()
        q_stag = self.calculate_heat_flux(
            self.state.flight.velocity,
            self.state.flight.altitude,
        )

        # 缩放 dt 以适应倍速
        dt_scaled = dt * self.state.time_scale
        self.state.time_elapsed += dt_scaled

        T = self.state.temperature
        rocket = rocket_grid.astype(np.float32)

        # --- 1. 气动加热 (前缘驻点加热) ---
        exposed = self.find_exposed_faces(rocket_grid, flow)
        heating = q_stag * exposed / (SPECIFIC_HEAT * CELL_MASS)
        T += heating * dt_scaled * rocket

        # --- 2. 热传导 (扩散) ---
        # 使用显式有限差分: T_new = T + alpha * dt * laplacian(T)
        laplacian = np.zeros_like(T)
        # 只对火箭内部像素计算拉普拉斯算子
        # 边界处理: 外推法 (零梯度)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted = np.roll(T, (dr, dc), axis=(0, 1))
            # 修正边界
            if dr == -1:
                shifted[-1, :] = T[-1, :]
            elif dr == 1:
                shifted[0, :] = T[0, :]
            if dc == -1:
                shifted[:, -1] = T[:, -1]
            elif dc == 1:
                shifted[:, 0] = T[:, 0]
            laplacian += shifted - T

        diffusion = THERMAL_DIFFUSIVITY * laplacian * rocket
        T += diffusion * dt_scaled

        # --- 3. 对流冷却 (向环境散热) ---
        cooling = COOLING_COEFF * (T - AMBIENT_TEMP) * rocket
        T -= cooling * dt_scaled

        # --- 4. 边界约束 ---
        # 确保温度不低于环境温度，且只对火箭单元限制
        T = np.maximum(T, AMBIENT_TEMP * rocket)

        # 非火箭区域设回环境温度
        T[rocket == 0] = AMBIENT_TEMP

        self.state.temperature = T
        self._notify_temperature_changed()

    def reset(self) -> None:
        """重置模拟"""
        self.state.temperature = np.full(
            (GRID_ROWS, GRID_COLS), AMBIENT_TEMP, dtype=np.float32
        )
        self.state.time_elapsed = 0.0
        self._notify_temperature_changed()

    def set_rocket_temperature(
        self, rocket_grid: np.ndarray, ambient_only: bool = True
    ) -> None:
        """
        根据当前火箭形状重置温度。
        如果 ambient_only=True，只重置新增的火箭单元为环境温度。
        """
        if ambient_only and self._rocket_grid is not None:
            # 只重置新增区域
            new_cells = (rocket_grid == 1) & (self._rocket_grid == 0)
            self.state.temperature[new_cells] = AMBIENT_TEMP
            # 清除被删除的单元
            removed = (rocket_grid == 0) & (self._rocket_grid == 1)
            self.state.temperature[removed] = AMBIENT_TEMP
        else:
            T = self.state.temperature
            T[rocket_grid == 1] = np.maximum(T[rocket_grid == 1], AMBIENT_TEMP)
            T[rocket_grid == 0] = AMBIENT_TEMP

        self._rocket_grid = rocket_grid.copy()
        self._notify_temperature_changed()

    # ================================================================
    # 回调机制
    # ================================================================

    def on_temperature_changed(self, callback: Callable[[], None]) -> None:
        self._on_temperature_changed.append(callback)

    def _notify_temperature_changed(self) -> None:
        for cb in self._on_temperature_changed:
            cb()

    # ================================================================
    # 属性访问
    # ================================================================
    @property
    def temperature(self) -> np.ndarray:
        return self.state.temperature

    @property
    def flight(self) -> FlightState:
        return self.state.flight

    @property
    def running(self) -> bool:
        return self.state.running

    @running.setter
    def running(self, val: bool) -> None:
        self.state.running = val

    @property
    def time_elapsed(self) -> float:
        return self.state.time_elapsed

    @property
    def time_scale(self) -> float:
        return self.state.time_scale

    @time_scale.setter
    def time_scale(self, val: float) -> None:
        self.state.time_scale = max(0.1, min(10.0, val))
