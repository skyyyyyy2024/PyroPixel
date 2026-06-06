"""
GPU 渲染器模块
==============
使用 ModernGL (OpenGL) 将温度数据渲染为热力图。
核心: 将温度网格作为纹理上传到GPU，由片段着色器完成色阶映射。
"""

from typing import Optional, Tuple
import numpy as np
import moderngl

from config import (
    GRID_COLS, GRID_ROWS,
    MIN_TEMP_DISPLAY, MAX_TEMP_DISPLAY,
    HEATMAP_LUT,
)

# ================================================================
# GLSL 着色器
# ================================================================

VERTEX_SHADER = """
    #version 330
    in vec2 in_position;
    in vec2 in_texcoord;
    out vec2 v_texcoord;

    void main() {
        gl_Position = vec4(in_position, 0.0, 1.0);
        v_texcoord = in_texcoord;
    }
"""

FRAGMENT_SHADER = """
    #version 330
    uniform sampler2D u_temperature;
    uniform sampler2D u_rocket_mask;
    uniform sampler2D u_heatmap_lut;  // 256x1 查找表纹理
    uniform float u_temp_min;
    uniform float u_temp_max;
    uniform int u_grid_cols;
    uniform int u_grid_rows;
    in vec2 v_texcoord;
    out vec4 frag_color;

    void main() {
        // 直接使用纹理坐标 (数据上传时已正确排列)
        vec2 uv = v_texcoord;

        float temp = texture(u_temperature, uv).r;
        float mask = texture(u_rocket_mask, uv).r;

        // 非火箭区域透明
        if (mask < 0.5) {
            // 画网格线
            float cx = uv.x * float(u_grid_cols);
            float cy = uv.y * float(u_grid_rows);
            float fx = fract(cx);
            float fy = fract(cy);
            float line = 0.0;

            // 每个像素单元画细边框
            if (fx < 0.05 || fy < 0.05) {
                line = 0.06;
            }

            // 每10个单元画粗线
            if (fract(cx / 10.0) < 0.02 || fract(cy / 10.0) < 0.02) {
                line = 0.12;
            }

            frag_color = vec4(0.07, 0.09, 0.14, 1.0);
            if (line > 0.0) {
                frag_color = mix(frag_color, vec4(0.14, 0.16, 0.24, 1.0), line * 1.5);
            }
        } else {
            // 归一化温度
            float t_norm = clamp((temp - u_temp_min) / (u_temp_max - u_temp_min), 0.0, 1.0);

            // 从查找表纹理采样
            // LUT 纹理宽度256，从t_norm映射到纹理坐标
            float lut_u = t_norm;  // 纹理坐标0~1
            vec3 heat_color = texture(u_heatmap_lut, vec2(lut_u, 0.5)).rgb;

            frag_color = vec4(heat_color, 1.0);
        }
    }
"""

# ================================================================
# 顶点数据
# ================================================================


def _build_fullscreen_quad() -> np.ndarray:
    """构建覆盖全屏的四边形的顶点数组 (位置 + 纹理坐标)"""
    # 位置(x,y), 纹理坐标(u,v)
    return np.array([
        # x,    y,    u,   v
        -1.0, -1.0,   0.0, 0.0,
         1.0, -1.0,   1.0, 0.0,
        -1.0,  1.0,   0.0, 1.0,
         1.0,  1.0,   1.0, 1.0,
    ], dtype=np.float32)


class GPURenderer:
    """
    GPU 加速渲染器
    --------------
    使用 ModernGL 将温度数据渲染为热力图。

    架构:
    - 温度纹理 (R32F): 每个像素的当前温度
    - 火箭遮罩纹理 (R32F): 标记哪些像素属于火箭
    - LUT纹理 (RGB8): 256x1 热力图色阶查找表
    - 片段着色器根据温度从LUT采样输出颜色
    """

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self._program: Optional[moderngl.Program] = None
        self._vao: Optional[moderngl.VertexArray] = None
        self._temp_tex: Optional[moderngl.Texture] = None
        self._mask_tex: Optional[moderngl.Texture] = None
        self._lut_tex: Optional[moderngl.Texture] = None

        self._setup()

    def _setup(self) -> None:
        """初始化着色器和几何体"""
        ctx = self.ctx

        # 编译着色器
        self._program = ctx.program(
            vertex_shader=VERTEX_SHADER,
            fragment_shader=FRAGMENT_SHADER,
        )

        # 创建全屏四边形
        vertices = _build_fullscreen_quad()
        vbo = ctx.buffer(vertices.tobytes())

        self._vao = ctx.vertex_array(
            self._program,
            [
                (vbo, '2f 2f', 'in_position', 'in_texcoord'),
            ],
        )

        # 创建温度纹理 (R32F, 单通道浮点)
        self._temp_tex = ctx.texture(
            (GRID_COLS, GRID_ROWS), 1,
            dtype='f4',
        )
        self._temp_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self._temp_tex.repeat_x = False
        self._temp_tex.repeat_y = False

        # 创建火箭遮罩纹理
        self._mask_tex = ctx.texture(
            (GRID_COLS, GRID_ROWS), 1,
            dtype='f4',
        )
        self._mask_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)

        # 创建 LUT 纹理 (256x1, RGB8)
        lut_data = (HEATMAP_LUT * 255).astype(np.uint8)
        # 扩展为 256x1 RGB
        lut_rgb = lut_data.reshape(1, 256, 3)  # 确保形状正确
        self._lut_tex = ctx.texture(
            (256, 1), 3,
            data=lut_rgb.tobytes(),
            dtype='u1',
        )
        self._lut_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        # 设置 Uniform
        self._program['u_temp_min'] = MIN_TEMP_DISPLAY
        self._program['u_temp_max'] = MAX_TEMP_DISPLAY
        self._program['u_grid_cols'] = GRID_COLS
        self._program['u_grid_rows'] = GRID_ROWS

    def update_temperature_texture(self, temperature: np.ndarray) -> None:
        """上传温度数据到GPU纹理"""
        if self._temp_tex is None:
            return
        # 确保数据是 float32 且形状正确
        data = np.ascontiguousarray(temperature, dtype=np.float32)
        if data.shape != (GRID_ROWS, GRID_COLS):
            data = data.reshape(GRID_ROWS, GRID_COLS)
        self._temp_tex.write(data.tobytes())

    def update_rocket_mask(self, rocket_grid: np.ndarray) -> None:
        """上传火箭遮罩到GPU纹理"""
        if self._mask_tex is None:
            return
        data = np.ascontiguousarray(rocket_grid, dtype=np.float32)
        if data.shape != (GRID_ROWS, GRID_COLS):
            data = data.reshape(GRID_ROWS, GRID_COLS)
        self._mask_tex.write(data.tobytes())

    def render(self) -> None:
        """执行一次渲染"""
        if self._vao is None:
            return

        # 绑定纹理到纹理单元
        self._temp_tex.use(location=0)
        self._mask_tex.use(location=1)
        self._lut_tex.use(location=2)

        self._program['u_temperature'] = 0
        self._program['u_rocket_mask'] = 1
        self._program['u_heatmap_lut'] = 2

        # 清除背景
        self.ctx.clear(0.07, 0.09, 0.14, 1.0)

        # 开启混合 (用于网格线半透明)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # 绘制
        self._vao.render(mode=moderngl.TRIANGLE_STRIP)

        self.ctx.disable(moderngl.BLEND)

    def resize_viewport(self, width: int, height: int) -> None:
        """调整视口大小"""
        self.ctx.viewport = (0, 0, width, height)

    def cleanup(self) -> None:
        """释放GPU资源"""
        for resource in [self._vao, self._temp_tex, self._mask_tex,
                         self._lut_tex, self._program]:
            if resource is not None:
                resource.release()

    def get_pixel_info(self, gx: int, gy: int,
                       temperature: np.ndarray,
                       rocket_grid: np.ndarray) -> str:
        """获取指定像素的信息字符串"""
        if 0 <= gy < GRID_ROWS and 0 <= gx < GRID_COLS:
            is_rocket = rocket_grid[gy, gx] == 1
            temp = temperature[gy, gx]
            if is_rocket:
                return f"火箭体  |  温度: {temp:.1f} K  |  坐标: ({gx}, {gy})"
            else:
                return f"空域    |  坐标: ({gx}, {gy})"
        return ""

    def temperature_to_color(self, temp_k: float) -> Tuple[int, int, int]:
        """CPU端的温度→颜色映射 (用于UI面板)"""
        t_norm = np.clip(
            (temp_k - MIN_TEMP_DISPLAY) / (MAX_TEMP_DISPLAY - MIN_TEMP_DISPLAY),
            0.0, 1.0
        )
        idx = int(t_norm * (len(HEATMAP_LUT) - 1))
        rgb = HEATMAP_LUT[idx]
        return tuple((rgb * 255).astype(int))
