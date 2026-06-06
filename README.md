# 🔥 PyroPixel — 2D 像素火箭气动加热模拟器

> *Voxel 建模 × 实时物理可视化 × GPU 加速*

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![ModernGL](https://img.shields.io/badge/GPU-ModernGL-orange.svg)](https://github.com/moderngl/moderngl)
[![Pygame](https://img.shields.io/badge/UI-Pygame-green.svg)](https://www.pygame.org/)
[![License](https://img.shields.io/badge/license-MIT-purple.svg)](LICENSE)

**PyroPixel** 是一款桌面工程工具，用于在用户自定义的火箭外形上实时模拟大气层气动加热效应。通过像素级编辑器绘制火箭截面，GPU 着色器实时渲染温度热力图。

---

## 📸 界面预览

```
┌──────────────────────────────────────────────┬──────────────┐
│                                              │ [E]编辑 [S]模拟│
│          🔥 热力图渲染区 (GPU)               │ 笔刷 橡皮 填充 │
│                                              │ 无 水平 垂直   │
│    🚀                                       │ 笔刷大小 ═══  │
│    经典火箭 - 实时温度                       │ [经典][再入]  │
│                                              ├──────────────┤
│    蓝 ── 青 ── 绿 ── 黄 ── 红 ── 白        │ SIM CONSOLE   │
│    300K                         3000K        │ > V=500 H=0   │
│                                              │ > Ma=1.47 ... │
│                                              │ > T_max=300K  │
│                                              │ [>运行][暂停] │
├──────────────────────────────────────────────┴──────────────┤
│ 模式: 编辑模式 | 网格: (40,30) | 火箭像素: 778              │
└──────────────────────────────────────────────────────────────┘
```

---

## ✨ 核心特性

- **🎨 像素编辑器** — 网格画布上自由绘制火箭截面，支持笔刷/橡皮/填充/对称
- **🔥 物理模拟** — 简化 Sutton-Graves 驻点加热模型: *Q ~ √ρ · V³*
- **⚡ GPU 加速** — ModernGL 着色器实时渲染热力图，RTX 4060 丝滑运行
- **🖥️ 终端式控制台** — 飞行参数与实时数据以终端风格滚动输出
- **🎮 直观操作** — 键盘快捷键 + 鼠标交互，所见即所得
- **📐 预设形状** — 内置经典火箭/再入舱/导弹模板，一键加载

---

## 🚀 快速开始

### 环境要求

- Windows 10+ / Linux / macOS
- Python 3.10+
- OpenGL 3.3+ 支持 (NVIDIA/AMD/Intel 均可)
- 推荐: 独立显卡 (RTX 4060 测试通过)

### 安装

```bash
# 1. 克隆项目
git clone https://github.com/yourname/pyropixel.git
cd pyropixel

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动
python main.py
```

### 操作说明

| 操作 | 方式 |
|------|------|
| 绘制像素 | 🖱️ 左键拖拽 |
| 擦除像素 | 🖱️ 右键拖拽 |
| 切换 编辑/模拟 模式 | `TAB` |
| 运行/暂停 模拟 | `Space` |
| 笔刷工具 | `B` |
| 橡皮工具 | `E` |
| 填充工具 | `G` |
| 重置模拟 | `R` |
| 退出 | `ESC` |

---

## 📐 物理模型

### 大气模型
$$\rho(h) = \rho_0 \cdot e^{-h/H}$$

其中 $\rho_0 = 1.225 \text{ kg/m}^3$ (海平面), $H = 8500 \text{ m}$ (标高)

### 驻点加热 (Sutton-Graves 简化)
$$q_{stag} = k \cdot \sqrt{\rho} \cdot V^3$$

其中 $k = 1.83 \times 10^{-4}$

### 热传导
$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T + \frac{q_{stag}}{c_p \cdot m_{cell}} - \beta(T - T_{amb})$$

- $\alpha$: 热扩散系数
- $\beta$: 对流冷却系数
- $T_{amb} = 300\text{ K}$: 环境温度

---

## 🏗️ 项目架构

```
pyropixel/
├── main.py          # 主入口, Pygame 窗口, UI面板, 事件循环
├── config.py        # 全局常量, 暗色主题, 热力图色阶 LUT
├── editor.py        # 像素网格编辑器 (笔刷/橡皮/填充/对称)
├── simulation.py    # 气动加热物理引擎
├── renderer.py      # ModernGL GPU 渲染器 (GLSL 着色器)
└── requirements.txt # Python 依赖
```

### 渲染管线

```
温度数组(NumPy) → GPU纹理(R32F) → 片段着色器 → LUT采样 → 热力图
火箭遮罩(NumPy) → GPU纹理(R32F) ──────────────→ 网格线绘制 ─→ 输出
                                                      ↓
                                            FBO离屏渲染 → Pygame Surface
```

---

## 🔧 技术栈

| 层 | 技术 | 说明 |
|----|------|------|
| 窗口/输入 | Pygame 2.6 | 软渲染窗口、鼠标键盘事件 |
| GPU 渲染 | ModernGL 5.12 | OpenGL 3.3 独立上下文、FBO 离屏 |
| 着色器 | GLSL 330 | 顶点+片段着色器，256级LUT热力图 |
| 数值计算 | NumPy 2.3 | 向量化物理、网格操作 |
| 字体 | Microsoft YaHei | 中文UI渲染 |

---

## 🧪 性能验证

```
GPU: NVIDIA GeForce RTX 4060 Laptop
ModernGL: 5.12.0 | OpenGL: 3.3.0
Grid: 80×60 (4800 cells)
FBO: 880×660 @ 60 FPS

✅ GPU渲染: < 1ms/帧
✅ 物理更新: < 0.5ms/帧  
✅ CPU回退: 4800次 draw.rect/帧 (< 5ms)
```

---

## 📝 待开发 (Roadmap)

- [ ] 3D 体素扩展 (ModernGL 3D 渲染)
- [ ] 热尾流粒子效果
- [ ] JSON 保存/加载火箭设计
- [ ] 多级大气模型 (US Standard Atmosphere 1976)
- [ ] 烧蚀效应模拟
- [ ] 导出温度分布报告

---

## 📄 许可

MIT License — 详见 [LICENSE](LICENSE)

---

*Made with ❤️‍🔥 for rocket science*
