# Quantum Counterfactuality Lab

Quantum Counterfactuality Lab（量子反事实实验室）是一个以量子物理建模和数值实验为核心的项目，目标是研究无相互作用测量及其量子芝诺增强方案。目前仓库已完成 **Phase 1：理想单光子 Mach–Zehnder Interferometer 数值引擎**和 **Phase 1.5：Pygame 交互可视化层**。

AI 只用于辅助编码、测试、调试、文档和可视化；AI 不是本项目的研究对象，项目也不包含机器学习功能。

## 长期路线

1. 理想单光子 Mach–Zehnder 干涉仪（当前阶段）；
2. 理想 Elitzur–Vaidman Bomb Tester；
3. 非理想 interaction-free measurement；
4. Quantum Zeno enhanced bomb tester；
5. 在损耗、噪声和实验参数下比较原始 EV 与 Zeno 方案。

下一阶段将加入理想 Elitzur–Vaidman 吸收炸弹，但 Phase 2 **尚未实现**。

## Phase 1 已实现

- 二维 upper/lower path Hilbert space 与复概率振幅；
- 任意概率反射率的无损分束器；
- lower path 相位演化；
- 显式的三步 MZI 状态演化；
- Born rule 的 `D0`、`D1` 理论概率；
- 可注入 `numpy.random.Generator` 或 seed 的单次及多次单光子采样；
- counts、observed frequencies、absolute errors 与 binomial standard errors；
- 相位扫描、Monte Carlo 收敛 CSV 和两张结果图；
- 最小 Streamlit 教学/科研页面；
- 物理不变量、非法输入和统计一致性的自动测试。

## Phase 1.5：交互式 Pygame 实验台

Phase 1.5 在现有数值引擎之上增加一个 1280 × 800 的交互实验层。窗口显示 photon source、BS1、upper/lower paths、mirrors、lower-path phase shifter、BS2 和 `D0`/`D1` detectors，并提供：

- `R1`、`R2` 和 `phi` 滑块；
- 满足 `1 <= N <= 1_000_000` 的 photon count 输入；
- `Animate 1` 单光子动画；
- `Run N` Monte Carlo 批量实验；
- 当前阶段标签、只读 state vector、路径 amplitudes 与 detector probabilities；
- theoretical probability、observed counts、observed frequencies 和 absolute errors。

Single-photon 动画在 BS1 之后同时显示两条未测量路径上的 amplitude packets；它不会随机画出一条“实际路径”。packet opacity 仅用于定性表达已有阶段态的 amplitude magnitude：它不是路径概率，也不是额外的路径测量。`R1=0`、`R1=1` 或某条路径振幅接近零时，对应 packet 会隐藏或显著减弱，避免暗示光子总是等强度分成两路。

单光子 detector outcome 在动画启动时由现有 `run_single_trial` 采样一次，随后动画完全确定性地推进。该 click 只保存在独立的 last-click 显示中，不会计入 batch statistics；批量统计只由 `Run N` 调用现有 `run_trials` 生成。IDLE inspector 始终显示当前参数对应的 `output_state`，参数变化后立即刷新。

启动图形界面：

```bash
quantum-mzi-pygame
```

也可以直接运行模块：

```bash
python -m quantum_counterfactuality.visualization.pygame_app
```

Pygame 层不定义 beam-splitter/phase matrices，不演化 quantum state，不重算 detector probabilities，也不在 renderer 中采样。detector probabilities 直接读取 `MachZehnderResult.detector_probabilities`；物理计算仍只存在于 `core/`、`experiments/` 和 `simulation/`。

## 物理约定

有序路径基为

\[
|u\rangle=\begin{pmatrix}1\\0\end{pmatrix},\qquad
|l\rangle=\begin{pmatrix}0\\1\end{pmatrix},
\]

默认输入为 \(|\psi_0\rangle=|u\rangle\)。index 0 对应 upper path 和 `D0`，index 1 对应 lower path 和 `D1`。所有状态和算符使用 `numpy.complex128`。

### Beam splitter

`R` 是矩阵对角振幅对应的概率反射率，transmissivity 为 `1-R`：

\[
B(R)=\begin{pmatrix}
\sqrt R&i\sqrt{1-R}\\
i\sqrt{1-R}&\sqrt R
\end{pmatrix}.
\]

实现和测试验证 \(B^\dagger B=I\)。

### Phase shifter

相位以 radians 表示，只作用于 lower path：

\[
P(\phi)=\begin{pmatrix}1&0\\0&e^{i\phi}\end{pmatrix}.
\]

实现和测试验证 \(P^\dagger P=I\)。

### Operator order 与端口定义

算符从右向左作用于列向量，代码显式保留以下三步：

\[
|\psi_1\rangle=B(R_1)|\psi_0\rangle,
\quad |\psi_2\rangle=P(\phi)|\psi_1\rangle,
\quad |\psi_{\mathrm{out}}\rangle=B(R_2)|\psi_2\rangle.
\]

完整演化是

\[
|\psi_{\mathrm{out}}\rangle=B(R_2)P(\phi)B(R_1)|\psi_0\rangle.
\]

对于 `R1=R2=0.5`：

\[
P(D_0)=\sin^2(\phi/2),\qquad P(D_1)=\cos^2(\phi/2).
\]

因此默认 `phi=0` 时，`D0` 是 **dark port**，理论概率为 0；`D1` 是 **bright port**，理论概率为 1。`phi=pi` 时二者交换。代码、测试、结果图和页面严格采用这一约定。

## 软件结构

```text
src/quantum_counterfactuality/
├── core/            # 状态、算符和统一验证
├── experiments/     # 纯确定性 Mach–Zehnder 物理
├── simulation/      # RNG 注入和 Monte Carlo 统计
└── visualization/   # Matplotlib/Pygame，只消费预先计算的结果
```

核心接口是纯函数；状态演化、扫描和 Monte Carlo 返回 frozen dataclass。结果中的 NumPy arrays 和 mappings 也采用只读防御性副本，不存在可变的 interferometer 对象或通用量子线路框架。

详细设计见 [`docs/phase-1-mach-zehnder-design.md`](docs/phase-1-mach-zehnder-design.md)。

## 安装

需要 Python 3.11 或兼容版本。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[test]"
```

也可以使用直接依赖列表：

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install -e . --no-deps
```

## 运行测试

```bash
python3 -m pytest -q
```

测试覆盖路径基正交性、分束器/相位器幺正性、概率守恒、bright/dark ports、解析条纹、不可变结果、RNG 可复现性、统计一致性和非法输入。

Pygame 自动测试只要求 SDL dummy mode；`tests/conftest.py` 会在 pytest 中设置 headless driver。也可显式运行有限帧 smoke test：

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -c "from quantum_counterfactuality.visualization.pygame_app import run_pygame_app; raise SystemExit(run_pygame_app(max_frames=5))"
```

正常窗口模式属于本地人工 smoke test，不是 CI 的硬性自动验收条件：

```bash
python -m quantum_counterfactuality.visualization.pygame_app
```

## 生成 Phase 1 结果

```bash
python3 scripts/run_phase_1_analysis.py
```

脚本生成：

- `results/figures/mzi_phase_scan.png`；
- `results/figures/mzi_monte_carlo_convergence.png`；
- `results/data/mzi_monte_carlo_convergence.csv`。

收敛实验使用 `phi=pi/3`，此时理论值为 `P(D0)=0.25`、`P(D1)=0.75`，并以固定 seed 运行 10、100、1,000 和 10,000 个光子。

## 启动 Streamlit

```bash
streamlit run app.py
```

页面可调 `R1`、`R2`、`phi`、photon count 和 random seed，显示每一步复振幅及路径概率、理论/观测探测统计、比较柱状图和干涉条纹。

## 当前限制

这是一个理想的二维路径态数值模型及其教学/实验可视化，不是完整真实实验硬件模拟。目前假定：单光子输入、无损光学元件、完美相干、理想探测器和精确相位控制。它不包含 absorber、bomb object、interaction-free success、Quantum Zeno、探测器效率/暗计数、光学损耗、部分吸收、退相干、density matrix 或多光子源。Phase 2 仍未实现。

这些限制是明确的阶段边界，不是尚未连接的占位实现。
