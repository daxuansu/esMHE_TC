# TC GNSS/INS 项目 Handoff

> 快照日期：2026-07-21  
> 工作区：`C:\Master\MHE\TC_GNSS_INS`  
> 目标读者：继续维护紧耦合 EKF/MHE，并用分片线性神经网络替代 MHE 求解器的开发者

## 1. 文档目的

当前仓库已经完成 GPS+BDS 紧耦合前端、完整 INS 机械编排、误差状态 EKF、闭环滑窗 MHE、四数据集运行与评价链路。下一阶段不应重新搭建 GNSS/INS 系统，而应在保持现有物理模型、观测权重、闭环反馈和评价标准不变的前提下，用分片线性神经网络近似 MHE 的滑窗最优修正。

本文件回答四个问题：

1. 当前仓库真实运行的机制是什么。
2. 哪些文件是主线入口，哪些只是诊断或历史产物。
3. 当前基线还存在哪些限制，哪些结论不能过度解释。
4. 如何生成训练数据，并安全地将分片线性网络接入闭环系统。

## 2. 当前阶段结论

当前紧耦合主线已经具备以下能力：

- 从预处理结果读取 GPS+BDS 逐星伪距、卫星位置、SNR、仰角和 Doppler 速度产品。
- 使用与参考 C++ 机制对齐的仰角/SNR 伪距权重和残差自适应降权。
- 使用完整 NED 系 INS 机械编排在 GNSS 历元之间传播位置、速度、姿态和 IMU 偏置。
- 使用同一套 17 维误差状态传播模型生成 EKF 协方差传播量和 MHE 历元间状态转移矩阵。
- 运行误差状态紧耦合 EKF，并直接使用伪距和 Doppler 信息更新，而不是使用 GNSS 解算位置作为观测。
- 运行闭环滑窗 MHE，包含先验、动力学、Doppler、伪距四类残差。
- MHE 优化后反馈窗口节点，并把窗口末节点作为在线输出。
- 窗口超长时通过 Schur 补边缘化最老节点，并向下一窗口传递等效信息先验。
- 支持解析稀疏 Jacobian、SciPy `least_squares(method="trf")`、逐窗诊断、残差布局统计和运行时间统计。
- 支持 HK2019、HK2020、Tokyo Odaiba、Tokyo Shinjuku 四个数据集的统一运行、对比、绘图和参数扫描。

当前 MHE 仍是 17 维误差状态滑窗优化，不是最终计划中的全状态 MHE。分片线性网络第一阶段应以当前 MHE 为教师，避免同时改变状态定义、物理模型和求解器。

## 3. 仓库结构与主线文件

| 路径 | 作用 | 后续是否保留 |
|---|---|---|
| `config/tc_compare.yaml` | 四数据集统一 EKF/MHE 配置 | 保留，通用基线 |
| `config/experiments/tc_compare_*.yaml` | 每个数据集的独立最优/实验配置 | 保留，训练标签生成优先使用 |
| `config/tc_gins*.yaml` | 数据路径、时间范围、初始状态和 IMU 配置 | 保留 |
| `src/ins/mechanization.py` | INS 位置、速度、姿态机械编排 | 必须保留 |
| `src/tc_ekf/error_state.py` | 17 维误差状态、传播、反馈、EKF 更新 | 必须保留 |
| `src/gnss/measurement.py` | 读取逐星伪距和 Doppler 前端产品 | 必须保留 |
| `src/gnss/residual.py` | 伪距预测和钟差估计 | 必须保留 |
| `src/gnss/weighting.py` | EKF/MHE 共用伪距权重 | 必须保留 |
| `src/gnss/wls.py` | 首历元位置/钟差初始化和诊断 WLS | 必须保留 |
| `src/tc_mhe/frozen_residuals.py` | 当前 MHE 四类残差、Jacobian、Schur 补 | 必须保留；文件名是历史命名 |
| `scripts/run_tc_kf_stage3.py` | 当前紧耦合 EKF 主入口 | 必须保留 |
| `scripts/run_tc_mhe_closed_loop.py` | 当前闭环 MHE 主入口 | 必须保留；后续网络接入位置 |
| `scripts/run_tc_four_dataset_compare.py` | 数据集级运行、统计和绘图调度 | 必须保留 |
| `scripts/scan_tc_mhe_params.py` | MHE 参数扫描和评分 | 保留，用于教师基线冻结 |
| `scripts/check_tc_mhe_jacobian.py` | MHE Jacobian 一致性检查 | 保留，修改残差后必须运行 |
| `scripts/convert_cpp_tc_frontend.py` | C++ 等价前端格式转换 | 保留 |
| `scripts/generate_cpp_equivalent_frontends.py` | 批量生成四数据集前端产品 | 保留 |
| `scripts/diagnose_*.py`、`scripts/check_*.py` | 坐标、姿态、误差状态和伪距诊断 | 保留到神经网络闭环验证完成 |
| `outputs/` | 运行结果，不是训练输入的唯一可信来源 | 按配置读取，不要递归抓取全部 CSV |
| `TC_GNSS_INS/outputs/` | 历史运行形成的嵌套输出副本 | 不应作为新实验或训练数据源 |

`README.md` 中仍有“future TC-EKF/TC-MHE implementation target”等早期描述，已经落后于实际代码。本 handoff 以当前代码为准。

## 4. 数据组织

当前数据按数据集划分：

```text
data/
├── HK2019/
├── HK2020/
└── Tokyo/
    ├── Odaiba/
    └── Shinjuku/
```

每个数据集需要以下逻辑输入：

| 输入 | 主要内容 | 用途 |
|---|---|---|
| IMU 文件 | 时间、三轴加速度、三轴角速度 | 机械编排和误差传播 |
| `reference.csv` | 真值位置、速度、姿态 | 只用于评价和可控的初始姿态实验 |
| `cpp_frontend/gnss_raw.csv` | 逐星伪距、卫星位置/速度、SNR、仰角、前端 WLS 位置 | 伪距因子和初始化 |
| `cpp_frontend/doppler_velocity.csv` | ECEF Doppler 速度、协方差、残差量级、使用卫星数 | EKF Doppler 更新和 MHE 历元间因子 |
| IMU 参数 YAML | `gyr_n`、`gyr_w`、`acc_n`、`acc_w` | IMU 白噪声和偏置随机游走 |

前端伪距字段采用已经改正的观测量：

$$
P_i^{\mathrm{corr}}
=
P_i^{\mathrm{raw}}
+c\,\delta t_i^{s}
-I_i
-T_i
+b_i^{\mathrm{code}}.
$$

卫星坐标已经由前端计算并写入 CSV。后端预测模型因此使用：

$$
\hat P_i
=
\left\|\mathbf p_r^e-\mathbf p_i^e\right\|
+b_{\mathrm{sys}(i)}.
$$

这里的接收机钟差以米为单位；GPS 和 BDS 分别使用 $b_G$、$b_C$。

前端当前遵守以下规则：

- 仰角小于 $0^\circ$ 的观测直接删除，因为它不满足物理视线条件。
- 低仰角但仍大于等于 $0^\circ$ 的观测保留，由仰角/SNR 权重和残差自适应机制降权。
- 不应把负仰角强行截成 $0^\circ$ 后继续使用。
- `receiver_x_m/y_m/z_m` 是前端 WLS 结果，只用于初始化，不作为后端伪距因子的“位置观测”。

## 5. 坐标、单位和符号约定

| 量 | 坐标系/单位 |
|---|---|
| 名义位置 | BLH，纬度/经度为 rad，高度为 m |
| 局部位置误差 | NED，m |
| 名义速度 | NED，m/s |
| 姿态 | body 到 NED 的 $\mathbf C_b^n$ |
| 小姿态误差 | NED 小角度，rad |
| 陀螺零偏 | body，rad/s |
| 加速度计零偏 | body，m/s² |
| 卫星位置和 Doppler 速度 | ECEF，m 和 m/s |
| GPS/BDS 接收机钟差 | m |
| 参考姿态输入 | roll/pitch/heading，deg |

局部位置修正通过 `Earth.local2global` 施加到名义 BLH，而不是把 NED 米误差直接加到纬经度。

当前姿态误差反馈为：

$$
\mathbf C_{b,\mathrm{new}}^n
=
\left(\mathbf I-[\delta\boldsymbol\theta^n]_\times\right)
\mathbf C_{b,\mathrm{nom}}^n,
$$

随后通过 SVD 投影回正交旋转矩阵。

杆臂当前固定为：

$$
\mathbf l_b=\mathbf 0.
$$

这是当前数据链路的明确假设，不是待网络学习的参数。

## 6. 当前初始化机制

位置和钟差优先从首个有效 GNSS 历元获得：

- 如果前端 CSV 有有效 `receiver_x_m/y_m/z_m`，固定该位置并从逐星伪距分别估计 GPS/BDS 钟差。
- 如果前端位置不可用，退化为 Python 双系统迭代 WLS。
- 首历元位置协方差优先使用 WLS 正规方程给出的协方差。

速度优先使用首个有效 Doppler 历元，不再使用若干秒速度平均值，避免初始动态变化时引入偏差。

当前各数据集配置通常使用 `reference_initial` 初始化姿态。它适合现阶段隔离后端机制和复现实验，但属于真值辅助初始化。面向可部署神经网络时，必须单独评估可获得的静基座调平、运动航向或外部姿态初始化，不能把后续真值轨迹作为网络输入。

MHE 在每个 GNSS 新历元到来时，以当前传播位置固定，使用该历元逐星伪距中位数重新估计 $b_G$ 和 $b_C$。当前代码中钟漂字段为兼容输出而保留，但钟漂不属于 17 维优化变量，并在每个 GNSS 历元重置为零。

## 7. 当前 17 维误差状态

EKF 和当前 MHE 共用：

$$
\delta\mathbf x_k
=
\begin{bmatrix}
\delta\mathbf p_k^n &
\delta\mathbf v_k^n &
\delta\boldsymbol\theta_k^n &
\delta\mathbf b_{g,k}^b &
\delta\mathbf b_{a,k}^b &
\delta b_{G,k} &
\delta b_{C,k}
\end{bmatrix}^{\mathsf T}
\in\mathbb R^{17}.
$$

索引定义：

| 索引 | 变量 |
|---|---|
| `0:3` | NED 位置误差 |
| `3:6` | NED 速度误差 |
| `6:9` | NED 小姿态误差 |
| `9:12` | body 陀螺零偏误差 |
| `12:15` | body 加速度计零偏误差 |
| `15` | GPS 接收机钟差误差 |
| `16` | BDS 接收机钟差误差 |

不要把历史代码中的钟漂字段误认为当前优化状态；`ERR_STATE_SIZE` 的真实值是 17。

## 8. INS 与误差状态传播

GNSS 节点之间，每个 IMU 小步执行：

$$
\mathbf x_{k+1}^{\mathrm{nom}}
=
f_{\mathrm{INS}}
\left(
\mathbf x_k^{\mathrm{nom}},
\mathbf u_k-\hat{\mathbf b}_k
\right).
$$

机械编排包含地球自转、运输角速度、重力、科里奥利项和姿态更新。误差状态采用：

$$
\delta\mathbf x_{k+1}
=
\boldsymbol\Phi_k\delta\mathbf x_k
+\mathbf G_k\mathbf w_k,
$$

$$
\mathbf P_{k+1}
=
\boldsymbol\Phi_k\mathbf P_k\boldsymbol\Phi_k^{\mathsf T}
+\mathbf Q_{d,k}.
$$

两个 GNSS 历元之间累计：

$$
\boldsymbol\Phi_{\mathrm{acc}}
=
\boldsymbol\Phi_m\cdots\boldsymbol\Phi_2\boldsymbol\Phi_1,
$$

$$
\mathbf Q_{\mathrm{acc},j}
=
\boldsymbol\Phi_j\mathbf Q_{\mathrm{acc},j-1}
\boldsymbol\Phi_j^{\mathsf T}
+\mathbf Q_{d,j}.
$$

当前 MHE edge 同时保存 `phi` 和 `q`。需要特别注意：现行 MHE 动力学残差使用累计 $\boldsymbol\Phi_{\mathrm{acc}}$，但权重采用配置中的 C++ 对齐固定标准差；保存的 $\mathbf Q_{\mathrm{acc}}$ 当前没有用于 `_dynamics_weight`。训练数据应保留它，因为后续可以作为网络不确定性输入或用于协方差消融。

## 9. 当前 EKF 机制

EKF 每个 IMU 小步传播名义 INS 状态和 17 维协方差。GNSS 历元到来时先做伪距更新，再做 Doppler 速度更新。

伪距创新采用：

$$
\nu_i
=
P_i^{\mathrm{corr}}
-\left(
\left\|\mathbf p_r^e-\mathbf p_i^e\right\|
+b_{\mathrm{sys}(i)}
\right).
$$

线性更新为：

$$
\mathbf S
=
\mathbf H\mathbf P^-\mathbf H^{\mathsf T}
+\mathbf R,
$$

$$
\mathbf K
=
\mathbf P^-\mathbf H^{\mathsf T}\mathbf S^{-1},
$$

$$
\delta\hat{\mathbf x}
=
\mathbf K\boldsymbol\nu.
$$

随后将误差状态反馈到名义位置、速度、姿态、IMU 偏置和双系统钟差。

Tokyo Shinjuku 的消融实验已经确认，EKF 发散/明显劣化的主因是 Doppler 速度更新过强，而不是初始速度方差。该数据集将 `doppler_cov_scale` 从 25 放宽到 2500 后，水平 RMSE 从约 50.0 m 降至约 10.9 m。该覆盖只应作用于 Tokyo Shinjuku EKF。

## 10. 当前闭环 MHE 机制

### 10.1 在线循环

当前主循环为：

```text
INS 传播
-> 到达 GNSS 历元
-> 当前历元重新估计 GPS/BDS 钟差初值
-> 添加 GNSS 节点和累计动力学 edge
-> 求解增长/滑动窗口
-> 修正窗口节点
-> 反馈窗口末节点到在线 INS 状态
-> 窗口超长时边缘化最老节点
-> 输出窗口末节点
```

窗口长度由配置指定。当前通用配置为 10；数据集参数扫描后，HK2020 使用过 15。

### 10.2 优化变量

窗口内变量为：

$$
\delta\mathbf X
=
\begin{bmatrix}
\delta\mathbf x_0^{\mathsf T} &
\delta\mathbf x_1^{\mathsf T} &
\cdots &
\delta\mathbf x_{N-1}^{\mathsf T}
\end{bmatrix}^{\mathsf T}.
$$

默认初值是零误差；存在 Schur 先验参考点时，使用其参考修正初始化对应前缀变量。

### 10.3 总目标函数

当前残差排列严格为：

```text
prior -> dynamics -> doppler -> pseudorange
```

目标函数为：

$$
\min_{\delta\mathbf X}
\frac12
\left(
\left\|\mathbf r_{\mathrm{prior}}\right\|^2
+\left\|\mathbf r_{\mathrm{dyn}}\right\|^2
+\left\|\mathbf r_{\mathrm{dop}}\right\|^2
+\left\|\mathbf r_{\mathrm{pr}}\right\|^2
\right).
$$

当前 `loss=linear`，伪距鲁棒核也默认关闭。伪距的残差自适应方差仍然启用，它与通用鲁棒核不是同一机制。

### 10.4 先验残差

窗口首次建立时，第一节点由其协方差锚定：

$$
\mathbf r_{\mathrm{prior},0}
=
\mathbf P_0^{-1/2}\delta\mathbf x_0.
$$

滑窗运行后，Schur 补得到：

$$
\mathbf H
=
\mathbf J^{\mathsf T}\mathbf J,
\qquad
\mathbf g
=
\mathbf J^{\mathsf T}\mathbf r.
$$

将最老节点记为 $m$，剩余变量记为 $r$：

$$
\mathbf H_{\mathrm{prior}}
=
\mathbf H_{rr}
-\mathbf H_{rm}\mathbf H_{mm}^{-1}\mathbf H_{mr},
$$

$$
\mathbf g_{\mathrm{prior}}
=
\mathbf g_r
-\mathbf H_{rm}\mathbf H_{mm}^{-1}\mathbf g_m.
$$

再把信息形式转换为参考点形式：

$$
\mathbf r_{\mathrm{prior}}
=
\mathbf L
\left(
\delta\mathbf X_r-\delta\mathbf X_{\mathrm{ref}}
\right),
\qquad
\mathbf L^{\mathsf T}\mathbf L
=
\mathbf H_{\mathrm{prior}}.
$$

### 10.5 动力学残差

每条相邻 GNSS 节点 edge 使用：

$$
\mathbf r_{\mathrm{dyn},k}
=
\mathbf W_{\mathrm{dyn},k}
\left(
\delta\mathbf x_{k+1}
-\boldsymbol\Phi_{k}\delta\mathbf x_k
\right).
$$

当前权重是对角固定标准差：

$$
\mathbf W_{\mathrm{dyn},k}
=
\operatorname{diag}
\left(
\boldsymbol\sigma_{\mathrm{dyn},k}^{-1}
\right).
$$

位置、速度、姿态标准差直接来自 MHE 配置；IMU 偏置和钟差随机游走标准差按 $\sqrt{\Delta t}$ 缩放。

### 10.6 Doppler 残差

当前 MHE 基线使用相邻位置差分，不直接约束节点速度：

$$
\mathbf r_{\mathrm{dop},k}
=
\frac{1}{\sigma_{v,k}}
\left[
\frac{
\mathbf p_{k+1}^{e}
-\mathbf p_k^{e}
}{\Delta t_k}
-\mathbf v_{\mathrm{dop},k+1}^{e}
\right].
$$

只有 Doppler 使用卫星数不少于 4 且速度有限时才添加因子。当前 MHE 已删除 Doppler residual norm 门限。标准差为配置值和前端历元标准差的较大者：

$$
\sigma_{v,k}
=
\max
\left(
\sigma_{v,\mathrm{config}},
\sigma_{v,\mathrm{epoch}}
\right).
$$

MHE 参数 `mhe_doppler_cov_scale` 当前不参与该 C++ 对齐标量权重计算。

### 10.7 伪距残差与权重

MHE 内部采用预测减观测：

$$
r_{\mathrm{pr},i}
=
\hat P_i-P_i^{\mathrm{corr}}.
$$

符号与 EKF 创新相反，但平方代价和一致线性化下的最优点等价。

基础权重由仰角和 SNR 决定。令：

$$
w_i
=
\frac{
\sin^2 E_i
}{
10^{-(S_i-T)/s}
\left[
\left(
\frac{A}{10^{-(F-T)/s}}-1
\right)
\frac{S_i-T}{F-T}
+1
\right]
}.
$$

启用 `pr_use_paper_covariance` 时：

$$
\sigma_{i,0}
=
\sqrt{
\frac{\alpha_{\mathrm{pr}}}{w_i}
}.
$$

残差自适应机制为：

$$
u_i
=
\frac{|r_{\mathrm{pr},i}|}{\sigma_{i,0}}.
$$

当 $u_i\le\tau$ 时：

$$
\sigma_i=\sigma_{i,0}.
$$

当 $u_i>\tau$ 时：

$$
\sigma_i
=
\sigma_{i,0}
\sqrt{\frac{u_i}{\tau}}.
$$

最终白化残差为：

$$
\tilde r_{\mathrm{pr},i}
=
\frac{r_{\mathrm{pr},i}}{\sigma_i}.
$$

EKF 和 MHE 调用同一个 `src/gnss/weighting.py`，因此伪距权重模型已经统一。

### 10.8 求解与反馈

求解器为 SciPy trust-region reflective least squares：

```text
scipy.optimize.least_squares(method="trf")
```

当前默认：

- `max_nfev=20`
- `xtol=ftol=gtol=1e-6`
- `use_analytic_jac=true`
- `use_jac_sparsity=true`
- `loss=linear`

求解成功后，窗口内每个节点都被修正；在线 INS 状态只接收窗口末节点。窗口失败时记录失败，按配置可清空信息先验，防止无效先验继续传播。

## 11. 当前数据集配置

| 数据集 | 基础配置 | 当前 MHE 代表配置 |
|---|---|---|
| HK2019 | `config/tc_gins.yaml` | $N=10$，$\sigma_p=0.5$ m，$\sigma_v=0.3$ m/s，$\sigma_{dop}=1.0$ m/s |
| HK2020 | `config/tc_gins_rosbag_2020_03_14_16_45_35.yaml` | $N=15$，$\sigma_p=0.1$ m，$\sigma_v=0.3$ m/s，$\sigma_{dop}=0.2$ m/s |
| Tokyo Odaiba | `config/tc_gins_tokyo_odaiba.yaml` | $N=10$，$\sigma_p=0.1$ m，$\sigma_v=0.05$ m/s，$\sigma_{dop}=0.2$ m/s |
| Tokyo Shinjuku | `config/tc_gins_tokyo_shinjuku.yaml` | $N=10$，$\sigma_p=0.1$ m，$\sigma_v=0.05$ m/s，$\sigma_{dop}=1.0$ m/s |

这些是参数扫描得到的当前代表值，不是传感器标定意义上的唯一真实噪声。训练标签必须记录使用的配置，避免把不同教师目标混在同一个无标识数据集中。

## 12. 当前评价和输出

MHE 单次运行输出：

| 文件 | 内容 |
|---|---|
| `tc_mhe_closed_loop_nav.csv` | 每个成功 GNSS 历元的末节点状态和真值误差 |
| `tc_mhe_closed_loop_diagnostics.csv` | 逐窗 cost、迭代次数、状态、末节点修正量、钟差跳变和计时 |
| `tc_mhe_residual_layout.csv` | 四类残差维数和 cost |
| `tc_mhe_closed_loop_summary.txt` | 总结、配置、RMSE、成功/失败窗口数和输出路径 |

EKF 单次运行输出：

| 文件 | 内容 |
|---|---|
| `nav_tc_kf_stage3.csv` | INS/EKF 状态、误差、钟差和观测统计 |
| `tc_kf_stage3_summary.txt` | 初始化、更新次数和综合指标 |

统一对比输出：

| 文件 | 内容 |
|---|---|
| `<dataset>/result_compare.csv` | 每行一个指标，EKF/MHE 两列 |
| `<dataset>/runtime_compare.csv` | EKF/MHE 总运行时间和 MHE 窗口统计 |
| `result_compare_all.csv` | 本次命令包含的所有数据集合并结果 |
| `runtime_compare_all.csv` | 本次命令包含的所有数据集运行时间 |
| `<dataset>/plot/` | 位置、速度、姿态误差和水平轨迹图 |

评价指标包含：

- N/E/D 位置 RMSE 和 mean absolute error。
- 水平位置 RMSE 和水平误差均值。
- 3D 位置 RMSE 和 3D 误差均值。
- N/E/D、水平、3D 速度对应指标。
- roll/pitch/yaw 和 3D 姿态对应指标。
- MHE 成功窗口数、失败窗口数和总运行时间。

最新 `outputs/tc_ekf_mhe_compare_cpp_frontend/result_compare_all.csv` 只包含 Tokyo Shinjuku，因为最后一次单数据集运行覆盖了聚合 CSV。该文件显示 MHE 水平位置 RMSE 约 8.42 m，EKF 约 10.89 m；MHE 位置更好，但 roll/pitch 指标更差。对应运行时间约为 EKF 220 s、MHE 4544 s，说明用网络替代迭代求解器具有明确的计算动机。

不要把这个单数据集聚合文件当成四数据集最终报告。四数据集结论必须由同一次四数据集命令重新生成。

## 13. 参数扫描机制

当前扫描参数：

- `window_size`
- `max_nfev`
- `mhe_motion_position_std_m`
- `mhe_motion_velocity_std_mps`
- `doppler_between_sigma_mps`

主评分使用 MHE/EKF 指标比值：

$$
S_{\mathrm{main}}
=
0.45R_{p_H}
+0.20R_{p_{3D}}
+0.20R_{v_H}
+0.10R_{v_{3D}}
+0.05P_{\mathrm{fail}}.
$$

这里 $R$ 小于 1 表示 MHE 优于 EKF。失败惩罚同时考虑失败窗口率和 EKF/MHE 有效样本数差异。

后续网络评价不能只比较离线标签 MSE，也必须沿用上述导航指标和失败惩罚进行闭环评价。

## 14. 已确认的重要问题与边界

### 14.1 已确认

- Tokyo Shinjuku EKF 的主要问题是 Doppler 更新过强；放松初始速度先验不能解决。
- 负仰角观测必须删除；保留低正仰角观测并软降权更接近当前前端目标。
- MHE 使用每历元钟差重新初始化后，钟差大跳变不再通过持续性状态强行传给位置。
- MHE Doppler 采用相邻位置差分后，机制更接近参考实现。
- 解析 Jacobian 和稀疏矩阵已经显著减少单窗重复计算，但 Python MHE 仍远慢于 EKF。
- 单次窗口代价下降很小不一定是错误，因为零误差初值对应已经由 INS 传播得到的名义轨迹；判断必须结合闭环导航误差、残差构成和失败率。

### 14.2 仍需谨慎

- 当前 MHE 是误差状态形式，不是最终全状态 MHE。
- 动力学 edge 保存 $\mathbf Q_{\mathrm{acc}}$，但当前固定权重未使用它。
- 当前姿态常由参考初值提供，部署结论需要可实现初始化实验。
- 杆臂设为零；若新数据集提供可靠外参，需要统一加入机械编排和 GNSS 残差，不能只改一侧。
- MHE 失败时可清空先验，这是稳定性保护，不等价于正常边缘化。
- `requirements.txt` 是 Conda 显式环境格式，不是标准 `pip requirements.txt`。
- 当前 Git 状态中主目录文件仍显示为未跟踪；继续大改前应创建一次明确基线提交。
- 根目录存在嵌套的历史输出目录，训练导出器必须使用显式路径白名单。
- 四个单数据集实验配置共用同一个 `output_dir` 时，后运行的单数据集会覆盖根级 aggregate CSV，但不会等价地合并旧实验。

## 15. 分片线性神经网络替代 MHE 的推荐定义

### 15.1 不要直接回归绝对轨迹

推荐网络学习当前 MHE 的误差修正映射：

$$
\mathcal F_\theta:
\mathcal I_{0:N-1}
\longmapsto
\delta\hat{\mathbf X}^{\star}.
$$

其中 $\mathcal I_{0:N-1}$ 是当前和过去窗口内的先验、INS、GNSS、Doppler 和权重信息，目标是教师 MHE 的最优误差状态：

$$
\delta\mathbf X^{\star}
=
\arg\min_{\delta\mathbf X}
\left\|\mathbf r(\delta\mathbf X)\right\|^2.
$$

直接回归经纬度会破坏局部坐标、姿态流形、钟差尺度和闭环误差反馈。网络输出 17 维局部修正后，可直接复用现有 `_apply_error_to_node`、合法性检查、末节点反馈和导航输出。

### 15.2 为什么适合分片线性网络

由 ReLU 和仿射层构成的网络在输入空间每个激活区域内满足：

$$
\mathcal F_\theta(\mathbf z)
=
\mathbf A_j\mathbf z+\mathbf b_j,
\qquad
\mathbf z\in\mathcal R_j.
$$

MHE 每次 Gauss-Newton/信赖域迭代本质上也在局部线性化后求解：

$$
\left(
\mathbf J^{\mathsf T}\mathbf J+\lambda\mathbf I
\right)
\Delta\mathbf X
=
-\mathbf J^{\mathsf T}\mathbf r.
$$

不同卫星组合、残差自适应权重和信赖域状态会形成不同局部求解区域，因此分片仿射映射具有明确的机理对应关系。

### 15.3 第一阶段推荐输出

最终替代 MHE 时，推荐输出完整窗口修正：

$$
\delta\hat{\mathbf X}
\in
\mathbb R^{N\times17}.
$$

只输出末节点 $\delta\hat{\mathbf x}_{N-1}$ 虽然更简单，但无法一致地修正历史节点，也无法用预测解构造下一窗口的 Schur 先验。可以把末节点模型作为快速可行性实验，但不能称为完整 MHE 替代。

当窗口尚未达到固定长度时，可采用节点 padding 和 `node_mask`。不建议为每个窗口长度训练完全独立的网络。

## 16. 推荐的固定维输入表示

逐星数量随历元变化，直接展平原始卫星观测会造成输入维度不固定。推荐优先导出因子在线性化点的充分统计量。

对每类因子 $f$：

$$
\mathbf H_f
=
\mathbf J_f^{\mathsf T}\mathbf J_f,
\qquad
\mathbf g_f
=
\mathbf J_f^{\mathsf T}\mathbf r_f.
$$

固定窗口 $N$ 下，建议训练样本至少包含：

| 字段 | 建议形状 | 说明 |
|---|---:|---|
| `nominal_state` | `[N, 17]` 或扩展物理状态 | 每节点名义 PVA、偏置、钟差的局部表示 |
| `initial_dx` | `[N, 17]` | 当前求解初值，不能假定永久为零 |
| `node_mask` | `[N]` | 增长窗口/padding 有效标记 |
| `prior_H` | `[17N, 17N]` | padding 后的先验信息矩阵 |
| `prior_g` | `[17N]` | 先验信息向量 |
| `prior_x_ref` | `[17N]` | Schur 先验参考点 |
| `edge_phi` | `[N-1, 17, 17]` | GNSS 节点间累计状态转移 |
| `edge_q_acc` | `[N-1, 17, 17]` | 当前未用于权重，但应保留 |
| `edge_dt` | `[N-1]` | GNSS 节点间时间 |
| `edge_imu_steps` | `[N-1]` | 每条 edge 的 IMU 小步数 |
| `factor_H_prior` | `[17N, 17N]` | 初值处先验正规矩阵贡献 |
| `factor_g_prior` | `[17N]` | 初值处先验梯度贡献 |
| `factor_H_dyn` | `[17N, 17N]` | 动力学贡献 |
| `factor_g_dyn` | `[17N]` | 动力学梯度贡献 |
| `factor_H_dop` | `[17N, 17N]` | Doppler 贡献 |
| `factor_g_dop` | `[17N]` | Doppler 梯度贡献 |
| `factor_H_pr` | `[17N, 17N]` | 伪距贡献 |
| `factor_g_pr` | `[17N]` | 伪距梯度贡献 |
| `factor_count` | `[4]` | prior/dynamics/doppler/pseudorange 维数 |
| `factor_cost_before` | `[4]` | 优化前四类 cost |
| `sat_count` | `[N]` | 每节点有效伪距卫星数 |
| `gps_count`、`bds_count` | `[N]` | 双系统几何信息 |
| `elevation_stats` | `[N, K]` | 最小值、均值、中位数、最大值 |
| `snr_stats` | `[N, K]` | SNR 统计 |
| `sigma_stats` | `[N, K]` | 基础/自适应伪距 sigma 统计 |
| `doppler_quality` | `[N, K]` | 使用卫星数、历元 sigma、前端残差量级 |
| `teacher_dx` | `[N, 17]` | 教师 MHE 最优修正标签 |
| `teacher_cost_after` | `[4]` | 教师解四类 cost |
| `teacher_status` | scalar | 成功、失败、nfev 和终止状态 |

如果磁盘和模型尺寸受限，可先只保存按节点/edge 的块对角和相邻交叉块，而不是完整 $17N\times17N$ 矩阵。

保留原始逐星输入可作为后续消融，但需要固定 `max_satellites`、按系统/卫星排序、padding，并同时保存 `sat_mask`。逐星最小字段为 LOS、残差、仰角、SNR、基础 sigma、自适应 sigma、系统 one-hot 和卫星相对位置。

## 17. 状态归一化

状态量尺度跨越很大，尤其是姿态、IMU 偏置和百公里级钟差。不能直接把原始 17 维量送入网络。

定义块对角尺度矩阵：

$$
\mathbf S_x
=
\operatorname{diag}
\left(
s_p\mathbf 1_3,
s_v\mathbf 1_3,
s_\theta\mathbf 1_3,
s_{b_g}\mathbf 1_3,
s_{b_a}\mathbf 1_3,
s_{clk}\mathbf 1_2
\right).
$$

对完整窗口使用：

$$
\mathbf S_X
=
\mathbf I_N\otimes\mathbf S_x.
$$

网络标签使用：

$$
\mathbf z^{\star}
=
\mathbf S_X^{-1}\delta\mathbf X^{\star}.
$$

正规方程应同步变换：

$$
\mathbf H_z
=
\mathbf S_X^{\mathsf T}\mathbf H_x\mathbf S_X,
\qquad
\mathbf g_z
=
\mathbf S_X^{\mathsf T}\mathbf g_x.
$$

归一化统计只能从训练集合计算，并固化到模型元数据；不能分别用测试数据重新估计均值和方差。

## 18. 推荐网络结构

为了保持严格分片线性，推荐使用以下算子：

- 固定仿射标准化。
- Linear 或 1D convolution。
- ReLU 或 leaky ReLU。
- 加法残差连接。
- max pooling 或固定 mask。

不建议在严格分片线性版本中使用 sigmoid、tanh、softmax attention、输入相关除法或 LayerNorm，因为这些操作会使映射不再是分片仿射。

推荐结构：

```text
每节点 GNSS/状态块 -> 共享 Linear-ReLU 编码器
每 edge Phi/Q/Doppler 块 -> 共享 Linear-ReLU 编码器
先验块 -> Linear-ReLU 编码器
按时间拼接 -> 1D Conv/ReLU 或展平 MLP
-> 输出 [N, 17] 归一化修正
```

首个基线可以是固定窗口 $N=10$ 的残差 MLP。完成跨数据集闭环验证后，再扩展到 $N=15$ 或带 mask 的统一模型。

## 19. 损失函数

基础教师监督损失：

$$
\mathcal L_{\mathrm{state}}
=
\sum_{k=0}^{N-1}
\left\|
\mathbf W_x
\left(
\delta\hat{\mathbf x}_k
-\delta\mathbf x_k^{\star}
\right)
\right\|_2^2.
$$

窗口末节点承担在线反馈，应提高权重：

$$
\mathcal L_{\mathrm{terminal}}
=
\left\|
\mathbf W_T
\left(
\delta\hat{\mathbf x}_{N-1}
-\delta\mathbf x_{N-1}^{\star}
\right)
\right\|_2^2.
$$

可加入线性化物理一致性损失：

$$
\mathcal L_{\mathrm{lin-res}}
=
\left\|
\mathbf r_0
+\mathbf J_0\delta\hat{\mathbf X}
\right\|_2^2.
$$

总损失建议为：

$$
\mathcal L
=
\lambda_s\mathcal L_{\mathrm{state}}
+\lambda_T\mathcal L_{\mathrm{terminal}}
+\lambda_r\mathcal L_{\mathrm{lin-res}}
+\lambda_b\mathcal L_{\mathrm{bound}}.
$$

训练早期先使用教师状态损失；闭环稳定后再加入残差一致性和边界惩罚。不要只优化位置，因为姿态和 IMU 偏置误差会通过下一段 INS 传播重新影响位置。

## 20. 教师数据导出需要新增的能力

当前输出只保存末节点修正范数，没有保存每个窗口的完整 `sol.x`、初始 Jacobian、四类正规方程和完整先验。因此还不能直接训练完整替代网络。

下一步建议新增：

```text
scripts/export_mhe_training_windows.py
```

或者在 `run_tc_mhe_closed_loop.py` 增加显式 `--export-training-windows`，默认关闭。

导出位置应在 `_solve_window` 成功、反馈之前。每个样本必须同时保存：

- 求解前输入和线性化量。
- 教师 `sol.x`。
- 求解前/后四类 residual 和 cost。
- Schur 前的 Jacobian/正规方程或可重建数据。
- 当前数据集、配置哈希、窗口结束时间、全局 GNSS 节点索引。
- `success`、`status`、`nfev`、`message`。

不建议每个窗口生成一个独立小文件。推荐每 512 或 1024 个窗口写一个压缩 `.npz` shard，并在同目录保存 `manifest.csv`。失败窗口应单独记录，但不能作为正常教师标签混入训练集。

## 21. 网络接入方案

### Stage A：离线代理验证

保持当前 MHE 运行不变，导出训练窗口。网络只做离线预测，不参与反馈。

通过条件：

- 归一化状态修正误差稳定。
- 网络预测代价不高于零修正代价的比例达到预设阈值。
- 末节点位置、速度、姿态、偏置和钟差均无系统性偏差。

### Stage B：混合闭环

网络输出作为 `least_squares` 的初值，保留少量迭代用于校正。这一步用于检查网络误差是否会在闭环中累积。

通过条件：

- 相比零初值显著减少 `nfev` 和总运行时间。
- 四数据集导航指标不劣于教师 MHE 的可接受范围。
- 失败窗口率不增加。

### Stage C：网络替代求解器

网络直接输出完整窗口修正。使用预测解重新计算解析 residual/Jacobian，并继续使用现有 Schur 边缘化和末节点反馈。

关键点：即使删除迭代优化，也应保留一次物理 residual/Jacobian 计算，用于验收预测、形成下一窗口先验和输出诊断。

### Stage D：纯网络或全状态扩展

只有 Stage C 在四数据集闭环稳定后，才考虑取消解析 Jacobian、改成全状态标签或重构边缘化。不要同时改变状态定义和代理求解器，否则无法归因性能变化。

## 22. 在线安全与回退

网络输出进入闭环前必须满足：

$$
\operatorname{isfinite}
\left(
\delta\hat{\mathbf X}
\right)=\mathrm{true}.
$$

并检查：

$$
C\left(\delta\hat{\mathbf X}\right)
\le
\gamma C(\mathbf 0),
$$

其中 $\gamma$ 初期建议不大于 1。还需要限制位置、速度、姿态、IMU 偏置和钟差修正幅度，并复用当前 `_is_valid_feedback_node`。

推荐回退顺序：

```text
网络预测通过验收 -> 使用网络解
网络预测未通过 -> 以网络解为初值做少量 MHE 迭代
仍失败 -> 保留 INS/EKF 状态并重置无效 MHE 先验
```

安全门限只能作为保护，不能通过大量拒绝困难样本制造虚假的平均精度提升。报告中必须同时给出回退率和失败率。

## 23. 数据划分与防止泄漏

GNSS/INS 时间序列高度相关，不能随机打散相邻窗口后再划分训练和测试。

推荐两级评价：

1. 每个数据集按连续时间块划分 train/validation/test，窗口不能跨分割边界。
2. 做 leave-one-dataset-out，使用三个数据集训练，第四个数据集只测试。

严格禁止以下信息进入网络输入：

- 当前或未来真值位置、速度、姿态。
- 当前窗口结束之后的 GNSS/IMU 数据。
- 教师 MHE 求解后的 residual、cost 或状态作为输入。
- 用测试集重新计算的归一化统计。

当前 `reference_initial` 只允许提供序列第一个姿态初值，必须在实验说明中单独标记。

## 24. 神经网络评价矩阵

至少比较：

| 方法 | 作用 |
|---|---|
| EKF | 实时递推基线 |
| 当前 MHE | 教师和精度基线 |
| 网络离线代理 | 检查单窗拟合能力 |
| 网络闭环 | 真实替代效果 |
| 网络初值 + 少量 MHE | 精度/速度折中基线 |

每个方法都要报告：

- N/E/D、水平、3D 位置 RMSE 和均值。
- N/E/D、水平、3D 速度 RMSE 和均值。
- roll/pitch/yaw 和 3D 姿态 RMSE 和均值。
- 总运行时间、每 GNSS 历元平均时间、P95/P99 延迟。
- MHE/网络失败率、回退率和有效样本数。
- 四类残差优化前后 cost。
- 网络输出与教师修正的各状态块误差。
- 每个数据集单独结果和跨数据集平均结果。

只看单窗标签 RMSE 不足以说明可以替代 MHE；最终结论必须来自完整序列闭环运行。

## 25. 推荐消融实验

| 消融 | 目的 |
|---|---|
| 末节点输出 vs 全窗口输出 | 判断历史节点和 Schur 先验的重要性 |
| 原始逐星输入 vs $H/g$ 充分统计量 | 判断输入表示是否损失非线性信息 |
| 不输入 $Q_{acc}$ vs 输入 $Q_{acc}$ | 判断传播不确定性是否提升泛化 |
| 不输入先验 vs 输入 Schur 先验 | 判断跨窗口记忆的重要性 |
| 无 Doppler vs 有 Doppler | 评估速度约束贡献 |
| 统一模型 vs 数据集专用模型 | 评估泛化和参数依赖 |
| 网络直出 vs 网络初值+少量迭代 | 评估速度和精度折中 |
| 仅状态监督 vs 状态+残差一致性 | 判断物理损失作用 |
| 教师成功窗训练 vs 加入困难/失败窗分类 | 判断安全门控能力 |

## 26. 可复现命令

四数据集通用配置：

```powershell
cd C:\Master\MHE\TC_GNSS_INS
python .\scripts\run_tc_four_dataset_compare.py --config .\config\tc_compare.yaml
```

单数据集代表配置：

```powershell
cd C:\Master\MHE\TC_GNSS_INS
python .\scripts\run_tc_four_dataset_compare.py --config .\config\experiments\tc_compare_hk2019.yaml
python .\scripts\run_tc_four_dataset_compare.py --config .\config\experiments\tc_compare_hk2020.yaml
python .\scripts\run_tc_four_dataset_compare.py --config .\config\experiments\tc_compare_tokyo_odaiba.yaml
python .\scripts\run_tc_four_dataset_compare.py --config .\config\experiments\tc_compare_tokyo_shinjuku.yaml
```

重新生成前端产品：

```powershell
cd C:\Master\MHE
python .\TC_GNSS_INS\scripts\generate_cpp_equivalent_frontends.py
```

MHE Jacobian 检查：

```powershell
cd C:\Master\MHE\TC_GNSS_INS
python .\scripts\check_tc_mhe_jacobian.py
```

Tokyo Shinjuku EKF Doppler 消融：

```powershell
cd C:\Master\MHE\TC_GNSS_INS
python .\scripts\run_tokyo_shinjuku_ekf_ablation.py --out-dir .\outputs\tokyo_shinjuku_ekf_ablation_full
```

## 27. 下一阶段建议顺序

1. 提交当前仓库基线，记录四个数据集配置和前端文件哈希。
2. 用一次统一命令重新生成四数据集 EKF/MHE 最终基线，避免 aggregate CSV 被单数据集运行覆盖。
3. 在 `_solve_window` 内增加只读训练样本导出，不改变现有求解和反馈。
4. 导出少量窗口，验证可以从保存字段重建优化前 residual、Jacobian、cost 和教师 `sol.x`。
5. 冻结状态尺度矩阵和训练/验证/测试时间段。
6. 训练固定 $N=10$ 的全窗口 ReLU MLP 基线。
7. 做离线教师模仿和四类 cost 验证。
8. 将网络作为 MHE 初值运行完整序列闭环。
9. 加入预测验收、少量迭代回退和回退率统计。
10. 完成纯网络闭环后，再评估全状态 MHE/全状态网络扩展。

## 28. 交接时最重要的三条原则

1. 网络替代的是滑窗求解器，不是 GNSS 前端、INS 机械编排或评价真值。
2. 网络应预测局部误差状态修正，并复用现有反馈和物理残差，而不是直接回归绝对经纬度轨迹。
3. 单窗拟合正确不等于闭环可用；所有最终结论必须在四数据集完整序列上与 EKF 和教师 MHE 同时比较。
