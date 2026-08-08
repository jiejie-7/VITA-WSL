# VITA 当前实验计划

**更新时间**：2026-07-29
**项目路径**：`/home/jiejie/VITA`
**当前主场景**：SMAC `MMM2`
**当前论文方向**：联合节点—链路攻击下的鲁棒显式通信

## 一、新线程首先需要知道的内容

本文件是当前方法、攻击协议、论文主张和实验决策规则的准确信息源；`EXPERIMENT_TRACKER.md` 是实时运行状态和结果的准确信息源。旧的观测噪声、critic 信息攻击、VIB consistency、PETR、CommFormer 调试和 MAGIC 调参均已退出当前主线，不应继续据此安排实验。

当前研究问题是：

> 在显式多智能体通信中，接收者如何区分“发送者长期被攻陷”和“某次通信链路瞬时受损”，进而抑制恶意信息，同时恢复可信发送者在传输中损坏的有用消息？

当前 VITA 方法由四部分组成：

```text
时序节点信誉
  + 接收者相关的边信任
  + 信任条件消息恢复
  + 接收者自适应软门控
```

当前主配置明确关闭：观测噪声、critic attack、stale、VIB/KL、VIB consistency、PETR、counterfactual utility、固定 top-k 和 dynamic top-k。

## 二、当前联合节点—链路攻击协议

所有主结果必须使用以下协议。2026-07-11 之前的旧 joint attack 结果只能作为历史开发结果，不能混入当前均值。

### 2.1 节点攻击

- 每个 episode 开始时，在智能体身份空间选择约 `20%` 的 sender 作为受攻击节点。
- 被选中的 sender 在整个 episode 内持续受攻击。
- 同一受攻击 sender 的所有出边共享相同 node 标签。
- 攻击施加在 sender 发出的 128 维通信表征上，相对扰动尺度为 `0.2`。
- 它模拟发送者通信模块或消息源被攻陷，不是原始 observation noise。

### 2.2 链路攻击

- 在有效有向通信边上独立采样链路攻击。
- `10%` 的有效边发生丢包。
- 在剩余可达边中，再有 `10%` 发生消息内容扰动，相对扰动尺度为 `0.2`。
- 当前 `stale=0`。
- 正常 sender 的链路可能受攻击；受攻击 sender 的出边也可能再次受到链路攻击。

### 2.3 公平性语义

- 攻击 mask 和 delta 由 runner 采样并写入 buffer。
- rollout 和 PPO update 复用同一份攻击，不允许优化时重新抽样。
- VITA 与 TarMAC 使用同一个 runner 侧攻击协议。
- VITA 攻击其 128 维 outgoing communication representation；TarMAC 攻击其 128 维 outgoing communication hidden state。这是在保留各自架构的前提下最接近的语义对齐。

### 2.4 固定攻击参数

```yaml
enable_node_attack: true
node_attack_budget: 0.2
node_attack_perturb_scale: 0.2

enable_edge_attack: true
edge_attack_drop_budget: 0.1
edge_attack_stale_budget: 0.0
edge_attack_perturb_budget: 0.1
edge_attack_perturb_scale: 0.2
edge_attack_relative_perturb: true
```

## 三、当前 VITA 方法

### 3.1 完整前向流程

```text
邻居上下文
  -> 128维通信表征
  -> 持续节点攻击
  -> 逐边丢包或内容扰动
  -> 时序节点信誉
  -> 初步边信任与最终边信任
  -> 信任条件消息恢复
  -> 接收者自适应软阈值
  -> Trust-biased attention 聚合
  -> 与接收者自身特征做残差融合
  -> 动作策略
```

### 3.2 时序节点信誉

- 每个接收者为每个 sender 保存一个按身份对齐的攻击风险概率。
- 上一时刻的 posterior 先经过“攻击持续/新攻击发生”的状态转移，形成当前 prior。
- 当前 sender 消息产生新的节点证据，用于更新 prior。
- 初步 edge attack 预测会降低可疑链路上消息对节点信誉的影响。
- 消息丢失时不把责任直接归给 sender，而是保留时序 prior。

它解决的是慢时间尺度问题：sender 是否持续被攻陷。

### 3.3 节点与边的双层信任

- Node trust 判断 sender 长期是否被攻陷。
- Edge trust 判断这一次 `sender -> receiver` 传输是否受损。
- Preliminary edge head 用于保护节点信誉，避免一次链路故障污染长期信誉。
- Final edge head 为消息恢复和门控提供当前边风险。
- 训练时使用攻击模拟器产生的 node/edge 标签做辅助监督；评估时的信任决策使用模型预测风险，不直接读取攻击标签。

### 3.4 信任条件消息恢复

- 只有在“sender 可信、链路疑似受损”时才尝试恢复。
- 其他可信邻居消息形成 leave-one-out consensus。
- 没有可信共识时，使用接收者自身上下文作为恢复参考。
- 高风险 sender 的消息直接隔离，不尝试把恶意内容还原成正常消息。
- 恢复网络同时输出修复消息和修复置信度。
- 恢复损失只监督“正常 sender + 受攻击链路”的样本。

### 3.5 接收者自适应软门控

- 当前不使用固定 top-k。
- 每个接收者根据自身特征、邻居可靠性均值/方差和邻居密度预测自己的阈值。
- 每条入边得到连续权重，而不是简单保留或删除。
- 当前不强制固定通信保留率，`receiver_threshold_keep_weight=0`。
- PETR 已关闭，因此显式 self-uncertainty 输入为常数；当前自适应性来自 receiver context 和邻居得分分布。

### 3.6 当前不参与主方法的模块

| 模块 | 状态 | 原因 |
|---|---|---|
| VIB/KL | 关闭，`bypass_vib=true` | 不属于当前 source-aware defense 主张 |
| VIB consistency | 关闭 | 旧观测噪声主线已退出 |
| PETR/belief router | 关闭 | 当前不攻击 receiver 自身观测 |
| Counterfactual utility | 关闭 | 计算重且不是当前核心机制 |
| 固定 hard top-k | 关闭 | 已改为接收者自适应软阈值 |
| Dynamic top-k | 关闭 | 当前预测连续阈值，不预测离散 k |
| Observation noise | 关闭 | 当前攻击 outgoing communication representation |
| Critic-side attack | 关闭 | 聚焦 agent-agent 显式通信 |
| Stale attack | 关闭 | 后续压力测试再考虑 |

## 四、论文需要验证的主张

### C1：Source-aware defense 能提升联合攻击下的鲁棒性

在完全相同的 joint node-link 协议下，VITA 应在学习效率、后期胜率和稳定性上优于显式通信 baseline。

最低证据：

- MMM2 上 VITA 与 TarMAC 至少各 3 seeds。
- 绘制 mean ± std 曲线。
- 报告 tail-10、tail-20、AUC、首次非零胜率。
- 训练步数、评估频率、评估局数、通信范围和最大邻居数一致。

### C2：区分节点攻击和链路攻击是必要的

最低证据：

- Full vs `w/o temporal sender reputation`。
- Full vs `w/o message recovery`。
- Full vs `w/o edge trust` 或 single-level trust。
- 如果自适应门控作为贡献，必须比较 fixed/global threshold。
- 补 node-only、edge-only、joint attack 机制实验。

### 必须排除的替代解释

- VITA 只是保留了更多消息。
- Recovery 只是重新打开丢包边，恢复内容本身并不准确。
- 当前接近 1 的 F1 只是因为攻击模式过于容易。
- Seed1 是偶然的好结果。
- TarMAC 实际承受了更强或不同语义的攻击。

## 五、冻结的 MMM2 训练设置

| 设置 | 数值 |
|---|---:|
| 地图 | `MMM2` |
| 难度 | `7` |
| 并行环境 | `8` |
| Episode length | `400` |
| 总环境步数 | `10,000,000` |
| Updates | `3125` |
| Hidden/message dim | `128` |
| 通信范围 | `9` |
| 最大候选邻居 | `5` |
| Actor/critic learning rate | `5e-4` |
| PPO epochs | `5` |
| Mini-batches | `2` |
| 评估间隔 | `25 updates` |
| 每次评估局数 | `32` |
| 当前目标 seeds | `3` |

当前配置：

- VITA Full（canonical）：`configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml`
- VITA Full（legacy compatibility）：`configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_v2_comm9_n5.yaml`
- TarMAC：`configs/smac/MMM2/joint_node_link/tarmac_mmm2_joint_node_link_v2_comm9_n5.yaml`
- VITA w/o Recovery：`configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_worecovery_comm9_n5.yaml`

## 六、当前结果

### 6.1 VITA Full seed1 vs TarMAC seed1

| 指标 | VITA Full | TarMAC |
|---|---:|---:|
| 完成步数 | 10.0M | 10.0M |
| 首次非零评估 | 0.1632M | 0.4832M |
| 最高胜率 | 96.875% | 90.625% |
| 最后一次评估 | 71.875% | 50.000% |
| Tail-10 mean | 81.5625% | 59.0625% |
| Tail-20 mean | 79.6875% | 64.0625% |
| 最高10点移动均值 | 84.0625% | 69.3750% |
| Normalized AUC | 0.5803 | 0.4796 |

Seed1 支持 VITA 在学习效率和后期稳定性上优于 TarMAC，但尚不能替代多 seed 结论。

结果路径：

- `runs/MMM2/joint_node_link/VITA_recovery_v3/vita_mmm2_joint_node_link_recovery_v3_seed1/vita`
- `runs/MMM2/joint_node_link/TarMAC/tarmac_mmm2_joint_node_link_n0p2_drop0p1_perturb0p1_seed1/rtarmac`

### 6.2 VITA Full 机制指标

后期训练均值约为：

| 指标 | 数值 | 含义 |
|---|---:|---|
| Node attack F1 | 0.9975 | 能区分受攻击 sender 和正常 sender |
| Received-edge corruption F1 | 1.0000 | 能区分扰动边和正常可达边 |
| 受攻击节点 posterior | 0.9687 | 对受攻击 sender 输出高风险 |
| 正常节点 posterior | 0.0046 | 对正常 sender 输出低风险 |
| Clean message keep ratio | 0.9833 | 大部分干净通信被保留 |
| Attacked-node keep ratio | 0.0313 | 被攻陷 sender 被强烈抑制 |
| Attacked-edge final keep ratio | 0.8082 | 经恢复后重新利用大量受损链路消息 |
| Recovery activation on drops | 0.8017 | 多数可恢复丢包触发恢复 |
| Raw recovery error | 约 `7.6e-5` | 当前训练协议中的重建误差较小 |

指标解释注意事项：

- Full 中 `attacked_edge_keep_ratio` 较高是预期现象，因为可信 sender 的链路损坏应在恢复后重新使用，并不表示边过滤失效。
- `recovered_drop_ratio` 表示丢包上的恢复激活程度，不等于“完美恢复率”。
- F1 接近 1 既是正结果，也提示当前攻击可能容易识别；后续必须做 unseen attack 测试。

### 6.3 w/o Message Recovery seed1

该实验已完整运行到 `3125 updates / 10M steps`，未发现异常。

完整10M结果：

| 指标 | Full | w/o Recovery |
|---|---:|---:|
| Tail-10 mean | 81.5625% | 76.8750% |
| Tail-20 mean | 79.6875% | 77.1875% |
| 最高胜率 | 96.875% | 93.750% |
| Normalized AUC | 0.5803 | 0.5374 |

当前判断：

- Recovery 的学习效率优势较明显，AUC 提高约 `0.043`。
- Tail-10 提高约 `4.69` 个百分点，Tail-20 提高约 `2.50` 个百分点。
- 现有 seed1 证据同时支持学习效率和后期表现增益，但最终胜率增益小于前期增益。
- 在完成并补 seed 前，不能把 Full 的全部优势归因于 Recovery。

结果路径：

- `runs/MMM2/joint_node_link/VITA_recovery_v3/ablation/vita_mmm2_joint_node_link_recovery_v3_worecovery_seed1/vita`

## 七、必须完成的实验块

### A. 主结果多 seed

- VITA Full seed1-3。
- TarMAC seed1-3。
- 输出 mean ± std 曲线及 tail/AUC 表格。

### B. 核心机制消融

执行顺序：

1. `w/o Temporal Sender Reputation seed1`。
2. `w/o Edge Trust` 或 single-level trust seed1。
3. `w/o Edge Trust` 或 single-level trust seed1。
4. Fixed/global threshold vs receiver-adaptive threshold seed1。

要求：必须同时看到策略表现和机制指标变化；只有 F1 变化不足以证明模块提升了决策性能。

### C. 攻击来源拆分

- Node-only：node `0.2`，edge drop/perturb `0`。
- Edge-only：node `0`，edge drop `0.1`，perturb `0.1`。
- Joint：node `0.2`，edge drop `0.1`，perturb `0.1`。

目标是验证时序信誉主要解决 node attack，edge trust/recovery 主要解决 link attack。

### D. Clean 和通信开销控制

- 先跑 VITA 与 TarMAC clean seed1，确认鲁棒模块不会破坏 clean 学习。
- 报告候选邻居、保留邻居、receiver keep rate 和有效通信边。
- 在声称 learned recovery 必要之前，补一个简单 zero/mean/context-only imputation 对照，并匹配重新开放的边数量。

### E. 泛化与压力测试

在 A-C 通过后再做：

- 更强/更弱的 node/link budget。
- 未见过的扰动尺度和扰动方向。
- Stale attack。
- 第二张 SMAC 地图，优先低成本 `3s5z` 或高异质 `1c3s5z`。
- 再补一个能够可靠复现且攻击语义可对齐的 SMAC 通信 baseline。

## 八、当前执行顺序

阶段一已完成并通过无捷径诊断。旧实验队列暂时冻结；在用户确认前不进入阶段二，也不启动强化学习训练。

## 九、常用运行环境

```bash
cd /home/jiejie/VITA
export SC2PATH=/home/jiejie/StarCraftII
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

运行模板：

```bash
PYTHONPATH=$(pwd) torchrun --nproc_per_node=1 --master_port=<FREE_PORT> \
  src/main.py \
  --config <CONFIG_PATH> \
  --log-dir <RUN_DIR>
```

注意：`src/main.py` 不接受 `--seed` 参数，seed 必须写在 YAML 中。

### 9.1 当前下一实验：JNL-202

JNL-202 固定使用 `model.sender_reputation_mode: instant`：不读取或更新历史 sender prior，
但保留即时 node evidence、preliminary-edge 证据降权、final edge trust、message recovery
和 receiver-adaptive gate。除该模式外，`trust_reliability_mix: 0.8` 等核心超参数
均与 Full 保持一致。

```bash
cd /home/jiejie/VITA
export SC2PATH=/home/jiejie/StarCraftII
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

PYTHONPATH=$(pwd) torchrun --nproc_per_node=1 --master_port=29504 \
  src/main.py \
  --config configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_wotemporalreputation_comm9_n5.yaml \
  --log-dir runs/MMM2/joint_node_link/VITA_recovery_v3/ablation/vita_mmm2_joint_node_link_recovery_v3_wotemporalreputation_seed1
```

### 9.2 VITA Full 命令模板

后续 seed2/3 必须先派生 seed-specific YAML 并修改其中的 `seed`，然后使用新的 run 目录：

```bash
PYTHONPATH=$(pwd) torchrun --nproc_per_node=1 --master_port=<FREE_PORT> \
  src/main.py \
  --config <VITA_FULL_SEED_CONFIG> \
  --log-dir runs/MMM2/joint_node_link/VITA_recovery_v3/vita_mmm2_joint_node_link_recovery_v3_seed<SEED>
```

Canonical Full 配置：

`configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml`

### 9.3 TarMAC 命令模板

```bash
PYTHONPATH=$(pwd) torchrun --nproc_per_node=1 --master_port=<FREE_PORT> \
  src/main.py \
  --config <TARMAC_SEED_CONFIG> \
  --log-dir runs/MMM2/joint_node_link/TarMAC/tarmac_mmm2_joint_node_link_n0p2_drop0p1_perturb0p1_seed<SEED>
```

Canonical TarMAC 配置：

`configs/smac/MMM2/joint_node_link/tarmac_mmm2_joint_node_link_v2_comm9_n5.yaml`

禁止复用或覆盖已经完成的 seed1 run 目录。

## 十、新线程工作规则

- 开始工作前先读本文件和 `EXPERIMENT_TRACKER.md`；方法与决策以 Plan 为准，实时状态以 Tracker 和最新日志为准。
- 不要自行恢复 observation-noise/VIB/PETR 旧主线。
- 不要把协议修正前的结果与当前结果混合统计。
- 不要覆盖已有 run 目录。
- 未经明确要求不要自动启动训练。
- 当前 git 工作区可能有用户改动，不要使用 `git restore/reset/checkout`。
- 分析结果时必须检查是否跑完，并按相同步数比较 raw point、tail mean 和 AUC。

## 十一、最终方法重构：阶段一无捷径攻击协议

本节自 2026-07-28 起优先于前文旧协议和旧执行队列。旧 Full 与历史结果保留为 legacy baseline，不得与新协议结果直接合并统计。

### 11.1 原协议中的来源捷径

- 节点内容攻击使用由消息循环置换得到的确定性方向，链路内容攻击使用 Runner 采样的各向同性高斯方向。
- 节点与链路攻击分别经过不同实现，并使用不同的扰动尺度和范数语义；链路路径还可再次执行相对范数缩放。
- 因而单帧模型可能根据扰动形状或范数判断来源，而不是利用“节点持续且影响同一 sender 所有出边、链路瞬时且按边独立”的结构差异。

### 11.2 `shared_operator_v1`

统一算子为：

```text
direction = xi / (||xi||_2 + 1e-6)
T(m, xi, epsilon) = m + epsilon * direction
```

节点和链路内容攻击都调用 `src/vita/components/shared_message_attack.py` 中的同一函数，`xi` 均来自标准高斯分布，固定 `epsilon=0.2`，作用于绕过 VIB 后的 128 维消息空间。

实际数据流：

```text
clean sender message
  -> episode 内持续的 sender mask
  -> 每个 sender/时刻采样一个方向并共享给全部有效出边
  -> receiver-sender 边展开
  -> 每条边/每个时刻独立采样链路方向
  -> 可叠加同一攻击算子
  -> 独立 edge_drop_mask 执行丢包
```

Runner 与 Buffer 保存重放所需的 mask 和扰动方向，不保存完整 clean/attacked message。旧配置未声明新协议时默认 `legacy`，行为保持兼容。

阶段一配置：

`configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_shared_operator_v1_comm9_n5.yaml`

### 11.3 诊断与验收

诊断命令：

```bash
PYTHONPATH=/home/jiejie/VITA:/home/jiejie/VITA/external/on-policy \
  /home/jiejie/miniconda3/envs/vita/bin/python \
  tools/diagnose_shared_attack_protocol.py \
  --output /tmp/vita_shared_attack_probe.json
```

使用 6000 组配对 clean message、128 维、probe seeds `1/2/3`。按基础 clean message 划分训练/测试，比较 node-only 与 link-only，不混入双重攻击样本。

- attacked message：AUROC `0.50014 +/- 0.00020`，Accuracy `0.49935 +/- 0.00073`。
- attack residual：AUROC `0.50893 +/- 0.00353`，Accuracy `0.50037 +/- 0.00167`。
- node/link 扰动 L2 均值均为 `0.20000005`，P10/P50/P90 均约为 `0.2`，均值相对差为 `0`。
- 定向测试 `12/12` 通过；全套测试 `50/50` 通过；新 YAML 到 SMAC 参数解析和 VITA Policy 构造 smoke 通过；`py_compile` 与 `git diff --check` 通过。

阶段一满足平均 AUROC `0.45-0.55`、Accuracy 接近 `50%`、扰动范数无系统差异的验收条件。阶段二的教师、学生、因子滤波、Recovery 和 Attention 改造均未开始，等待用户确认。

## 十二、最终方法重构：阶段二持久-瞬时结构归因

阶段二只验证来源是否可由结构辨识，不接入 Agent、Trust、Recovery、Attention 或 PPO，也不运行 SC2/RL。变量定义：

```text
N_j^t: sender j 的持久节点故障
L_ij^t: j -> i 的瞬时内容链路故障
C_ij^t = N_j^t OR L_ij^t: 当前消息异常证据
D_ij^t: 独立丢包，只表示链路不可用
```

集中式教师 `PersistentTransientFactorGraph` 只接收 `C`、有效边 mask、drop mask 和可选的上一时刻节点后验。节点状态使用高持续转移先验，链路状态每个时刻重置为独立先验；同一 sender 的多接收边证据在 log space 聚合。`N/L` 来源 mask 只在离线数据生成和最终评价中使用，不进入教师接口或损失。Beta/evidential 模块未使用。

### 12.1 可辨识性假设与边界

- 节点故障在时间上持续，并同时影响同一 sender 的有效出边。
- 链路故障按 receiver-sender 边和时刻独立发生。
- 单帧单边内容本身不携带来源信息，因此 Oracle `C` 的单帧来源 AUROC 应接近 `0.5`。
- 度数 `0` 时没有当前证据，只传播节点先验；度数 `1` 时允许利用时间，但不允许制造跨接收者证据。
- 当 `N=1` 时，`C=N OR L` 与 `L` 无关，因此双重攻击中的链路来源不可辨识，链路后验应保持先验驱动；主要链路指标只在 `N=0`、有效且非丢包边上报告。

### 12.2 四种结构消融

使用 `256` episodes、每个 `64` 时刻、`10` senders、最多 `5` receivers，数据 seed `1/2/3`。Oracle `C` 下的来源归因结果：

| 模式 | 时间结构 | 多接收者结构 | 来源 AUROC | AUPRC | Accuracy | F1 | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| single frame | 否 | 否 | 0.5000 | 0.6860 | 0.6860 | 0.8137 | 0.2162 | 0.0283 |
| temporal only | 是 | 否 | 0.9996 | 0.9998 | 0.9887 | 0.9918 | 0.0110 | 0.0282 |
| multi-receiver only | 否 | 是 | 0.9958 | 0.9967 | 0.9803 | 0.9858 | 0.0153 | 0.0016 |
| temporal + multi-receiver | 是 | 是 | 1.0000 | 1.0000 | 0.9984 | 0.9988 | 0.0018 | 0.0035 |

单帧 AUROC 为 `0.5`，排除了内容来源捷径；时间和多接收者结构分别都能提供来源信息，联合模式最好。

### 12.3 噪声、度数与双重攻击

对异常证据显式加入 false-positive/false-negative 翻转。完整结构在 seed `1/2/3` 上：

| 对称证据噪声 | 来源 AUROC | 节点 AUROC | 正常节点链路 AUROC |
|---:|---:|---:|---:|
| 0% | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 |
| 5% | 0.9998 / 0.9998 / 0.9999 | 0.9999 / 0.9999 / 0.9999 | 0.9499 / 0.9508 / 0.9512 |
| 10% | 0.9997 / 0.9996 / 0.9996 | 0.9998 / 0.9998 / 0.9998 | 0.9004 / 0.8983 / 0.8992 |

全部 `3 x 3` 误报/漏报组合中，只要涉及 `10%` 噪声，最差节点 AUROC 为 `0.9998`，最差链路 AUROC 为 `0.8993`。但 `10%` 对称噪声下链路 F1@0.5 为 `0`：类别先验为 `0.1` 时，单次正证据后验略低于 `0.5`。后续必须使用校准后的软后验，不应使用固定 `0.5` 硬阈值。

Oracle 联合模式的节点 AUROC 在 degree-1 为 `0.99994`、degree>=2 为 `1.00000`；来源 AUROC 分别为 `0.99964` 和 `1.00000`。双重攻击样本平均 `9309.7` 个，其链路后验与 node-only 样本均约为 `0.10046`，差仅 `1.0e-5`，符合不可辨识边界。丢包精确率和召回率均为 `1.0`，且丢包不更新节点证据。

### 12.4 工程结果与决策

教师复杂度为 `O(batch * time * valid_edges)`，正式诊断运行 `30.55s`，进程峰值 RSS `629.62MB`（含 PyTorch 运行时）；每个 seed 的离线结构数据约 `3.29MB`，不保存完整消息。阶段一/二定向测试 `27/27` 通过，全部后验有限且联合概率最大归一化误差为 `1.19e-7`。

阶段二通过：结构本身在无来源监督时具有可辨识性，建议进入阶段三本地学生蒸馏。但阶段三必须先验证学生与教师的来源 AUROC 差距，并继续保留 degree-1、双重攻击和 10% 噪声压力测试；本阶段结果不能证明 RL 性能提升。

## 十三、最终方法重构：阶段三本地学生蒸馏

阶段三仍使用 Oracle 异常证据 `C=N OR L`，只验证集中式结构教师能否向分布式本地学生传递归因知识。训练不使用 `N/L` 来源标签；真实 mask 只用于协议生成和离线评价。本阶段未接入 Agent、Trust、Recovery、Attention、PPO 或 SC2。

### 13.1 学生与蒸馏

`LocalPersistentTransientStudent` 为 receiver-sender 对独立执行的轻量 GRUCell，hidden size `32`。输入只有本地 `C`、valid mask、drop mask 和本地历史状态，不读取其他 receiver、教师后验或 sender 全局统计。invalid/drop 时隐藏状态不更新，链路后验回到先验。输出按以下结构组成联合后验：

```text
q00=(1-qN)(1-qL), q01=(1-qN)qL
q10=qN(1-piL),    q11=qN*piL
```

因此 `N=1` 时链路状态保持先验驱动。教师联合后验先 detach，蒸馏只在有效非丢包边上使用 `KL(q_teacher || q_student)`；没有来源监督和其他辅助损失。

数据严格按 episode/seed 隔离：train seeds `101-105`，validation `201`，test `1/2/3`；训练/验证各每 seed `128` episodes，测试每 seed `256` episodes，每 episode `64` 时刻；同一个学生混合训练 `0/5/10%` 对称异常证据误报/漏报，推理不读取噪声率。

### 13.2 五种方法

三个 test seed 均值的来源 AUROC：

| 方法 | 0% 噪声 | 5% 噪声 | 10% 噪声 |
|---|---:|---:|---:|
| Centralized Factor Graph Teacher | 0.99999 | 0.99984 | 0.99959 |
| Local analytic temporal-only | 0.99962 | 0.99636 | 0.99392 |
| Frame-only MLP + soft target | 0.50000 | 0.50041 | 0.49961 |
| Local GRU + hard pseudo-label | 0.99979 | 0.99933 | 0.99798 |
| Local GRU + soft KL | 0.99979 | 0.99916 | 0.99751 |

Frame-only 始终约为 `0.5`，再次证明单帧没有来源信息。Local GRU 明显超过 analytic temporal-only，说明集中教师的软/硬目标向本地模型传递了额外结构统计，但学生执行时没有跨 receiver 输入。

### 13.3 三 seed、噪声和度数

Soft-KL 学生在 seed `1/2/3` 上：

| 噪声 | 来源 AUROC | Node AUROC | clean-node Link AUROC |
|---:|---|---|---|
| 0% | 0.99981 / 0.99977 / 0.99979 | 0.99997 / 0.99997 / 0.99997 | 1.00000 / 1.00000 / 1.00000 |
| 5% | 0.99914 / 0.99910 / 0.99924 | 0.99986 / 0.99980 / 0.99984 | 0.95076 / 0.94974 / 0.94978 |
| 10% | 0.99754 / 0.99758 / 0.99742 | 0.99948 / 0.99943 / 0.99929 | 0.90079 / 0.90237 / 0.89898 |

对应三个 seed 的均值±标准差：0% 来源/Node/Link 为 `0.999790±0.000015 / 0.999971±0.000002 / 1.000000±0`；5% 为 `0.999161±0.000058 / 0.999833±0.000025 / 0.950093±0.000471`；10% 为 `0.997513±0.000069 / 0.999399±0.000080 / 0.900715±0.001387`。

Soft-KL 在 `0/5/10%` 下的 degree-1 来源 AUROC 为 `0.99978/0.99903/0.99848`，degree>=2 为 `0.99979/0.99917/0.99748`；对应 Node AUROC 均不低于 `0.99938`，Link AUROC 在 10% 噪声下为 `0.89859/0.90078`。degree-1 没有使用跨 receiver 信息。

### 13.4 校准、边界与工程结果

0% 噪声下，Soft-KL 与教师的来源、Node、Link、degree-1 来源 AUROC 绝对差分别为 `0.00020/0.00002/0/0.00014`。Soft-KL 跨噪声、Node/Link、Brier/ECE 的总体校准均值为 `0.01761`，优于 hard-label 的 `0.02006`；但并非每个子项都更好，例如 10% Link ECE 为 `0.03081`，hard-label 为 `0.01696`，因此论文只能主张总体校准更好，不能主张全面占优。相对教师最大校准退化为 `0.04005`，低于 `0.05` 门槛。

drop 时节点状态保持率为 `1.0`。双重攻击与 node-only 的链路后验差在 `0/5/10%` 下仅为 `1.52e-4/1.74e-4/1.86e-4`，仍保持先验驱动。联合概率最大归一化误差 `1.19e-7`，无固定输出或概率坍塌。

Frame MLP 参数量 `1251`；两个 GRU 学生均为 `3619`。三模型训练时间分别为 `79.91s/77.91s/78.03s`；Soft-GRU 对一个完整 test seed 的平均前向时间约 `0.033s`，即每个 observed edge `0.070us`。正式流程总耗时 `254.60s`，峰值 RSS `1738.94MB`，其中包括 15 组训练缓存、教师后验、五种评价和 PyTorch/CUDA 运行时，不代表学生部署内存。

阶段三验收通过。阶段三新增 14 项测试，完整测试 `79/79` 通过后方可提交。建议进入阶段四前先冻结本地学生和 Oracle-C 结果；阶段四只应替换异常证据来源并验证 detector-to-student 接口，不应同时修改 Recovery、Attention 和 PPO。

## 十四、阶段四：真实消息异常证据学习（未通过，停止）

阶段四只把阶段三的 Oracle `C=N OR L` 替换为本地学习得到的软异常概率，不修改阶段三学生、Recovery、Attention、Soft Gate、动作策略或 PPO。实现包括：

- 通过 evaluation-only hook 从冻结 VITA checkpoint 收集真实 128 维 clean sender message 和 128 维 receiver self feature。
- 采集时关闭全部节点、链路和环境攻击，禁止 optimizer step，并比较 rollout 前后 agent 状态哈希。
- 在 clean message 上离线生成 `shared_operator_v1`：节点攻击整局持续并共享给同一 sender 的全部出边，链路攻击按边/时刻独立，drop 单独处理。
- detector 只接收 received message、receiver context、valid/drop mask 和本地历史，只使用 `BCE(C)`；优化接口不含 clean message、`N/L` mask 或教师后验。
- 阶段三 `local_gru_soft.pt` 完全冻结，文件 SHA-256 始终为 `ad6ce0a5c112e416599a27ecc93a7267c0765f12fb2896b3f5b4049b07961617`。

### 14.1 数据与工程验证

冻结策略使用：

`runs/MMM2/joint_node_link/VITA_recovery_v3/vita_mmm2_joint_node_link_recovery_v3_seed1/vita/models/`

1-episode smoke 为 66 步、2659 条有效边；消息/上下文均为 128 维，无 NaN/Inf。同一时刻同一 sender 面向不同 receiver 的 clean message 最大绝对差为 `0`，证明 hook 位于广播前。actor checkpoint 和加载后的 agent 状态在采集前后哈希完全一致。

中型诊断严格按 clean rollout episode 隔离：

```text
train: seed 101/102，各 32 episodes，共 64
validation: seed 201，32 episodes
test: seed 1/2/3，各 32 episodes，共 96
```

数据路径：

`runs/structural_attribution/stage4_anomaly_evidence/pilot64/`

### 14.2 学习结果与捷径诊断

10 epoch、三个独立 test seed 的均值：

| 方法/条件 | C AUROC | 接入冻结学生后的来源 AUROC |
|---|---:|---:|
| Oracle C，seen | 1.0000（标签上界） | 0.9987 |
| Temporal detector，seen | 0.4985 | 0.5079 |
| Frame MLP，seen | 0.4954 | 约 0.50 |
| Norm-deviation probe，seen | 0.9891 | 0.9332 |
| Norm-deviation probe，norm-matched | 0.5065 | 0.5099 |
| Temporal detector，norm-matched | 0.4984 | 0.5078 |

Temporal detector 在 `epsilon=0.1/0.3`、未见方向和稀疏未见算子上的 C AUROC 均约为 `0.498-0.499`，没有学到可泛化的本地时序异常证据。Norm-only probe 在 seen、`epsilon=0.1/0.3`、未见方向和未见算子上的 C AUROC 为 `0.9891/0.9780/0.9950/0.9929/0.9917`，但 norm-matched 后立即降至 `0.5065`。

clean message 的 L2 范数约为 `10.0069`，自然标准差仅约 `2e-4`；固定 L2 半径 `0.2` 的加性扰动造成明显双侧范数偏移。因而高分 norm probe 检测的是归一化流形/范数捷径，不是持久节点故障与瞬时链路故障的结构差异。

### 14.3 停止决策

阶段四未通过：

- seen C AUROC 未达到 `0.80`。
- norm-matched 和全部未见条件均未达到门槛。
- temporal 输出退化为异常先验，来源/Node/Link AUROC 均接近随机。
- learned evidence 与 Oracle C 的来源 AUROC 差约为 `0.491`。
- temporal 没有超过 frame 或 norm probe。
- frozen student 本身正常，Oracle C 来源 AUROC 仍为 `0.9987`，失败明确发生在异常证据学习端。

根据预先规定的 shortcut 停止规则，不继续扩大到每个 test seed 256 episodes，不进入 Recovery、Attention 或 PPO 接入，也不创建成功方法提交。阶段四代码和 pilot 结果只作为失败实验与可复现诊断保留。

该结果暴露出当前研究问题的可辨识性缺口：当节点攻击从 episode 首帧起持续、检测器没有干净参考且不能读取其他 receiver 时，持久偏移在本地视角下可能与正常 sender 语义不可区分。后续若重新开启该方向，必须先修改观测假设，例如允许 episode 内攻击 onset、提供自监督预测残差，或把多 receiver 一致性放入集中训练教师；不能通过恢复来源标签、增大攻击范数或保留 norm shortcut 宣称成功。

## 十五、阶段五：范数保持攻击与预测残差证据（未通过，停止）

阶段五在不修改 RL 主路径的前提下验证三个修正：`shared_operator_v2`、随机节点攻击 onset 和 clean-message predictive residual。阶段四失败实现先以 `research(vita): record failed stage4 anomaly evidence diagnostic` 保存，阶段五继续复用相同的真实 128 维 clean rollout 与冻结 Stage 3 学生。

### 15.1 协议与实现

`shared_operator_v2` 将方向投影到消息球面的切空间，再按指定 chord distance 旋转消息。节点和链路均调用同一函数。真实 test seed1 上：

```text
最大消息范数误差：1.91e-6
node-only 扰动距离：0.20000000
link-only 扰动距离：0.20000000
```

节点攻击 onset 在 episode 的 20%-60% 区间独立采样，之后持续到 episode 结束；同一 sender 的全部出边共享攻击参数。链路攻击仍按 receiver-edge-time 独立，drop 单独处理。first-frame onset 仅用于额外评价。

新增 clean message predictor，只用 clean rollout 自监督训练：

`MSE(predicted_message, clean_message) + 0.25 * cosine_error`

predictor 不使用绝对 sender ID 或 role。验证 MSE 为 `1.55e-5`，训练完成后完全冻结。Residual detector 只使用 received message、预测消息残差、cosine deviation、receiver context、本地历史与 valid/drop mask；优化接口只包含 `BCE(C)`，没有 N/L mask、clean message 或跨 receiver 输入。

### 15.2 Pilot 协议

```text
train：seed 101/102，各32 episodes，共64
validation：seed 201，32 episodes
test：seed 1/2/3，各32 episodes
predictor：12 epochs
detector：10 epochs
```

对照包括 Oracle C、constant prior、time-only onset prior、norm probe、frame MLP、raw temporal、predictive residual temporal 和 previous-message residual。评价覆盖 seen、norm-matched、epsilon 0.1/0.3、未见方向、未见稀疏算子、early onset 和 first-frame onset。

### 15.3 三 seed 结果

| 方法 | C AUROC | 来源 AUROC | clean FPR |
|---|---:|---:|---:|
| Oracle C | 1.0000 | 0.9430 | 0.0000 |
| Constant prior | 0.5000 | 0.2734 | 1.0000 |
| Time-only prior | 0.6399 | 0.5834 | 0.3840 |
| Norm probe | 0.5235 | 0.3471 | 0.7363 |
| Frame MLP | 0.6321 | 0.5511 | 0.3982 |
| Raw temporal | 0.6337 | 0.5649 | 0.3811 |
| Predictive residual temporal | 0.6288 | 0.5585 | 0.4574 |
| Previous-message residual | 0.6297 | 0.5522 | 0.3975 |

Predictive residual 在 norm-matched、epsilon 0.1/0.3、未见方向和未见算子上的 C AUROC 分别为 `0.6288/0.6285/0.6293/0.6289/0.6288`。它没有超过 frame、raw temporal 或 time-only prior，说明主要信号来自预设 onset 时间分布，而不是预测残差。

Predictive residual 接入冻结学生后，seen 来源/Node/clean-node Link AUROC 为 `0.5585/0.5659/0.5057`，与 Oracle 来源 AUROC `0.9430` 相差 `0.3845`。degree-1 与 degree>=2 来源 AUROC 为 `0.4959/0.5600`。early-onset 与 first-frame-onset 的 C AUROC 进一步降至 `0.5366/0.5019`，说明缺少足够 clean prefix 时仍不可辨识。

验证集阈值为 `0.19`。seen 节点攻击检测率为 `93.39%`，但平均检出延迟约 `5.96` 步，同时 clean FPR 为 `45.74%`，因此该检出率没有实用意义。drop 时 Stage 3 节点状态保持率为 `1.0`，双攻击链路先验差约 `1.34e-4`。Detector ECE 为 `0.0062`，但低 ECE 不能弥补排序能力不足。

### 15.4 停止决策

阶段五只通过了 norm shortcut、ECE 和冻结哈希等工程门槛，没有通过 C、来源、Node、Link、Oracle gap 及相对对照优势门槛。根据预设规则，不扩大到每个 test seed 256 episodes，不接入 Recovery、Attention、Soft Gate 或 PPO，不创建成功 `feat` 提交。

该实验说明随机 onset 虽提供 clean prefix，也引入了明显的 time-only 先验；predictor 在受到持续攻击后会逐渐用被攻击历史预测后续消息，使残差只在 onset 附近显著。后续若重新定义问题，需要先消除固定 onset 分布捷径，并为持续节点攻击提供不会被受攻击历史快速同化的正常模型锚点；不能继续通过增加 detector 容量或 epoch 修补当前方案。

## 十六、JNL-R006：随机单边消息价值诊断（未通过，停止）

R006 回到冻结 canonical Full checkpoint，不再训练显式 `C/N/L` 分类器。节点和链路内容攻击统一使用 `shared_operator_v2`，节点预算 `0.2`、链路 drop/content 各 `0.1`、扰动弦长 `0.2`。每个接收者每步只从当前有效候选边中均匀抽取一条，屏蔽该边后额外执行一次整批策略前向，并记录同一已选动作的：

```text
delta_log_pi = log pi(a | M) - log pi(a | M without m_ij)
y_ij = clip(standardized_GAE_advantage * delta_log_pi, -1, 1)
```

训练目标使用 detached target 和 Smooth-L1；`GAE(gamma=0.99, lambda=0.95)` 由当前 centralized share observation、独立维护的 recurrent critic state、冻结 critic value 和真实 rollout reward 计算，并只用训练 episode 的统计量标准化。攻击 mask 只用于离线评价。采集器禁止 optimizer step，并验证 rollout 前后 agent 参数哈希一致。该实现不恢复旧版 `B x K x K` 全边反事实，只增加一次批量 masked actor forward；critic 仅为离线 GAE 标签额外前向一次。

### 16.1 工程验证

1-episode smoke 共 `55` 步、`425` 个有效随机边样本，消息和接收者特征均为 `128` 维，checkpoint 前后 agent SHA-256 一致，运行 `8.21s`。8-episode 训练 smoke 共 `4074` 个有效样本，数据采集和离线训练端到端通过。

正式诊断使用 seed `101/102/103`，每个 seed `32` 个完整 episode；每个 seed 按 episode 划分 `60%/20%/20%` train/validation/test，训练不使用攻击来源标签。对照包括纯 PPO 常数基线、canonical 旧 utility、time-only、frame MLP 和轻量 recurrent value head。

### 16.2 三 seed 结果

| 指标 | seed101 | seed102 | seed103 | 均值 | 门槛 |
|---|---:|---:|---:|---:|---:|
| Recurrent value Spearman | -0.03197 | -0.00200 | -0.02340 | -0.01912 | >=0.25 |
| 有害/有益符号 AUROC | 0.47698 | 0.50282 | 0.49355 | 0.49112 | >=0.65 |
| Time-only Spearman | -0.03144 | -0.01242 | 0.02027 | -0.00787 | 必须低于 learned |

三个 seed 均未通过，learned value 的平均排序相关性低于 time-only，符号 AUROC 约等于随机。canonical 旧 utility 在冻结 Full 中为常数零，与其配置中 utility 不在主路径一致。失败不是数值异常：全部指标有限，训练、采集、参数冻结和三 seed 汇总均完成。

### 16.3 停止决策

R006 触发预先规定的失败门控，结论为：当前随机单边动作对数概率差乘回报优势不能为冻结 VITA 提供稳定、可学习的消息级价值监督。因此：

- 不进入 JNL-R007 分布式跨接收者摘要。
- 不实现 JNL-R008 新路由与 RL pilot。
- 不把时空摘要、价值路由或 topology 写成已验证贡献。
- 保留 `shared_operator_v2`、随机单边采集器和失败结果，作为可复现实验资产。
- 当前研究路线回到 canonical Full，优先完成已有核心消融、多 seed、多地图和公平 baseline。

最终 GAE 正式结果位于：

`runs/structural_attribution/stage6_message_value/formal_true_critic/`

审计中先运行的 return-to-go 代理与 dummy-state critic 结果分别保留在 `formal/` 和 `formal_gae/`，但都不作为最终门控依据。

### 16.4 实现有效性补充审计

为排除 R006 失败来自实现错误，又完成一次不接入 RL 的有界审计：512 固定样本过拟合、receiver-sender 独立状态和 Attention-干预对齐。

首先确认原训练存在真实的优化尺度缺陷。正式标签的绝对值中位数仅 `3.37e-6`，90% 分位 `5.51e-5`，而少量离群值把标准差拉到 `8.80e-3`。在 512 个固定样本上，原尺度 Smooth-L1 训练后的 Spearman 仅为 `0.04079`；只做常数尺度放大并保持排序后提高到 `0.66619`，但仍未达到预设的 `0.9` 过拟合检查线。这说明原实现容易零输出坍塌，但标签本身也不是当前局部输入的稳定函数。

随后使用同一缩放规则，在 seed101 训练、seed102 测试：

| 模型 | 跨 seed Spearman | 符号 AUROC |
|---|---:|---:|
| Frame MLP | -0.00327 | 0.49609 |
| Receiver-level GRU | 0.01212 | 0.50499 |
| Receiver-sender 独立状态 GRU | -0.00148 | 0.49583 |

sender-aware 状态没有改善跨 seed 泛化，因此随机 sender 共用历史不是主要失败原因。

最后在 8 个新 episode、`4200` 个有效样本上检查 Attention 与实际干预。Attention 和 `abs(delta_log_pi)` 的 Spearman 为 `0.10807`；最高四分位 Attention 边的平均影响为 `0.004611`，最低四分位为 `3.62e-5`，比值约 `127.24`。这证明边屏蔽和 Attention 索引总体对齐，但关系高度重尾，少量高权重边贡献大，多数随机边的动作影响接近零。

最终判断：R006 确实包含标签尺度实现缺陷，但修正尺度和 sender-aware 状态后仍无法跨 seed 预测有符号消息价值。失败主因是 `GAE * delta_log_pi` 对局部输入而言噪声过大且极度稀疏，而不是简单代码错位。该审计不改变停止 R007/R008 的决定。

审计结果：

`runs/structural_attribution/stage6_message_value/audit/final_result.json`

## 十七、JNL-R016：决策感知 L2-PGD 攻击诊断（实现完成，待正式配对评估）

R016 不是新的防御模块，也不修改 canonical Full。它在冻结 VITA Full checkpoint 上，将 `shared_operator_v2` 的随机单位方向替换为白盒决策感知 L2-PGD，用于检验现有结论是否只在随机扰动下成立。节点与链路内容攻击继续共享同一范数保持算子、弦长 `epsilon=0.2` 和攻击预算；节点方向按环境和 sender 聚合后同时作用于全部出边，链路方向按 receiver-sender 边独立优化，drop 协议保持不变。

攻击目标为干净策略与受攻击策略动作分布的 KL。PGD 只允许在 `eval-only` 路径运行，并强制要求 `shared_operator_v2`；训练 rollout 会直接拒绝该 operator。每一步使用单位 L2 梯度更新攻击方向，避免原始梯度量级过小导致名义上运行、实际上不移动。

工程验收已完成：

- 全量 `172` 项单元测试通过，覆盖动作 KL、sender 方向共享、PGD 目标增益、CLI 传播和防误用约束。
- 1-episode SC2 smoke 正常退出，包含 `464` 个受影响 receiver-step、`511` 条节点攻击边和 `224` 条链路内容攻击边。
- 修复前原始梯度更新的平均目标增益为 `-2.92e-10`，属于数值噪声；改为单位梯度后，平均动作 KL 为 `2.96e-6`、目标增益为 `+2.94e-6`，说明优化方向实际生效。
- 单回合动作翻转率为 `0`、胜率为 `1.0`，均不得作为攻击强度或任务性能结论。

正式 paired evaluation 使用相同 config、checkpoint、评估 seed、攻击采样协议和 `epsilon` 对比 `norm_bounded_random` 与 `decision_aware_l2_pgd`。两条轨迹因动作不同而分叉后，不声明后续逐步攻击 mask 完全相同；PGD 日志中的 `objective_start` 作为同一状态下随机初始方向的局部强度对照。

smoke 日志：

`runs/MMM2/joint_node_link/VITA_pgd_diagnostic/r016_smoke_normalized_seed1001/vita/train.log`

### 17.1 三 seed 正式结果

| Eval seed | Random-L2 胜率 | PGD 胜率 | Random 回报 | PGD 回报 |
|---:|---:|---:|---:|---:|
| 1001 | 0.87500 | 0.78125 | 20.3031 | 19.4890 |
| 1002 | 0.96875 | 0.87500 | 21.0801 | 20.3828 |
| 1003 | 0.84375 | 0.75000 | 19.7534 | 19.4364 |
| 均值 | 0.89583 | 0.80208 | 20.3788 | 19.7694 |

三组均完整运行 32 episodes 并以退出码 `0` 结束。PGD 在每个 seed 都比 Random-L2 少赢 `3/32` 局，平均胜率一致下降 `0.09375`，平均回报下降 `0.6094`。PGD 的平均局部动作 KL 从随机初始方向的 `1.64e-8` 提升到 `4.37e-6`，约放大 `267` 倍；平均目标增益为 `4.35e-6`，即时动作翻转率为 `0.0878%`。

结论：R016 证明决策感知 PGD 在相同范数预算下确实比随机方向更强，并揭示 canonical Full 在白盒压力下约 `9.4` 个百分点的胜率缺口。它应作为攻击泛化和压力测试协议，不应被表述为新防御模块或防御性能提升。由于三 seed 只来自同一个冻结训练 checkpoint，该结果也不能替代正式多训练 seed 主结果。

## 十八、JNL-R020：在线归因的 Attention/Recovery 因果拆分

R019 显示联合在线归因与可弃权 Attention 将 PGD 动作 KL 降低约 `11` 倍，但平均胜率相对 control 下降 `5.21` 个百分点。为区分实现错误、Attention 干预和 Recovery 干预，R020 在同一个冻结 checkpoint、相同 seed、相同 5-step L2-PGD 参数下增加四种显式模式：

- `probe_only`：计算并记录在线证据，但不改变 canonical Full 的风险、恢复和聚合。
- `attention_only`：canonical Full 负责 Trust 与 Recovery，仅用在线 availability 调整可弃权 Attention。
- `recovery_only`：在线来源风险只改变恢复内容与触发，聚合继续使用 canonical Full 路由。
- `joint`：保持 R019 的联合在线 Recovery 与可弃权 Attention。

新增 `online_routing_mode` 运行时开关；canonical Full 因在线归因默认关闭，行为不变。`probe_only` 单元测试逐张量复现 control 的通信特征和确定性动作；全量 `180` 项测试通过。三个模式的 1-episode SC2 smoke 均无 NaN、Traceback 或 checkpoint 加载错误。

### 18.1 三 seed 正式结果

| 模式 | 平均胜率 | 平均回报 | PGD 动作 KL | 动作翻转率 | Recovery 激活率 | 错误 Recovery 率 |
|---|---:|---:|---:|---:|---:|---:|
| Control | 77.08% | 19.5448 | `9.16e-6` | 0.1185% | 9.85% | 19.45% |
| Joint | 71.88% | 19.2885 | `8.35e-7` | 0.0118% | 18.84% | 30.48% |
| Attention-only | 76.04% | 19.4508 | `7.10e-6` | 0.0935% | 9.84% | 19.72% |
| Recovery-only | 76.04% | 19.5504 | `1.83e-6` | 0.0500% | 30.53% | 55.09% |

Attention-only 相对 control 只轻微降低动作 KL，胜率低 `1.04` 个百分点，未形成任务收益；其恢复激活和错误恢复均与 control 接近，说明 Attention 不是 R019 下降的主要来源。Recovery-only 稳定产生大量额外恢复并显著降低动作 KL，但平均回报与 control 基本相同、胜率仍低 `1.04` 个百分点，说明当前“错误恢复”标签并不等价于任务伤害，局部策略平滑也不保证更高回报。

两个单支都接近 control，而 joint 明显更差，最符合证据的解释是：在线 Recovery 改写消息内容后，在线 availability 又对同一消息二次改变聚合分布，联合干预造成冻结策略未见过的输入分布偏移。该结果不是某个单支代码错误，也不支持继续调阈值。R020 后停止在线时空路由扩展，回到 canonical Full；保留 PGD 作为压力协议。

正式日志：

`runs/MMM2/joint_node_link/VITA_spatiotemporal_value_routing/r020_split_diagnostic/`
