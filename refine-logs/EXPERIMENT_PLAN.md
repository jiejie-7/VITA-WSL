# VITA 最终实验计划

**更新时间**：2026-08-09
**项目真源**：`/home/jiejie/VITA`
**实验分支**：`vita/canonical-full-benchmark`
**基准提交**：`33fad30`
**当前方法**：canonical Full VITA
**主问题**：联合节点攻击与通信链路攻击下的鲁棒显式通信

## 1. 冻结范围

后续不再修改 VITA 主方法，只完成协议统一、基线适配、消融、多 seed 和多地图实验。

canonical Full 固定为：

```text
128维发送消息
-> 时序 sender reputation
-> 节点信任与接收边信任
-> 仅恢复“节点可信、链路受损”的消息
-> receiver-adaptive soft gate
-> attention 聚合与动作选择
```

主线关闭：

- VIB、KL 和 consistency。
- PETR/belief router。
- Counterfactual utility。
- Hard Top-k 和 dynamic Top-k。
- Beta/evidential topology。
- 在线时空摘要、消息价值路由和可弃权 Attention。
- Observation noise、critic attack 和 stale attack。

失败探索保留在 Git 历史和运行目录中，但不再进入主实验矩阵。

## 2. 最终攻击协议

### 2.1 训练协议

最终论文训练使用 `shared_operator_v2 + norm_bounded_random`，不再把 legacy 内容攻击作为主结果。

固定标准联合攻击：

| 攻击 | 参数 |
|---|---:|
| 节点攻击比例 | `0.2` |
| 链路丢包比例 | `0.1` |
| 链路内容攻击比例 | `0.1` |
| 内容攻击弦长 | `epsilon=0.2` |
| stale | `0` |

语义固定为：

- 节点攻击在 episode 开始时按 sender 身份采样，整个 episode 持续，并作用于该 sender 的全部有效出边。
- 链路内容攻击按 `receiver-sender-time` 独立采样。
- 节点和链路内容攻击使用完全相同的范数保持算子和强度，只能通过持续性和边特异性区分来源。
- 链路丢包独立采样；丢包不作为 sender 恶意的直接证据。
- 全零消息在范数保持协议下保持不变；这是唯一不改变其范数的定义。
- Rollout 与 PPO update 复用 buffer 中同一攻击样本，不在更新阶段重新采样。

现有 legacy seed1/2 结果只作为开发证据，不能与最终 shared-v2 训练结果合并求均值。

### 2.2 评估协议

每个最终 checkpoint 使用以下五种条件：

| 条件 | Node | Link drop | Link content | Operator |
|---|---:|---:|---:|---|
| Clean | 0 | 0 | 0 | - |
| Node-only | 0.2 | 0 | 0 | Random-L2 |
| Link-only | 0 | 0.1 | 0.1 | Random-L2 |
| Joint-Random | 0.2 | 0.1 | 0.1 | Random-L2 |
| Joint-PGD | 0.2 | 0.1 | 0.1 | 5-step decision-aware L2-PGD |

PGD 固定 `epsilon=0.2`、`steps=5`、`step_size=0.5`，只用于 evaluation-only。它优化当前动作分布 KL，不宣称逐局直接最小化最终回报。

强度泛化只在 MMM2 上补充 `epsilon={0.1, 0.3}`，对象为 VITA 和最强 baseline，不再扩展更多攻击算子。

## 3. 环境与地图

### 3.1 必跑 SMAC 地图

| 地图 | 我方/敌方 | 异质类型 | 本地通信 | 目的 |
|---|---:|---:|---|---|
| `MMM2` | 10/12 | 3 | `range=9, max_neighbors=5` | 主图；规模大、异质、联合攻击样本丰富 |
| `3s5z` | 8/8 | 2 | `range=9, max_neighbors=3` | 低成本复现；VITA、TarMAC、CommFormer、MAGIC 已有配置基础 |
| `6h_vs_8z` | 6/8 | 1 | `range=9, max_neighbors=5` | 高难非对称战斗；T2MAC 官方示例和 CommFormer 脚本均支持 |

所有方法在同一地图共享候选 local graph、攻击率、总环境步数和评估频率。CommFormer/T2MAC 只能在该候选图内继续选择通信边，不能额外使用全连接安全通道。

暂不列为必跑：

- `2s3z`：智能体过少、任务较简单，不足以检验节点与多条出边的联合攻击。
- `1c3s5z`：与 MMM2 的大规模异质性覆盖重复；仅作为 `6h_vs_8z` 适配失败时的替代图。
- `corridor`：episode 长且训练方差大，不适合作为当前资源下的第三张图。
- SMACv2：需要新的环境和攻击适配，不能与当前 SMAC 结果直接混用。

### 3.2 SMAC 之外

当前主论文不强制加入第二类环境。原因是节点—链路攻击依赖显式 sender/receiver 通信边，而该协议目前只在 SMAC runner 中完整实现。

若目标明确为 CCF-A，并且三张 SMAC 地图全部通过，则增加：

- GRF `academy_3_vs_1_with_keeper`。
- 先把 shared_operator_v2、TarMAC 和相同机制统计移植到 football runner。
- VITA、TarMAC、MAPPO 各 3 seeds。
- 未完成协议对齐前，GRF 旧 observation/communication noise 结果不得进入主表。

MPE 和 Hallway 不列入当前计划；接入成本高，且不会比 GRF 提供更强的跨域证据。

## 4. Baseline

### 4.1 必跑

| 方法 | 作用 | 当前状态 |
|---|---|---|
| MAPPO/no communication | 无通信鲁棒下界，证明攻击下通信是否仍有净收益 | 统一 on-policy runner 已有 |
| TarMAC | 经典 attention 显式通信 baseline | shared-v2 Random/PGD 已接入并通过测试 |
| CommFormer | 可学习通信图 baseline | 源码和多张 SMAC 脚本已有；需接入统一攻击 hook |
| T2MAC | 可信伙伴选择与证据融合 baseline | 官方仓库和 MMM2 配置已有；需接入统一攻击 hook |
| VITA Full | 主方法 | canonical Full 已冻结 |

MAPPO 没有可攻击消息，因此 Node/Link 攻击对其不生效。它只能作为“关闭通信”的任务性能下界，不能被表述为直接鲁棒通信 baseline。

### 4.2 非必跑

- MAGIC：当前已有源码和配置，但其学习图功能与 CommFormer 重叠，训练器和攻击路径不同；仅在 CommFormer 无法稳定复现时替补。
- MASIA：自监督聚合与当前鲁棒来源处理不直接对齐，且仓库中未完成统一攻击接入；不优先于 T2MAC。
- ADMAC：方法高度相关，但原论文使用 Predator Prey、Food Collector 和 Treasure Hunt，而非 SMAC；当前仓库也没有官方 SMAC 实现。论文中作为相关工作和攻击设计参考，不把非官方重实现伪装成官方 baseline。

### 4.3 公平性要求

- 每张地图、每种方法使用相同环境步数、训练 seed、评估 seed、评估局数和攻击采样规则。
- 连续消息维度能配置时统一为 128；不能统一时保留官方维度，同时报告参数量、消息维度和真实通信字节。
- 攻击点必须位于“发送消息生成后、接收聚合前”。
- Node attack direction 按 sender 共享；link direction 按有向边独立。
- 禁止攻击 observation、critic state 或 baseline 私有状态来冒充通信攻击。
- 不为任何 baseline 单独提供攻击标签、安全边或额外全局信息。

相关方法来源：

- T2MAC: https://ojs.aaai.org/index.php/AAAI/article/view/29438
- CommFormer: https://proceedings.iclr.cc/paper_files/paper/2024/hash/37c6d0bc4d2917dcbea693b18504bd87-Abstract-Conference.html
- ADMAC: https://ojs.aaai.org/index.php/AAAI/article/view/29708
- MASIA: https://papers.nips.cc/paper_files/paper/2022/hash/075b2875e2b671ddd74aeec0ac9f0357-Abstract-Conference.html

## 5. Seed 与训练预算

### 5.1 固定 seed

- 主训练 seed：`1, 2, 3`。
- 冻结 checkpoint 评估 seed：`1001, 1002, 1003`。
- 每个评估 seed：`32 episodes`。
- 因此每个训练 checkpoint、每个攻击条件共 `96 episodes`。

三训练 seed 是最低正式标准。出现以下任一情况时，只把 VITA 和当前最强 baseline 扩展到 seed `4, 5`：

- 两者 AUC 的 95% bootstrap CI 大范围重叠。
- 某方法不同 seed 的 tail-20 极差超过 15 个百分点。
- 结论由单个 seed 决定或排序发生反转。

### 5.2 训练预算

- 每个正式训练：`10M environment steps`。
- 评估间隔：每 `25 updates`。
- 每次训练中评估：`32 episodes`。
- Hidden/message dim：可配置方法统一为 `128`。
- 不根据中期胜率提前停止正式 seed。
- 新 baseline 或新地图先跑 `100K` smoke；smoke 只检查有限性、梯度、FPS、攻击覆盖率和 checkpoint，不作性能结论。

## 6. 主实验矩阵

执行顺序固定：

1. MMM2：VITA Full 与 TarMAC，shared-v2，seed1-3。
2. MMM2：CommFormer、T2MAC、MAPPO，seed1-3。
3. MMM2：核心消融，seed1-3。
4. 3s5z：五个主方法，seed1-3。
5. 6h_vs_8z：五个主方法，seed1-3。
6. 所有最终 checkpoint 做五种冻结评估条件。
7. 主结果稳定后，决定是否增加 GRF。

若 MMM2 上 VITA 相对最强通信 baseline 的三 seed AUC 没有正增益，或 tail-20 平均下降超过 3 个百分点，则停止多地图扩展，先重新审视论文定位；不再增加新模块补结果。

## 7. 消融

全部在 MMM2、shared-v2、10M steps、seed1-3 上运行。

| 消融 | 唯一改变 | 验证问题 |
|---|---|---|
| w/o Temporal Memory | `sender_reputation_mode=instant` | 历史持续性是否必要 |
| w/o Sender Reputation | `sender_reputation_mode=off`，同步关闭 node loss | sender 级风险是否必要 |
| w/o Edge Trust | 关闭 preliminary/final edge 风险；同时关闭依赖 edge 归因的 Recovery | 节点级判断能否替代边级判断 |
| w/o Message Recovery | 保留 node/edge trust 与 gate，只关闭恢复和恢复损失 | 恢复受损链路是否提供净收益 |
| Fixed Threshold | 用校准后的全局阈值替代 receiver-adaptive threshold | 接收者自适应是否必要 |

Fixed Threshold 必须在验证集上匹配 Full 的平均正常消息保留率，避免把不同通信量误认为自适应机制收益。

消融 seed1 先用于工程验收，但 seed2/3 不根据 seed1 效果选择性取消。

## 8. 指标与统计

### 8.1 任务主指标

按优先级报告：

1. `Normalized training AUC`，主样本效率指标。
2. `Tail-20 eval win rate`，主后期稳定性指标。
3. 最终 checkpoint 的 96-episode win rate 与平均 episode return。
4. Tail-10、10点平滑峰值、达到 50% 胜率所需环境步数。
5. 最高单点评估胜率仅作补充，不作为主要结论。

### 8.2 防御机制指标

- Node risk AUROC、F1、precision、recall 和检测延迟。
- Link corruption AUROC、F1、precision、recall。
- Clean message keep ratio。
- Attacked-node message keep ratio。
- Link-damaged message 在恢复前/后的 keep ratio。
- Recovery activation、false recovery、重建 MSE/cosine error。
- 有效候选邻居数、保留邻居数和 gate 分布。
- PGD objective start/end/gain、动作 KL 和动作翻转率。

Node/Link F1 来自训练协议标签，只能解释机制，不能替代胜率和回报。

### 8.3 效率指标

- 训练 FPS 与 wall-clock。
- 单步推理时间。
- 参数量和峰值 GPU memory。
- 实际通信 bytes/agent/step。
- Recovery 激活比例与额外前向开销。

### 8.4 统计规则

- 曲线按 environment steps 对齐，画 mean ± std。
- 表格报告 seed 均值、标准差和 95% hierarchical bootstrap CI。
- 冻结评估按训练 seed和 episode 两层重采样。
- 三个训练 seed 时不使用不可靠的显著性 p-value 作为主要证据。
- 若扩展到五个 seed，再补 paired permutation test，并报告 effect size。
- 所有方法使用相同 seed 列表，不删除失败 seed，不用 best-seed 曲线代替均值。

## 9. 当前可执行入口

运行环境：

```bash
cd /home/jiejie/VITA
export SC2PATH=/home/jiejie/StarCraftII
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

正式训练配置：

- VITA：`configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_shared_operator_v2_comm9_n5.yaml`
- TarMAC：`configs/smac/MMM2/joint_node_link/tarmac_mmm2_joint_node_link_shared_operator_v2_comm9_n5.yaml`

长实验必须在 WSL tmux 中运行。统一模板：

```bash
PYTHONPATH=$(pwd) torchrun --nproc_per_node=1 --master_port=<FREE_PORT> \
  src/main.py \
  --config <CONFIG> \
  --seed <SEED> \
  --log-dir <NEW_RUN_DIR>
```

禁止覆盖已有 run 目录。正式启动前必须保存：

- 实际 YAML 快照。
- Git commit 和 branch。
- 完整启动命令。
- checkpoint 来源。
- 攻击 operator、epsilon 和 seed。

## 10. 下一步

1. 正式 shared_operator_v2 配置与 VITA/TarMAC 100K smoke 已完成。
2. 启动 MMM2 shared-v2 VITA seed1。
3. VITA seed1 完整运行后，同协议启动 TarMAC seed1。
4. 两者完整运行后再启动 seed2/3，不再并行开发新方法。
