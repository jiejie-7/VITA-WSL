# VITA 最终实验计划

**更新时间**：2026-08-12
**项目真源**：`/home/jiejie/VITA`
**实验分支**：`vita/legacy-canonical-final`
**当前方法**：canonical Full VITA
**主协议**：legacy joint node-link attack
**主目标**：在节点攻击与链路攻击同时存在时，通过来源分层信任、差异化处理和自适应路由维持多智能体协作。

## 1. 方法冻结

后续不再增加新模型，只允许修复错误、补严格消融和统一实验协议。最终流程固定为：

```text
128维发送消息
-> 时序发送者信誉
-> 节点信任 + 当前接收边信任
-> 节点不可信则隔离
-> 节点可信但链路受损则条件恢复
-> 接收者自适应 Soft Gate
-> Attention 聚合与动作选择
```

核心模块及职责：

| 模块 | 职责 | 论文定位 |
|---|---|---|
| Temporal Sender Reputation | 累积发送者跨时刻异常风险，避免一次链路故障污染节点判断 | 主要机制 |
| Node Trust | 判断发送者是否长期不可信 | 决定隔离 |
| Edge Trust | 判断当前 `sender -> receiver` 链路是否受损 | 决定过滤或恢复 |
| Message Recovery | 只恢复“节点可信、链路受损”的消息 | 辅助机制 |
| Receiver-adaptive Soft Gate | 根据接收者状态连续调节消息通道 | 路由机制 |
| Content Attention | 聚合保留下来的通信内容 | 基础通信模块 |

退出主线：VIB/KL、PETR、counterfactual utility、Top-k、双阈值、风险约束、Beta topology、GAN、MI、显式无来源 C/N/L 归因、时空摘要价值路由和新 PGD Gate。

## 2. 攻击模型

### 2.1 威胁模型

- 攻击者控制通信模块或通信链路，不控制智能体策略、身份、局部观测和 centralized critic。
- 节点攻击以 sender 为单位，在一个 episode 内持续，并影响该 sender 的全部有效出边。
- 链路攻击以有向 `sender -> receiver` 边为单位，可随接收者和时刻变化。
- 节点攻击与链路攻击允许同时作用于同一条消息。
- Observation noise、critic attack 和 stale attack 在主协议中关闭。

### 2.2 主训练协议：legacy

MMM2 标准设置：

| 项目 | 固定值 |
|---|---:|
| 节点攻击率 | `0.2` |
| 链路丢包率 | `0.1` |
| 链路内容扰动率 | `0.1` |
| 节点扰动强度 | 原特征 L2 范数的 `0.2` |
| 链路扰动强度 | 原消息 L2 范数的 `0.2` |
| stale | `0` |
| observation noise | `0` |
| 通信图 | local graph，`range=9`，`max_neighbors=5` |

算子定义：

- 节点内容攻击：将 sender 中间特征沿固定循环置换方向移动，保持相对 L2 扰动有界。
- 链路内容攻击：对被选中的有向边施加独立随机单位方向扰动，并按原消息范数缩放。
- 链路丢包：直接关闭当前接收边；丢包不作为 sender 恶意的直接证据。
- Runner 负责采样攻击 mask，rollout 与 PPO update 复用同一批攻击样本。

选择 legacy 作为主协议的原因是：VITA 在该协议上已有两个完整 seed，并稳定优于 TarMAC；shared-v2 和 heterogeneous 协议没有形成稳定的任务优势。该选择必须诚实说明局限：节点与链路内容扰动形状不同，Trust 可能利用攻击形状，因此论文不能把高 Node/Link F1 表述为“仅靠时空结构完成来源辨识”。

### 2.3 压力与泛化评估

最终 checkpoint 至少评估：

1. Clean。
2. Node-only legacy。
3. Link-only legacy。
4. Standard joint legacy。
5. 强度泛化：节点/链路内容强度 `0.1/0.3`。
6. 未见方向 Random-L2，仅作为跨算子压力测试，不与主训练曲线混合。
7. 5-step decision-aware L2 PGD，仅作为冻结 checkpoint 自适应攻击测试。

canonical Full seed1 与 TarMAC seed1 的冻结 checkpoint 已完成 `3 evaluation seeds x 64 episodes` 测试：legacy 下 VITA/TarMAC 为 `77.08%/66.67%`，Random-L2 高斯方向攻击下为 `79.17%/65.63%`，PGD 下为 `75.52%/64.58%`。这说明同一训练 checkpoint 在三种测试攻击下均保持相对优势，可作为缓解攻击形状捷径质疑的初步证据。

该结果只有一个训练 seed，不能替代多训练 seed；不同攻击算子的扰动标度也不能直接横向比较。PGD 仍只作为附录泛化诊断，不作为主训练协议、主要贡献或经过证明的最坏情况攻击。

## 3. 环境与地图

### 3.1 必跑 SMAC

| 地图 | 通信设置 | 目的 |
|---|---|---|
| `MMM2` | `range=9, max_neighbors=5` | 主图；10 个异质智能体，联合节点链路攻击样本充分 |
| `3s5z` | `range=9, max_neighbors=3` | 较低成本验证可复现性 |
| `6h_vs_8z` | `range=9, max_neighbors=5` | 高难非对称战斗，验证不同任务结构 |

若 `6h_vs_8z` 的 baseline 适配无法公平完成，以 `1c3s5z` 替代。当前不强制增加 SMAC 外环境；只有三张 SMAC 地图结论稳定后，再考虑 GRF `academy_3_vs_1_with_keeper`。

## 4. Baseline

必跑：

- MAPPO/no communication：无通信下界。
- TarMAC：经典 Attention 通信基线，legacy seed1/2 已完成。
- CommFormer：学习通信拓扑基线。
- T2MAC：可信伙伴选择与证据融合基线。
- VITA Full：主方法。

可选：

- MAGIC：仅在 CommFormer 不能稳定复现时替补。
- ADMAC：作为最相关工作与攻击设计参考；没有官方 SMAC 实现，不做不公平重实现。
- MASIA：优先级低于 T2MAC 和 CommFormer。

公平性要求：相同地图、local graph、训练步数、seed、评估频率、攻击 mask 采样和攻击位置；不向 baseline 提供攻击标签、安全链路或额外全局信息。

## 5. 消融

所有消融使用 MMM2 legacy、10M steps，并与 Full 共享除目标模块外的全部参数。

| 消融 | 唯一语义变化 | 配置 |
|---|---|---|
| w/o Temporal Memory | 保留即时 Node Trust，移除历史信誉 | `vita_mmm2_joint_node_link_recovery_v3_wotemporalreputation_comm9_n5.yaml` |
| w/o Sender Reputation | 关闭节点门控、节点监督和节点后验条件化，只保留 Edge Trust | `vita_mmm2_joint_node_link_recovery_v3_wosenderreputation_comm9_n5.yaml` |
| w/o Edge Trust | 关闭 preliminary/final Edge Trust 及其损失，并关闭依赖边归因的 Recovery | `vita_mmm2_joint_node_link_recovery_v3_woedgetrust_comm9_n5.yaml` |
| w/o Message Recovery | 保留 Node/Edge Trust 和 Gate，只关闭恢复及恢复损失 | `vita_mmm2_joint_node_link_recovery_v3_worecovery_comm9_n5.yaml` |
| Fixed Threshold | 以匹配 Full 正常消息保留率的全局阈值替代接收者自适应阈值 | 校准后生成 |

w/o Edge Trust 使用独立 `enable_edge_trust=false` 开关，确保 preliminary edge 对时序信誉的降权、final edge gate 和 edge loss 同时退出，不能只把损失权重设为零。

## 6. Seed、预算与顺序

- 正式训练 seed：`1,2,3`。
- 每个正式训练：`10M environment steps`。
- 评估间隔：`25 updates`；每次 `32 episodes`。
- 冻结 checkpoint 泛化评估 seed：`1101,1102,1103`，每个 `64 episodes`；它们只重复环境随机性，不等于三个训练 seed。
- 不依据中期曲线删除正式 seed。

执行顺序：

1. 代码全量测试、两个新消融的 100K smoke 和 canonical checkpoint 攻击泛化评估均已完成。
2. 运行 w/o Sender Reputation seed1 和 w/o Edge Trust seed1。
3. 补 VITA Full seed3 与 TarMAC seed3。
4. 若两个新消融具有明确机制差异，再补全部核心消融 seed2/3。
5. 完成 MMM2 的 MAPPO、CommFormer、T2MAC 三 seed。
6. MMM2 主结论稳定后再进入 `3s5z` 和 `6h_vs_8z`。
7. 方法、协议和消融矩阵至此冻结，不再根据单次结果增加模块。

## 7. 指标与统计

任务主指标：

- Normalized training AUC。
- Tail-20 和 Tail-10 eval win rate。
- 最终 checkpoint 的 win rate 与 episode return。
- Smooth-10 max、达到 50% 胜率所需环境步数。

机制指标：

- Node/Link AUROC、F1、precision、recall。
- Clean message keep ratio。
- Attacked-node message leakage ratio。
- Recoverable-link keep/recovery ratio。
- Recovery 重建误差、激活率和错误激活率。
- 有效邻居数、保留邻居数、Gate 分布。

效率指标：

- FPS、wall-clock、单步推理时间。
- 参数量、峰值显存。
- 实际通信字节与 Recovery 额外开销。

统计规则：

- 曲线按 environment steps 对齐，报告 mean ± std。
- 表格报告 seed mean/std 和 95% hierarchical bootstrap CI。
- 三 seed 不以不稳定 p-value 作为主要证据。
- 不删除失败 seed，不用 best seed 代替均值。

## 8. 论文边界

当前路线的创新性定位是“来源分层的差异化鲁棒通信”，不是新的通用攻击检测理论。论文主张应限制为：

> 利用发送者长期风险与接收边瞬时风险，将联合通信异常转化为节点隔离、链路恢复和接收者自适应路由。

必须公开的限制：

- legacy 节点与链路内容攻击形状不同，存在可学习捷径。
- 高 Node/Link F1 只能作为机制解释，不能替代胜率和跨算子泛化。
- degree-1、协同链路攻击和首帧攻击不保证可准确归因。
- Recovery 是有正向消融证据的辅助模块，不单独宣称为主要创新。
