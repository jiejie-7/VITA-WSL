# VITA 当前实验计划

**更新时间**：2026-08-31
**项目真源**：`/home/jiejie/VITA`
**当前分支**：`vita/legacy-canonical-final`
**冻结方法**：canonical Full VITA
**主协议**：legacy Primary joint node-link attack

## 1. 当前论文问题

VITA 研究多智能体通信在节点攻击和通信链路攻击同时存在时的鲁棒协作。当前方法不再增加新模块，固定流程为：

```text
128维通信消息
-> 时序发送者信誉
-> 节点信任与接收边信任
-> 节点不可信：隔离
-> 节点可信但链路受损：条件消息恢复
-> 接收者自适应 Soft Gate
-> Content Attention 聚合与动作选择
```

论文只主张以下三点：

1. 用时序发送者信誉区分持续的节点风险与瞬时链路异常。
2. 根据异常来源分别执行节点隔离、链路过滤或条件恢复。
3. 使用接收者自适应软路由，在保留正常通信和抑制恶意通信之间取得平衡。

## 2. 主攻击协议

主训练与主测试统一采用 legacy Primary joint node-link attack：

| 项目 | 设置 |
|---|---:|
| 节点攻击率 | `0.3` |
| 链路丢包率 | `0.15` |
| 链路内容扰动率 | `0.15` |
| 节点/链路内容扰动强度 | 原特征 L2 范数的 `0.3` |
| stale / observation noise | `0` |
| VITA 通信图 | local graph，`comm_sight_range=9`；`MMM2 max_neighbors=5`，`3s5z max_neighbors=3` |

- 旧 `0.2/0.1/0.1`、扰动强度 `0.2` 的协议统一称为 Nominal，只保留为历史诊断或附录结果，不与 Primary 主表直接合并。
- 节点攻击作用于 sender，并在 episode 内持续影响其有效出边。
- 链路攻击作用于有向 `sender -> receiver` 边，可随接收者和时刻变化。
- 丢包只作为链路可用性问题，不直接提高 sender 风险。
- 主结果、消融和主要 baseline 必须共享攻击率、训练预算、seed 与评估频率。
- 通信拓扑属于方法设计：VITA 使用 local graph；TarMAC、MAIC 等 baseline 保留其官方原生拓扑并明确报告，不为迎合 VITA 强行限制为 local graph。

局限必须明确：legacy 节点和链路内容扰动形状不同，Trust 可能利用攻击形状。Node/Edge F1 只作为机制指标，不能被表述为无条件来源辨识。

### 2.1 攻击泛化测试

攻击泛化不与所有地图、baseline 和 seed 做全组合，也不为每种攻击重新训练。主方法和 baseline 仍在 legacy Primary 协议下训练，只在代表性地图 `MMM2` 上对冻结 checkpoint 统一评估：

1. Legacy Primary joint node-link：主训练与主评价协议。
2. Gaussian：随机高斯内容扰动。
3. PGD：针对通信消息的自适应白盒攻击。
4. Burst：训练期未见的连续链路故障，只作为泛化压力测试。

正文用一张攻击强度曲线汇总，横轴为攻击强度，纵轴为胜率；Burst 可放附录。只有冻结模型在 PGD 下完全失效时，才讨论对抗训练，不预先扩展新的训练矩阵。

## 3. 环境与地图

### 3.1 SMAC 主实验

正式论文覆盖三张 SMAC 地图：

| 地图 | 当前基础 | 作用 |
|---|---|---|
| `MMM2` | 主配置、Full/TarMAC 多 seed 和 seed1 消融已完成 | 主要困难异构场景 |
| `3s5z` | VITA、TarMAC、CommFormer 和 joint 配置已存在 | 标准混合兵种场景 |
| `1c3s5z` | VITA/TarMAC joint 配置已存在 | 较简单异构场景，检查方法不会只在难图有效 |

同一地图内所有方法使用相同训练预算。预算由地图级 clean pilot 统一确定，不能按单个方法的中期结果提前停止。`6h_vs_8z` 只保留为候选压力地图，不进入当前必做主表，避免地图与攻击组合无限扩张。

### 3.2 Traffic Junction

Traffic Junction（TJ）作为 SMAC 外的通信协作环境，当前尚未接入 VITA。SMAC 主结果稳定后再实施：

1. 先接入 `medium`，完成 clean 与 legacy joint attack smoke。
2. `medium`（10 agents）验证跨环境有效性，`hard`（20 agents）验证通信规模扩展性。
3. `medium` 和 `hard` 都作为正式设置，使用 seed `1,2,3`。
4. 不运行 `easy`，也不在 TJ 重复 Gaussian、PGD 和 Burst 攻击扫描。
5. 节点/链路攻击语义和统计口径必须与 SMAC 保持一致或明确说明差异。

TJ 是跨环境验证，不允许反向修改已经冻结的 VITA 方法。若 `hard` smoke 无法稳定运行，先记录工程原因再决定降为附录，不能因中期结果不理想选择性删除。

## 4. Baseline

环境与 baseline 矩阵固定为：

| 环境 | 主方法与 baseline |
|---|---|
| SMAC `MMM2`、`3s5z`、`1c3s5z` | VITA、CommFormer、TarMAC+QMIX、MAIC+QMIX、MASIA |
| TJ `medium`、`hard` | VITA、MAGIC、MASIA、TarMAC-IC3Net |

SMAC 中，MAPPO/no communication 作为训练器与通信必要性控制组单独报告。已有 TarMAC-MAPPO 四 seed 结果作为同训练器参考保留，但不再继续为其扩地图；TarMAC-MAPPO 与公开语义的 TarMAC+QMIX 必须分开标注。

TJ 不强制复用全部 SMAC baseline：

- MAGIC 使用官方支持的 TJ 实现，不移植到 SMAC。
- TJ 中的 TarMAC 使用 MAGIC 官方 baseline 提供的 TarMAC-IC3Net；当前没有现成的 TarMAC+QMIX TJ 实现。
- MASIA 同时覆盖 SMAC 和 TJ，承担跨环境连接基线，但必须先通过官方实现 smoke 和攻击接口检查。
- 不把 TarMAC+QMIX 与 TarMAC-IC3Net 合并统计或描述成同一实现。

## 5. 消融

消融集合已经冻结，只在 MMM2 legacy 协议下补多 seed：

| 消融 | 唯一变化 |
|---|---|
| w/o Temporal Memory | 保留即时 Node Trust，移除历史信誉 |
| w/o Sender Reputation | 移除节点信誉、节点门控和对应监督 |
| w/o Edge Trust | 移除边信任及其损失，并关闭依赖边归因的 Recovery |
| w/o Message Recovery | 保留 Node/Edge Trust 与 Gate，只关闭恢复及恢复损失 |

四项 seed1 均已完成 10M。后续只补 seed2/3，并报告与相同 seed Full 的配对差值。

## 6. Seed、预算与统计

- 正式训练最低使用 seed `1,2,3`；已有 seed4 的方法保留并报告，但不选择性删除。
- MMM2 正式预算为 `10M environment steps`。
- 其他地图预算先通过统一 clean pilot 冻结，再对全部方法保持一致。
- 曲线按 environment steps 对齐，报告 mean、std 和每个 seed 原始结果。
- 主指标：训练胜率 AUC、Tail-10/20、最终 checkpoint 胜率、首次非零胜率。
- 机制指标：Node/Edge precision、recall、F1，正常/恶意消息保留率，恢复率与恢复误差。
- 效率指标只保留 FPS、推理时间和实际通信量，不继续扩展低价值日志。

三 seed 的 p-value 不作为主要证据；结论以跨 seed 一致性、均值差异和置信区间为主。

## 7. 当前执行顺序

1. 运行 VITA `3s5z` Primary seed1 至 5M，在约 3M 处只读检查学习曲线，不中断训练。
2. 运行 TarMAC+QMIX `3s5z` Primary seed1，相同预算下与 VITA 配对比较；旧 MMM2 Nominal 任务保持暂停。
3. Primary 配对结果成立后，再冻结其他地图和 baseline 的 Primary 配置、预算与评估频率。
4. 接入 MAIC 的相同攻击协议，先完成 clean 与 100K attack smoke，再运行 `MMM2` 正式实验。
5. 将服务器上的 CommFormer 日志同步到 WSL，并区分 Nominal 历史结果与新的 Primary 主结果。
6. 完成 `3s5z`、`1c3s5z` 三 seed 主表实验，不扩展新的 SMAC 地图。
7. 在 `MMM2` 冻结 checkpoint 上统一做 Primary、Gaussian、PGD 和 Burst 攻击泛化评价，不重新训练全组合。
8. 接入 Traffic Junction medium/hard；正式比较 VITA、MAGIC、MASIA 和 TarMAC-IC3Net，全部使用 Primary 主协议与 seed `1,2,3`。
9. 实验与论文写作并行进行，不再等待全部实验结束后才开始写作。
