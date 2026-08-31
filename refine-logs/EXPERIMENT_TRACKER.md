# VITA 当前实验跟踪表

**更新时间**：2026-08-31
**当前分支**：`vita/legacy-canonical-final`
**冻结方法**：canonical Full VITA
**主协议**：legacy Primary joint node-link attack

状态：`DONE` 已完成；`RUNNING` 运行中；`TODO` 待开始；`BLOCKED` 需要先解决公平配置或代码接入；`PAUSED` 当前不进入必做队列。

## 1. 当前状态

| 检查项 | 状态 | 说明 |
|---|---|---|
| canonical VITA 方法 | DONE | Full 前向与主配置冻结，不再增加模块 |
| MMM2 VITA Full | DONE | seed1–4 均完成 10M |
| MMM2 TarMAC-MAPPO | DONE | seed1–4 均完成 10M |
| 四项核心消融 | DONE | seed1 均完成 10M |
| 消融多 seed | TODO | 补 seed2/3，不增加新消融 |
| CommFormer 正式日志 | BLOCKED | 外部服务器结果尚未同步到 WSL 真源，暂不进入正式统计 |
| TarMAC+QMIX 3s5z clean | DONE | 当前 PyMARL 对齐版完成 3M，末段测试胜率约 95%；旧 10M 适配结果已被该版本取代 |
| VITA 3s5z Primary | RUNNING | seed1 按 5M 上限运行；约 3M 时只读检查，不中断 |
| TarMAC+QMIX joint attack | PAUSED | controller、parallel runner 和 replay 已接通；旧 MMM2 Nominal seed1 任务保持暂停，等待 3s5z Primary 配对实验 |
| MAIC | TODO | 官方仓库已在 WSL，尚未完成环境验证和攻击接入 |
| MASIA | TODO | 官方代码尚未引入；计划用于 SMAC 与 TJ 的跨环境连接基线 |
| Traffic Junction | TODO | MAGIC 代码已在 WSL；VITA/TJ 与攻击接口尚未接入 |
| 单元测试 | DONE | 最近一次全量验证为 193 tests；下一轮 VITA 正式实验前需重跑 |

当前运行：

```text
/home/jiejie/VITA/runs/3s5z/joint_node_link/VITA_recovery_v3_primary/
vita_3s5z_joint_node_link_recovery_v3_primary_seed1/vita/train.log
```

最近完成的 TarMAC+QMIX clean 日志：

```text
/home/jiejie/VITA/external/NDQ/results/compat_logs/
tar_qmix_pymarl_parallel_clean_3m_seed1.log
```

## 2. MMM2 Legacy 主结果

### 2.1 VITA Full 与 TarMAC-MAPPO

所有结果均为 10M，指标由 WSL `train.log` 按项目统一脚本重新计算。

| 方法 | Seed | AUC | Tail-10 | Tail-20 | Smooth-10 max |
|---|---:|---:|---:|---:|---:|
| VITA Full | 1 | 0.5803 | 0.8156 | 0.7969 | 0.8406 |
| VITA Full | 2 | 0.6138 | 0.8469 | 0.8359 | 0.8844 |
| VITA Full | 3 | 0.5166 | 0.7312 | 0.7578 | 0.7937 |
| VITA Full | 4 | 0.6444 | 0.8969 | 0.8625 | 0.8969 |
| TarMAC-MAPPO | 1 | 0.4796 | 0.5906 | 0.6406 | 0.6937 |
| TarMAC-MAPPO | 2 | 0.5714 | 0.7344 | 0.7250 | 0.7781 |
| TarMAC-MAPPO | 3 | 0.5626 | 0.7969 | 0.8281 | 0.8719 |
| TarMAC-MAPPO | 4 | 0.6197 | 0.8625 | 0.8344 | 0.8750 |

四 seed 均值：

| 方法 | AUC | Tail-10 | Tail-20 |
|---|---:|---:|---:|
| VITA Full | 0.5888 | 0.8227 | 0.8133 |
| TarMAC-MAPPO | 0.5583 | 0.7461 | 0.7570 |
| VITA - TarMAC | +0.0305 | +0.0766 | +0.0563 |

当前结论：VITA 的四 seed 平均 AUC 和尾段胜率更高，但 seed3/4 的优势明显小于 seed1/2。论文应报告完整均值与方差，不能只展示优势最大的 seed。

### 2.2 核心消融 seed1

| 变体 | AUC | Tail-10 | Tail-20 | 相对 Full AUC |
|---|---:|---:|---:|---:|
| Full | 0.5803 | 0.8156 | 0.7969 | - |
| w/o Message Recovery | 0.5374 | 0.7688 | 0.7719 | -0.0429 |
| w/o Temporal Memory | 0.4700 | 0.7562 | 0.7719 | -0.1103 |
| w/o Sender Reputation | 0.3940 | 0.7719 | 0.7703 | -0.1863 |
| w/o Edge Trust | 0.4516 | 0.6937 | 0.7094 | -0.1287 |

seed1 已证明四个模块均有正向贡献，其中 Sender Reputation、Edge Trust 和 Temporal Memory 的 AUC 差异较大，Recovery 为中等贡献。该结论仍需 seed2/3；不再新增消融类型。

核心配置：

- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml`
- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_wotemporalreputation_comm9_n5.yaml`
- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_wosenderreputation_comm9_n5.yaml`
- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_woedgetrust_comm9_n5.yaml`
- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_worecovery_comm9_n5.yaml`

## 3. 当前 TarMAC+QMIX 状态

已完成的适配：

- 保留 `runner=parallel`、`batch_size_run=8`。
- 每轮并行采集后执行 `updates_per_collect=8` 次独立 replay 更新。
- QMixer 使用官方两层 HyperNetwork：`hypernet_layers=2`、`hypernet_embed=64`。
- TarMAC 使用普通 `q_learner`，不启用 NDQ 的额外分布式损失。

100K 健康检查：

| 方法 | 最近测试胜率 | loss | grad norm | 用时 |
|---|---:|---:|---:|---:|
| QMIX | 0.0781 | 0.0660 | 1.1449 | 约 4分16秒 |
| TarMAC+QMIX | 0.0859 | 0.0558 | 1.0810 | 约 5分53秒 |

两组均无 NaN/Traceback。当前 PyMARL 对齐版 3M clean 运行已完成，末段测试胜率约 `0.95`，说明 TarMAC+QMIX 可以正常学习。

Legacy joint attack 已完成接线与验证：

- episode 内持续的节点攻击 mask；
- 每步独立的链路 drop/perturb mask；
- 攻击 mask 与随机方向种子写入 EpisodeBatch，固定方向库按种子重建扰动；
- rollout、replay online forward 和 target forward 复用同一攻击样本；
- `0.2` 节点率、`0.1` 丢包率、`0.1` 链路扰动率和 `0.2` 相对强度与 VITA legacy 配置对齐。

100K smoke 于 2026-08-30 完成，用时约 12分27秒；最后 loss 为 `0.0231`、grad norm 为 `0.6791`，无 NaN、Traceback 或 OOM。MMM2 10M seed1 已在 `vita:tarmac-qmix-jnl10m` 启动。

Smoke 日志：

```text
/home/jiejie/VITA/external/NDQ/results/compat_logs/
tarmac_qmix_mmm2_legacy_jnl_smoke100k_seed1.log
```

## 4. 地图与环境进度

| 环境/地图 | 配置基础 | 正式多 seed | 当前处理 |
|---|---|---|---|
| SMAC `MMM2` | VITA与历史结果完整 | 部分完成 | 补消融 seed2/3、同步CommFormer、接入TarMAC+QMIX和MAIC |
| SMAC `3s5z` | VITA/TarMAC/CommFormer/joint 配置已有 | TODO | TarMAC+QMIX clean 语义已验证，下一步冻结攻击配置 |
| SMAC `1c3s5z` | VITA/TarMAC joint 配置已有 | TODO | 作为第三张图 |
| SMAC `6h_vs_8z` | VITA/MAPPO/joint 配置已有 | PAUSED | 只作为候选压力地图，不进入当前必做主表 |
| Traffic Junction `medium` | MAGIC 代码已有 | TODO | 正式跨环境场景，VITA/MAGIC/MASIA/TarMAC-IC3Net，seed1/2/3 |
| Traffic Junction `hard` | MAGIC 代码已有 | TODO | 正式规模扩展场景，20 agents；只跑legacy主协议与seed1/2/3 |


### 4.1 正式环境与 baseline

| 环境 | 方法 |
|---|---|
| SMAC `MMM2`、`3s5z`、`1c3s5z` | VITA、CommFormer、TarMAC+QMIX、MAIC+QMIX、MASIA |
| TJ `medium`、`hard` | VITA、MAGIC、MASIA、TarMAC-IC3Net |

TarMAC+QMIX 与 TarMAC-IC3Net 属于不同训练实现，必须按环境分别标注，不能合并统计。TJ 不运行额外攻击泛化矩阵，只使用 legacy 主协议。

## 5. 攻击泛化矩阵

攻击泛化只在 `MMM2` 对冻结 checkpoint 评价，不重新训练所有组合：

| 攻击 | 用途 | 是否重新训练 |
|---|---|---|
| Legacy Primary joint node-link | 主训练、主结果 | 是 |
| Gaussian | 随机扰动泛化 | 否 |
| PGD | 自适应白盒压力测试 | 否 |
| Burst link failure | 未见连续故障，优先放附录 | 否 |

正文只绘制一张攻击强度曲线。若 PGD 下完全失效，再单独决定是否增加对抗训练，不提前扩大实验矩阵。

## 6. 当前实验队列

| 顺序 | 实验 | Seeds | 状态 |
|---:|---|---|---|
| 1 | VITA `3s5z` Primary 5M；约 3M 只读检查 | 1 | RUNNING |
| 2 | TarMAC+QMIX `3s5z` Primary 同预算配对实验 | 1 | TODO |
| 3 | 冻结其他地图与 baseline 的 Primary 配置 | - | TODO |
| 4 | MAIC clean/attack smoke 与 `MMM2` 正式实验 | 1,2,3 | TODO |
| 5 | MMM2 四项消融补多 seed | 2,3 | TODO |
| 6 | 同步并验证 CommFormer 日志，区分 Nominal 与 Primary | 1,2,3 | BLOCKED |
| 7 | `3s5z`、`1c3s5z` Primary 主表 | 1,2,3 | TODO |
| 8 | MMM2 冻结 checkpoint 攻击泛化评价 | 1,2,3 | TODO |
| 9 | Traffic Junction medium/hard 接入与主表 | 1,2,3 | TODO |

执行原则：当前方法、攻击协议和消融集合保持冻结；只允许修复明确错误、统一 baseline 接口和补齐实验统计。
