# VITA 实验跟踪表

**更新时间**：2026-08-08
**当前分支**：`vita/canonical-full-benchmark`
**代码基准提交**：`33fad30`
**当前方法**：canonical Full VITA
**最终协议**：`shared_operator_v2`，训练使用 Random-L2，冻结压力测试使用 decision-aware L2-PGD

状态：`DONE` 已完成；`RUNNING` 运行中；`TODO` 待开始；`BLOCKED` 缺少公平适配；`DEV-ONLY` 仅开发证据；`CUT` 已退出主线。

## 1. 运行就绪状态

| 检查项 | 状态 | 证据 |
|---|---|---|
| 当前工作树 | DONE | 分支创建后干净 |
| 全量单元测试 | DONE | `184 tests OK` |
| Python/YAML/diff 检查 | DONE | 全部通过 |
| VITA frozen shared-v2 | DONE | Random/PGD 真实 SC2 eval 已运行 |
| TarMAC frozen shared-v2 | DONE | Random/PGD 真实 SC2 eval 已运行 |
| TarMAC 零消息处理 | DONE | 范数保持攻击对全零首帧消息定义为 no-op |
| 正式 shared-v2 训练配置 | TODO | 需由 Full/TarMAC canonical 配置派生 |
| 100K training smoke | TODO | VITA、TarMAC 各一次 |

冻结评估配置：

- VITA：`configs/smac/MMM2/joint_node_link/vita_mmm2_frozen_full_shared_operator_v2_eval_comm9_n5.yaml`
- TarMAC：`configs/smac/MMM2/joint_node_link/tarmac_mmm2_frozen_shared_operator_v2_eval_comm9_n5.yaml`

正式训练配置：

- VITA：`configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_shared_operator_v2_comm9_n5.yaml`
- TarMAC：`configs/smac/MMM2/joint_node_link/tarmac_mmm2_joint_node_link_shared_operator_v2_comm9_n5.yaml`

100K smoke：

- VITA：约 `156 FPS`；node/drop/link-content 攻击均出现；actor/critic 梯度有限。
- TarMAC：约 `272 FPS`；node/drop/link-content 攻击均出现；actor/critic 梯度有限。
- 路径：`runs/MMM2/joint_node_link/shared_operator_v2_smoke/`

## 2. 已完成的 legacy 开发结果

以下结果使用旧 canonical joint protocol，只用于判断方法可学习和模块是否有信号，不能与最终 shared-v2 结果合并。

### 2.1 MMM2 主方法与 TarMAC

| 方法 | Seed | Steps | AUC | Tail-10 | Tail-20 | Smooth-10 max | 状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| VITA Full | 1 | 10M | 0.5803 | 0.8156 | 0.7969 | 0.8406 | DEV-ONLY |
| VITA Full | 2 | 10M | 0.6138 | 0.8469 | 0.8359 | 0.8844 | DEV-ONLY |
| TarMAC | 1 | 10M | 0.4796 | 0.5906 | 0.6406 | 0.6938 | DEV-ONLY |
| TarMAC | 2 | 10M | 0.5714 | 0.7344 | 0.7250 | 0.7781 | DEV-ONLY |

两 seed 均值：

| 方法 | AUC | Tail-10 | Tail-20 |
|---|---:|---:|---:|
| VITA Full | 0.5970 | 0.8313 | 0.8164 |
| TarMAC | 0.5255 | 0.6625 | 0.6828 |

该结果支持继续正式 shared-v2 实验，但不作为最终多 seed 主表。

### 2.2 核心消融 seed1

| 变体 | AUC | Tail-10 | Tail-20 | 结论 | 状态 |
|---|---:|---:|---:|---|---|
| Full | 0.5803 | 0.8156 | 0.7969 | 参考 | DEV-ONLY |
| w/o Recovery | 0.5374 | 0.7688 | 0.7719 | Recovery 有中等正贡献 | DEV-ONLY |
| w/o Temporal Memory | 0.4700 | 0.7563 | 0.7719 | 时序记忆贡献明确 | DEV-ONLY |

### 2.3 Frozen PGD 诊断

R016 使用同一冻结 VITA checkpoint，评估 seed `1001/1002/1003`，每个 32 episodes：

| Attack | Mean win rate | Mean return | Action KL |
|---|---:|---:|---:|
| Random-L2 | 0.8958 | 20.3788 | 1.64e-8 |
| PGD | 0.8021 | 19.7694 | 4.37e-6 |

三个评估 seed 中 PGD 均比 Random-L2 低 `3/32` 局。该结果证明 PGD 是有效压力协议，但只来自一个训练 checkpoint。

新的 seed2001 单次评估中，VITA 的 PGD 胜率偶然高于 Random-L2；因只有 32 episodes 且动作翻转率约 `0.12%`，不覆盖上述三 seed 结果，也不解释为 PGD 提升性能。

## 3. 最终 MMM2 主实验

全部使用 shared-v2 Random-L2 训练、10M steps。

| Run | 方法 | Train seeds | 状态 | 依赖 |
|---|---|---|---|---|
| M1 | VITA Full | 1,2,3 | RUNNING | seed1；启动提交 `177c4ad`；`runs/MMM2/joint_node_link/VITA_recovery_v3_shared_operator_v2/vita_mmm2_joint_node_link_recovery_v3_shared_operator_v2_seed1` |
| M2 | TarMAC | 1,2,3 | TODO | READY；VITA seed1 后启动 |
| M3 | MAPPO/no communication | 1,2,3 | TODO | 统一训练预算 |
| M4 | CommFormer | 1,2,3 | BLOCKED | 统一 local graph 与攻击 hook |
| M5 | T2MAC | 1,2,3 | BLOCKED | 统一 local graph 与攻击 hook |
| M6 | 主图/主表 | 1,2,3 | TODO | M1-M5 |

每个最终 checkpoint 的冻结评估：Clean、Node-only、Link-only、Joint-Random、Joint-PGD；每种条件使用评估 seed `1001/1002/1003`，共 96 episodes。

## 4. 核心消融

全部 MMM2、shared-v2、10M、train seeds `1,2,3`。

| Run | 变体 | 状态 |
|---|---|---|
| A1 | w/o Temporal Memory | TODO |
| A2 | w/o Sender Reputation | TODO |
| A3 | w/o Edge Trust，并关闭依赖 edge 归因的 Recovery | TODO |
| A4 | w/o Message Recovery | TODO |
| A5 | Fixed Global Threshold，匹配 Full 正常消息保留率 | TODO |
| A6 | 消融机制指标与曲线汇总 | TODO |

## 5. 多地图

| Run | 地图 | 方法 | Seeds | 状态 |
|---|---|---|---|---|
| G1 | 3s5z | VITA/TarMAC/MAPPO/CommFormer/T2MAC | 1,2,3 | TODO |
| G2 | 6h_vs_8z | VITA/TarMAC/MAPPO/CommFormer/T2MAC | 1,2,3 | TODO |
| G3 | GRF 3v1 | VITA/TarMAC/MAPPO | 1,2,3 | CONDITIONAL |

只有 MMM2 的 M1-M5 完成且 VITA 相对最强通信 baseline 不退化，才进入 G1/G2。GRF 只在目标明确为 CCF-A且 shared-v2 football 适配完成后运行。

## 6. Baseline 适配检查

| 项目 | TarMAC | CommFormer | T2MAC |
|---|---|---|---|
| 发送后、聚合前攻击点 | DONE | TODO | TODO |
| sender 共享 node direction | DONE | TODO | TODO |
| 有向边独立 link direction | DONE | TODO | TODO |
| drop 与 content 分离 | DONE | TODO | TODO |
| buffer/replay 复用攻击 | DONE | TODO | TODO |
| local graph 对齐 | DONE | TODO | TODO |
| Random-L2 | DONE | TODO | TODO |
| eval-only PGD | DONE | TODO | TODO |
| 1-episode SC2 smoke | DONE | TODO | TODO |
| 100K training smoke | DONE | TODO | TODO |

任何一项未通过，该 baseline 不进入主表。

## 7. 指标产物

每个正式 run 必须保存：

- `train.log`、配置快照、Git commit、启动命令和 checkpoint。
- AUC、tail-10、tail-20、最终 checkpoint win rate/return。
- Node/Link AUROC、F1、检测延迟。
- Clean/attacked-node/link-damaged keep ratio。
- Recovery 激活、错误恢复、重建误差。
- FPS、wall-clock、参数量、显存和通信字节。
- PGD KL、目标增益和动作翻转率。
- seed mean/std、95% hierarchical bootstrap CI。

## 8. 已退出主线

| 方向 | 状态 | 最终处理 |
|---|---|---|
| Top-k、双阈值、风险约束 gate | CUT | 均未超过原始 Soft Gate |
| Beta/evidential topology | CUT | 分类置信度未转化为任务收益 |
| 显式无来源 C/N/L 归因 Stage 3-5 | CUT | 本地异常证据不可稳定辨识 |
| 随机单边消息价值 R006 | CUT | 跨 seed Spearman/AUROC 接近随机 |
| 在线时空摘要与价值路由 R009/R020 | CUT | 机制有效但任务 AUC/胜率未提升 |
| GAN、MI、VIB、PETR | CUT | 不再进入最终方法 |
| Legacy joint attack | DEV-ONLY | 旧结果保留，不进入最终 shared-v2 均值 |

## 9. 当前下一步

1. VITA Full shared-v2 seed1 正在运行，目标10M。
2. 只监控日志增长、有限性、FPS和评估曲线，不中断或并发启动其他10M训练。
3. VITA seed1 完成后启动 TarMAC shared-v2 seed1。
