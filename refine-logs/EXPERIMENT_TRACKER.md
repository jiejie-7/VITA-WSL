# VITA 实验跟踪表

**更新时间**：2026-08-01
**当前主线**：R009 paired pilot 已失败并停止扩展；时空来源路由虽显著降低攻击消息泄漏，但任务 AUC 低于同预算 control，下一步回到 canonical Full 路线
**攻击协议**：R006 使用范数保持、精确弦长 `0.2` 的 shared_operator_v2；node 整局持续且影响全部出边，link 按边/时刻独立，drop 单独处理；旧结果均标记为 legacy

状态说明：

- `DONE`：已完整跑完并核对。
- `RUNNING`：正在运行，以最新日志为准。
- `PARTIAL`：可作诊断，但未达到预定训练预算。
- `CHECK`：需要进一步分析或决定是否重跑。
- `TODO`：尚未开始。
- `CONDITIONAL`：高优先级实验通过后再做。
- `CUT`：已从当前主线移除。
- `FAILED`：已完成有界诊断并触发预设失败/停止条件，不再扩大实验。

## A. 协议与实现

| Run ID | 目的 | 系统/变体 | Seed | 状态 | 证据/下一步 |
|---|---|---|---:|---|---|
| JNL-000 | 联合攻击协议实现 | VITA/TarMAC 共用 runner | - | DONE | 已验证持续 sender attack、独立 edge drop/perturb、buffer 复用攻击 mask/delta |
| JNL-001 | VITA 前向/反向 smoke | VITA Full | 1 | DONE | 配置映射、循环前向、PPO backward、攻击/恢复/门控梯度均已检查 |
| JNL-002 | TarMAC 公平攻击 smoke | TarMAC | 1 | DONE | 攻击预算、通信范围、邻居数、消息维度、步数和评估频率已对齐 |

## B. MMM2 主结果

| Run ID | 目的 | 系统/变体 | Seed | 状态 | 结果/路径 |
|---|---|---|---:|---|---|
| JNL-101 | 主方法 seed1 | VITA Full Recovery V3 | 1 | DONE | 10M；max `0.96875`；tail-10 `0.815625`；AUC `0.5803`；`runs/MMM2/joint_node_link/VITA_recovery_v3/vita_mmm2_joint_node_link_recovery_v3_seed1/vita` |
| JNL-102 | 公平显式通信 baseline | TarMAC | 1 | DONE | 10M；max `0.90625`；tail-10 `0.590625`；AUC `0.4796`；`runs/MMM2/joint_node_link/TarMAC/tarmac_mmm2_joint_node_link_n0p2_drop0p1_perturb0p1_seed1/rtarmac` |
| JNL-103 | 主方法复现 | VITA Full Recovery V3 | 2 | TODO | 派生 YAML `seed: 2`，使用新 run 目录 |
| JNL-104 | 主方法复现 | VITA Full Recovery V3 | 3 | TODO | 派生 YAML `seed: 3`，使用新 run 目录 |
| JNL-105 | Baseline 复现 | TarMAC | 2 | TODO | 与 JNL-102 使用相同协议 |
| JNL-106 | Baseline 复现 | TarMAC | 3 | TODO | 与 JNL-102 使用相同协议 |
| JNL-107 | 主图和主表 | VITA Full vs TarMAC | 1-3 | TODO | JNL-103-106 完成后画 mean/std，并统计 tail-10、tail-20、AUC、首次非零步数 |

## C. 核心消融

| Run ID | 目的 | 系统/变体 | Seed | 状态 | 结果/决策门槛 |
|---|---|---|---:|---|---|
| JNL-201 | 验证 learned recovery | VITA w/o Message Recovery | 1 | DONE | 10M；tail-10 `0.76875` vs Full `0.815625`；tail-20 `0.771875` vs Full `0.796875`；AUC `0.5374` vs Full `0.5803`；支持学习效率和较温和的后期增益 |
| JNL-202 | 验证持续 sender 建模 | VITA w/o Temporal Sender Reputation | 1 | TODO | **当前下一实验**；`sender_reputation_mode: instant`，不读写历史 prior；其余 node/edge trust、recovery、adaptive gate 与 Full 对齐 |
| JNL-203 | 验证 pairwise edge 建模 | VITA w/o Edge Trust / single-level trust | 1 | TODO | JNL-202 后再定义；必须保留 node supervision 和攻击协议 |
| JNL-204 | 验证接收者自适应 | VITA fixed/global threshold | 1 | TODO | 与 receiver-adaptive soft threshold 对比；不要把 hard top-k 混成同一个消融 |
| JNL-205 | 排除“只是恢复更多边” | Simple imputation/reopen | 1 | CONDITIONAL | 在恢复边数量匹配下比较 learned recovery 与 zero/mean/context-only imputation |

JNL-201 路径：

`runs/MMM2/joint_node_link/VITA_recovery_v3/ablation/vita_mmm2_joint_node_link_recovery_v3_worecovery_seed1/vita`

## D. 攻击来源拆分

| Run ID | 目的 | 系统/变体 | Seed | 状态 | 配置 |
|---|---|---|---:|---|---|
| JNL-301 | 只验证 sender compromise | VITA Full node-only | 1 | TODO | node `0.2`；edge drop/perturb `0` |
| JNL-302 | 只验证 link damage | VITA Full edge-only | 1 | TODO | node `0`；edge drop `0.1`；perturb `0.1` |
| JNL-303 | Joint reference | VITA Full joint | 1 | DONE | 即 JNL-101 |
| JNL-304 | 模块分工总结 | Full 与关键消融 | 1 | TODO | 验证时序信誉主要解决 node attack，edge trust/recovery 主要解决 link attack |

## E. 控制实验与泛化

| Run ID | 目的 | 系统/变体 | Seed | 状态 | 决策门槛 |
|---|---|---|---:|---|---|
| JNL-401 | Clean 性能控制 | VITA Full clean | 1 | TODO | 确认鲁棒模块不会破坏 clean 学习 |
| JNL-402 | Clean baseline 控制 | TarMAC clean | 1 | TODO | 与当前 TarMAC 保持架构和训练预算一致 |
| JNL-403 | 通信开销分析 | Full/消融/TarMAC | 1-3 | TODO | 报告候选/保留邻居、receiver keep rate 和有效边数 |
| JNL-404 | 未见攻击强度 | VITA/TarMAC | 1-3 | CONDITIONAL | 主结果完成后改变 node/link budget 和 perturb scale |
| JNL-405 | 未见攻击模式 | VITA/TarMAC | 1-3 | CONDITIONAL | 改变扰动方向或类型；当前 F1 接近1，因此该实验必要 |
| JNL-406 | Stale 压力测试 | VITA/TarMAC | 1-3 | CONDITIONAL | 当前 drop+perturb 协议完成后再加 |
| JNL-407 | 第二张 SMAC 地图 | VITA/TarMAC/可用 baseline | 1-3 | CONDITIONAL | 优先低成本 `3s5z` 或高异质 `1c3s5z` |
| JNL-408 | 增加 SMAC 通信 baseline | 待定 | 1-3 | CONDITIONAL | 必须可稳定复现 SMAC，且攻击路径可公平对齐 |

## F. 当前配置

| 变体 | 配置文件 |
|---|---|
| VITA Full（canonical） | `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml` |
| VITA Full（legacy compatibility） | `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_v2_comm9_n5.yaml` |
| TarMAC | `configs/smac/MMM2/joint_node_link/tarmac_mmm2_joint_node_link_v2_comm9_n5.yaml` |
| VITA w/o Recovery | `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_worecovery_comm9_n5.yaml` |
| VITA w/o Temporal Reputation | `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_wotemporalreputation_comm9_n5.yaml` |

## G. 当前执行队列

1. 阶段一 `shared_operator_v1` 已完成并通过验收。
2. 阶段二 `PersistentTransientFactorGraph` 离线结构可辨识性诊断已完成并通过验收。
3. 阶段三本地 GRU 学生蒸馏已完成并通过验收。
4. 阶段四使用真实 128 维消息完成 smoke 和 64/32/3x32 episode 中型诊断；Temporal C AUROC `0.4985`，来源 AUROC `0.5079`，未通过。
5. Norm-only 在 seen 上达到 C/来源 AUROC `0.9891/0.9332`，但 norm-matched 后降至 `0.5065/0.5099`，确认属于范数捷径。
6. 已停止阶段四，不扩大到 3x256，不接入 Recovery/Attention/PPO，不创建成功方法提交；下一步需要重新定义可观测性假设，而不是继续调 detector。
7. 阶段五完成范数保持 shared_operator_v2、随机 onset、clean predictor 和 predictive residual；predictor 验证 MSE `1.55e-5`。
8. Stage 5 predictive residual 的 C/来源 AUROC 为 `0.6288/0.5585`，低于 time-only 的 `0.6399/0.5834`；clean FPR `45.74%`，未通过。
9. 已停止阶段五，不扩大到 3x256，不接入 RL。随机 onset 带来时间先验，持续攻击又会污染 predictor 历史，必须重新定义可观测锚点。
10. JNL-R006 已完成冻结 Full 的随机单边反事实价值诊断：三个 seed 各 32 episodes，只增加一次批量 masked forward，参数哈希保持不变。
11. R006 使用真实 centralized observation、独立 recurrent critic state 和标准化 GAE 后，recurrent value 三 seed 平均 Spearman/AUROC 为 `-0.01912/0.49112`，低于门槛 `0.25/0.65`；旧代理结果只作审计保留。
12. 已按硬门控停止 R007 分布式摘要和 R008 RL 路由实现；不再修补该价值标签，下一步回到 canonical Full 的多 seed、核心消融和强 baseline。
13. R006 实现审计确认原标签尺度存在缺陷：512 样本原尺度/缩放后过拟合 Spearman 为 `0.04079/0.66619`；但 sender-aware GRU 跨 seed Spearman/AUROC 仍仅 `-0.00148/0.49583`。
14. Attention 与绝对干预影响 Spearman 为 `0.10807`，高/低 Attention 四分位平均影响比约 `127.24`；屏蔽索引有效，但价值信号高度稀疏重尾。停止决定不变。
15. F0/F1 验证了 clean sender 消息在不同 receiver 间完全一致；Oracle 残差的共模-差模来源 AUROC 为 `0.98725`，证明该结构在有可靠异常证据时可用。
16. F2 证明 predictor history 污染是主要瓶颈：不隔离/Oracle 隔离的来源 AUROC 为 `0.91535/0.96531`。
17. F3a 使用干净数据 p99 残差阈值进行无标签自隔离，来源 AUROC `0.97178`，但正常节点错误隔离率 `26.53%`、检测延迟 `3.76` 步，未通过。
18. F3b 初次墙钟延迟为 `4.64` 步，但该口径把 sender 不在通信图、没有消息可过滤的时间也计为延迟。按首次可见攻击消息重算后，检测率 `99.38%`、平均延迟 `0.41` 步、检测前暴露 `0.39` 条；onset 后第 0/1/2 步恶意消息可用度上界为 `24.8%/9.4%/2.7%`。
19. 使用独立攻击随机种子确认后，可见攻击检测率 `98.79%`、平均延迟 `0.33` 步、检测前暴露 `0.30` 条、错误隔离率 `2.21%`，且旧墙钟延迟也为 `2.00` 步。F3b 离线上界通过；下一步只做延迟、量化且受攻击摘要验证。
20. F3c 真实分布式摘要将来源 AUROC 从本地时序的 `0.89740` 提高到 `0.96869`，错误隔离从 `12.22%` 降至 `2.37%`，相对打乱摘要高 `0.32040`，开销 `5.33 bytes/agent/step`。相对本地增量 `0.07129 < 0.10`、检测率 `93.92% < 95%`，因此不视为最终成功；但按效应量、负对照和开销改判为 `CONDITIONAL`，只允许最小冻结在线验证。
21. 在线 eval-only 接入已完成：162 项测试通过；canonical Full actor 与冻结 clean predictor 可兼容加载；两次 1-episode SC2 smoke 均退出码 `0`。第二次 smoke 的摘要开销为 `4.984 bytes/agent/step`（原消息的 `0.973%`）；2,171 条可见边的方向性诊断来源/节点/干净节点链路 AUROC 为 `0.9952/0.9955/0.9243`，正常误隔离 `2.36%`。单 episode 胜率不作结论；下一步固定为 32-episode paired frozen evaluation。
22. 32-episode paired frozen evaluation 已完成：online/control 胜率均为 `0.78125`，平均 episode reward 为 `19.6108/19.4496`；online 摘要开销 `6.088 bytes/agent/step`（`1.189%`）。同一首个捕获 episode 中，online/control 的节点攻击消息保留权重为 `5.90%/99.24%`；online 正常消息保留 `96.90%`、可信节点链路受损消息保留 `94.66%`。结论是过滤机制生效且冻结任务性能未退化，但尚无胜率增益；只允许进入 100K PPO 状态/梯度 smoke。
23. R008 100K PPO smoke 已完成。随机初始化版本虽有限但因冻结 predictor 与随机 actor/comm 表征失配而无效；改用 canonical Full checkpoint warm-start，并冻结 actor/comm encoder 后，32 updates / `102.4K` steps 全程有限。平均 availability `0.7783`，攻击节点消息 availability `0.0407`，节点风险间隔 `0.9249`，actor gradient `0.0469-0.0543`；有效 FPS `148.44`，相对 Full 约下降 `11.6%`；摘要 `5.65 bytes/agent/step`，为原消息 `1.10%`。该结果仅证明训练接入稳定且未坍塌，不证明任务性能提升；下一步必须做公平 1M paired pilot。

## H. 已退出当前主线的历史工作

旧 observation/mixed-noise、MAPPO critic attack、VIB/PETR、CommFormer、MAGIC 和协议修正前的 joint attack 结果仍保留在磁盘上，但不属于当前实验队列。不要删除，也不要与当前结果混合统计；只有用户明确要求时才重新启用。

## I. 最终方法重构

| Run ID | 目的 | 配置/工具 | 状态 | 结果 |
|---|---|---|---|---|
| JNL-R001 | 无识别捷径的同分布节点-链路攻击协议 | `vita_mmm2_joint_node_link_shared_operator_v1_comm9_n5.yaml` + `diagnose_shared_attack_protocol.py` | DONE | attacked-message AUROC `0.50014 +/- 0.00020`、Accuracy `0.49935 +/- 0.00073`；residual AUROC `0.50893 +/- 0.00353`、Accuracy `0.50037 +/- 0.00167`；node/link L2 均值 `0.20000005`、差值 `0`；测试 `50/50` 通过 |
| JNL-R002 | 阶段二持久-瞬时归因 | `persistent_transient_factor_graph.py` + `diagnose_structural_source_identifiability.py` | DONE | 单帧来源 AUROC `0.5000`，时间+多接收者 AUROC `1.0000`；10% 噪声最差节点/链路 AUROC `0.9998/0.8993`；27 项阶段一/二定向测试通过；未接入 RL |
| JNL-R003 | 阶段三集中教师到本地学生蒸馏 | `local_persistent_transient_student.py` + `train_local_attribution_student.py` | DONE | Soft-GRU 来源 AUROC `0.99979/0.99916/0.99751`（0/5/10%）；0% 教师差 `0.00020`；10% Node/Link `0.99940/0.90071`；3619 参数；未接入 RL |
| JNL-R004 | 阶段四真实消息异常证据到冻结学生 | `local_anomaly_evidence_detector.py` + `collect_clean_communication_dataset.py` + `train_anomaly_evidence_detector.py` | FAILED | 真实消息 Temporal C/来源 AUROC `0.4985/0.5079`；Oracle 来源 `0.9987`；norm-only seen `0.9891/0.9332`，norm-matched `0.5065/0.5099`，确认 shortcut；student 哈希不变；按预设规则停止，未跑 3x256、未接入 RL |
| JNL-R005 | 阶段五范数保持攻击与预测残差证据 | `clean_message_predictor.py` + `train_predictive_residual_anomaly_detector.py` | FAILED | predictor 验证 MSE `1.55e-5`；C/来源/Node/Link AUROC `0.6288/0.5585/0.5659/0.5057`；time-only C `0.6399`；clean FPR `45.74%`；student/predictor 哈希不变；未跑 3x256、未接入 RL |
| JNL-R006 | 冻结 Full 的随机单边消息价值诊断 | `stochastic_message_value.py` + `collect_sampled_message_value_dataset.py` + `train_sampled_message_value.py` | FAILED | 三 seed正式 Spearman/AUROC `-0.01912/0.49112`；补充审计发现标签尺度缺陷，但缩放后过拟合仅 `0.66619`，sender-aware 跨 seed `-0.00148/0.49583`；停止 R007/R008 |
| JNL-R007 | 一步延迟低带宽跨接收者摘要 | `diagnose_delayed_quantized_summary_attribution.py` | CONDITIONAL | 来源 AUROC `0.96869`，相对打乱 `+0.32040`，错误隔离 `2.37%`，开销 `1.04%`；未过原 `+0.10/95%` 严格门槛，仅允许冻结在线验证 |
| JNL-R008 | 时空来源条件路由在线 smoke | eval 配置 + `vita_mmm2_spatiotemporal_value_routing_warmstart_smoke100k_comm9_n5.yaml` | DONE | frozen paired 胜率均 `0.78125`；warm-start 100K 全程有限，availability `0.7783`、攻击节点泄漏 `0.0407`、FPS `148.44`、摘要开销 `1.10%`；通过工程 smoke，不代表优于 Full |
| JNL-R009 | 同 checkpoint、同预算的 1M paired pilot | warm-start smoke 配置 + CLI `updates=313`、双方冻结 actor/comm encoder | FAILED | online/control 均完成 `1.0016M`；AUC `0.7222/0.7986`，均值 `0.725/0.800`，tail-5 `0.775/0.800`。online 正常消息可用度 `97.13%`、攻击节点泄漏 `4.78%`、可恢复链路可用度 `94.83%`，但任务 AUC 下降 `0.0764`，触发停止门槛，不进入 3.5M/10M |
| JNL-R011 | F0/F1 广播一致性与共模-差模上界 | `diagnose_common_differential_attribution.py` | DONE | clean receiver 间最大偏差 `0`；三 seed Oracle 来源 AUROC `0.98725` |
| JNL-R012 | F2 predictor history 污染诊断 | `diagnose_quarantined_predictor_attribution.py` | DONE | 不隔离/Oracle 隔离来源 AUROC `0.91535/0.96531`；确认攻击历史污染 |
| JNL-R013 | F3a 无标签自隔离 | `diagnose_self_quarantine_attribution.py` | FAILED | 来源 AUROC `0.97178`，但正常节点错误隔离 `26.53%`、检测延迟 `3.76` 步 |
| JNL-R014 | F3b 自隔离加持久-瞬时滤波 | `diagnose_temporal_self_quarantine_attribution.py` | DONE | 独立攻击种子：来源 AUROC `0.99654`、错误隔离 `2.21%`、可见攻击检测率 `98.79%`、首次可见延迟 `0.33` 步、暴露 `0.30` 条 |
| JNL-R015 | F3c 一步延迟量化受攻击摘要 | `diagnose_delayed_quantized_summary_attribution.py` | CONDITIONAL | 来源 AUROC `0.96869`，相对本地 `+0.07129`、相对打乱 `+0.32040`；错误隔离 `2.37%`；检测率 `93.92%`；开销 `1.04%`；未过固定门槛，但允许最小冻结在线验证 |
| JNL-R016 | 决策感知同预算 L2-PGD 攻击诊断 | frozen canonical Full + `shared_operator_v2` | DONE | 3 seed x 32 episodes 全部退出码 `0`；Random/PGD 平均胜率 `89.58%/80.21%`，每个 seed 均下降 `9.375` 个百分点；平均回报 `20.3788/19.7694`；局部动作 KL 从随机起点 `1.64e-8` 提升到 `4.37e-6`（约 `267x`），证明 PGD 是有效压力攻击，但不代表新防御取得增益 |
| JNL-R020 | 在线归因的 Attention/Recovery 因果拆分 | frozen abstention-smoke checkpoint + 5-step L2-PGD | DONE | 3 seed x 32 episodes；control/joint/Attention-only/Recovery-only 平均胜率 `77.08/71.88/76.04/76.04%`；Attention-only 恢复统计保持 Full 水平，Recovery-only 错误恢复 `55.09%`；两个单支均接近 control、联合后下降，确认主要问题是在线干预交互而非单一模块实现错误；停止扩展 |
