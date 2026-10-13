# VITA-QMIX 骨干迁移与验证报告

日期：2026-10-01。只依据 WSL 源码、实跑参数和本次日志；没有读取 Mac VITA 副本。
本报告记录骨干迁移验收，不是重新设计方法，也不作为正式性能结果。
后续 Clean 等价提速、32 局评估与受控停止保存的验证见
[VITA_QMIX_SPEED_VALIDATION.md](VITA_QMIX_SPEED_VALIDATION.md)；下面的旧 smoke 数值保留其历史语义。

## 1. 工作区、源码与环境

- 权威源：`/home/jiejie/VITA/.worktrees/mixed-adaptive-safe-speed`。
- 源分支：`codex/mixed-adaptive-safe-speed`，SHA `9c9aa27dc677328b2792bc957493fa13e0249ae0`；审计时工作区干净。
- 新工作区：`/home/jiejie/VITA/.worktrees/vita-qmix-backbone`，分支 `vita/qmix-backbone`。
- PyMARL2：[官方仓库](https://github.com/hijkzzz/pymarl2)，固定 SHA `8ccac7c5aa134422a2e3009be735d23cdf8ce2f8`。
- 官方源码仅下载到新 worktree 的 `external/pymarl2`，保持未修改且不提交第三方源码；`pymarl2.lock.json` 保存整个归档的逐文件校验。
- 归档 SHA256：`66d1e376ec70d2f931f8f78179793e2ac9e105253ed1287df8baf8bdba8612c7`。
- 环境：Python 3.10.19、Torch 2.9.1+cu128、NumPy 1.23.5、SMAC 1.0.0、PySC2 4.0.0、protobuf 3.20.3、gym 0.26.2、PyYAML 6.0.3。
- SC2：4.10，实际启动 `StarCraftII/Versions/Base75689/SC2_x64`，难度 7，`step_mul=8`；GPU RTX 5060 8 GiB。
- 新 `.venv` 基于现有 `t2mac` Python 的 system-site-packages 建立，没有修改原环境或安装/修改 site-packages。
- 原 NDQ、TarMAC 的源码、分支、进程和 `paper-runs` 结果未修改；所有新测试输出都位于新工作区 `qmix-runs`。

PyMARL2 实际导入路径必须落在新 worktree 的 `external/pymarl2/src` 下。
其 `utils` 是没有 `__init__.py` 的 namespace，必须显式绑定，避免 VITA 自身或 NDQ 的同名模块抢占导入。
`provenance.json` 保存实际环境、agent、learner、replay 的路径、源码哈希、依赖版本和真实执行类。

## 2. 有效配置与源调用链

配置依据：

```text
/home/jiejie/VITA/paper-runs/main/MMM2/VITA_RNN/matched_random_only_5p6032m/seed1/vita/args.json
/home/jiejie/VITA/paper-runs/main/MMM2/VITA_RNN/matched_random_only_5p6032m/seed1/vita/config.yaml
```

原加载顺序是 YAML -> `src/main.py` 的运行覆盖 -> `build_onpolicy_smac_args` 生成 CLI ->
on-policy parser 默认值与 CLI 合并 -> `args.json.parsed` -> `R_VITAPolicy` 构造 `VITAAgentConfig`。
因此本次使用 `args.json.parsed`，而不是只看 YAML、实验名字或 dataclass 默认值。
两个原文件已作为配置来源快照保存；回归测试逐项与源 policy 的构造映射比较。

下面的源路径均相对权威 WSL 源 worktree：

| 阶段 | 源码证据 | 本次实现 |
| --- | --- | --- |
| 发送者消息编码 | `src/vita/agent.py:733`、`components/feature_encoder.py` | 复用源 FeatureEncoder 与 neighbor LayerNorm，消息 128 维、history_length=1 |
| 节点与逐边链路攻击 | `src/robust_comm_attack/protocol.py:108`、`:329`，源 `_comm_forward` | 复用回合 profile、预算掩码和相对范数保持算子；保存事件并重放 |
| 时序发送者信誉 | `smac_runner.py:947`、`:954`、`:971`、`:980`、`:1003`；`temporal_sender_reputation.py:38` | 按接收者/发送者 ID 保存后验，预测、收到消息时更新、reset 清空；detach 不变 |
| 节点/边信任 | `src/vita/agent.py:1051`、`trust_predictor.py:124` | 复用 `_compute_utility`，不用新归因网络 |
| 条件消息恢复 | `trust_conditioned_message_recovery.py:196` | 原 learned damage-aware Recovery、置信度和连续混入规则 |
| 接收端阈值路由 | `receiver_threshold_router.py:82` | receiver_self_conf=1，自身特征提供 context，不引入 belief predictor |
| 消息聚合与残差 | `src/vita/agent.py:1540`、`vib_gat.py`、`residual_policy.py` | 保留 legacy_coupled attention、连续 gate、dropout 和空邻域清零 |
| 辅助监督 | `src/vita/agent.py:1227`；源 `r_vita.py` | Trust、Brier、Recovery、gate 组合一次，再乘一次外层 Trust 系数 |

已启用：时序信誉、节点/边 Trust、learned damage-aware Recovery、连续接收端阈值、消息聚合、残差融合。
关闭路径：VIB 压缩与 KL、belief router、反事实效用、在线归因、动态 top-k、recovery-aware gate，以及动作/反事实/一致性辅助损失。
`bypass_vib=true` 不等于关闭消息聚合。聚合的 Query/Key/Value/output/bias 参数仍训练；未使用的压缩参数冻结。
TemporalSenderReputation 的状态递推没有新增可训练参数。

## 3. QMIX 数据流与配置

```text
自身 obs + 自身上一动作 + agent ID
  -> 官方 NRNNAgent：fc1 -> GRU -> 本地 hidden(64)
  -> receiver context 投影(64 -> 128)

各发送者自身 obs
  -> 源 VITA 消息 encoder(128) -> 节点攻击 -> gather 邻居 -> 逐边扰动/丢包
  -> 时序信誉 -> 节点/边 Trust -> Recovery -> threshold -> attention 聚合
  -> 源 gated residual -> 无 bias 的通信 delta 投影(128 -> 64)
  -> 本地 hidden + delta -> 官方 fc2 -> 每个 Q_i

训练时：Q_i + 全局 state -> 官方 QMIX mixer -> TD(lambda)
```

下一步 GRU 递推仍使用本地、未混入通信的 hidden；通信只影响当前 Q 决策。
每个 Q_i 不直接访问全局 state 或未通过通信通道送达的其他智能体观测。
代码批量计算发送者编码不等于给每个接收者开放全局观测；固定输入测试验证了非邻居观测和全局 state 改动不改变该 Q_i。
通信关闭、warmup 强度为零或空邻域时，与匹配权重的原 QMIX Q 输出一致。
没有构造 MAPPO actor/critic、没有 PPO、GAE、ValueNorm 或策略价值损失。

配置合并顺序：PyMARL2 default -> SC2 env -> 官方 qmix/qmix_att -> 地图 YAML -> 显式 JSON 覆盖。
两张地图共用实现；固定版本未提供这两张图的独立数值超参数文件，本次没有虚构“官方地图专属参数”。

| 项目 | VITA-QMIX / 官方 QMIX | 官方 QMIX-att |
| --- | --- | --- |
| agent | 原 NRNNAgent，VITA 另接通信 | 原 att_rnn |
| Q hidden | 64 | 原配置 |
| 采样环境 / learner batch / replay | 8 / 128 / 5000 | 8 / 128 / 5000 |
| optimizer / lr | Adam / 0.001 | Adam / 0.001 |
| TD(lambda) | 0.6 | 0.3 |
| mixer embed / hypernet embed | 32 / 64 | 32 / 64 |
| target 更新 | 每 200 个已采样回合 | 同左 |
| epsilon-greedy | 1 -> 0.05，100K 环境步退火 | 同左 |
| attention 配置 | 源 VITA 聚合，不叠加 QMIX-att | 官方 4 heads、embed=32、grad clip=20 |
| 学习频率 | buffer 足够后，每批 8 回合采样更新一次 | 同左 |

没有照搬 MAPPO 学习率、mini-batch 或更新次数，也没有复制 NDQ 的每次采样更新 8 次。
官方 QMIX/QMIX-att 的 agent、mixer 和 NQLearner 均保持原源码；它们使用新元数据 runner，但元数据不进入原 Q 网络。
`effective_config` 中的 recipe 名和 `provenance` 中的真实执行类均保存，不把 `n_rnn` recipe 名当作 VITA 实际 agent 类。

## 4. 攻击、replay 与日程

训练协议严格沿用参考运行：mode=mixed_adaptive，但 adaptive_fraction=0，实际为纯随机混合训练。

- 每回合 20% Clean；其余 scale~Uniform(0.5,1.5)、relative epsilon~Uniform(0.4,0.8)。Clean 的 scale/epsilon 为零。
- 节点预算 0.30，丢包 0.15，内容扰动 0.15；scale 调节攻击比例，不再重复乘到消息扰动幅度上。
- 回合内节点受害者固定；同一发送者的出边共享节点扰动方向。链路事件逐步采样，丢包与内容扰动沿用源 disjoint 预算规则。
- 只攻击生成后的消息。自身观测、state、reward、动作可用性不受通信攻击。
- episode_const 保存 scale、epsilon、节点掩码；每步保存图、邻居 ID/mask、drop/corrupt、两个方向种子、positions_ready、alive、reset/filled。
- Gaussian 方向由私有 CPU Generator 重建，不改变模型全局 RNG；方向 seed 对 online/target 相同。
- 不存行为网络的 latent 或信誉后验。online/target 从完整 episode 初始状态各自生成消息、重放事件、递推信誉。
- 丢包不提供观测证据；保留 Markov 预测的 prior。信誉表按稳定 ID 对齐，邻居换序不串状态；padding 不推进状态。
- 当前不支持截断 replay；任意起点没有真实 reset 时直接拒绝，不能以零 prior 伪装 burn-in。
- bootstrap 的下一状态及事件保留，time-limit 与真正 terminated 分开。TD(lambda) 使用固定官方公式并按真实 episode prefix 做 bootstrap，避免把 padding 当作 bootstrap 状态；后续提速改为等价的批量递推，见速度验证报告。
- target 除 no_grad 外还显式 eval，关闭通信 dropout；其参数不进入 optimizer。采样也是 module eval，探索仍由官方 epsilon-greedy 完成。
- 标签只进入训练辅助损失/评价。模型的信誉、恢复、路由与 Q 推断仅使用本地信息及收到的消息。标签变化不改变执行输出已测试。

warmup 使用环境步数，参考 8×400=3200 步/原更新换算，函数形状不变：

| 项目 | 日程 |
| --- | --- |
| 通信融合 | 0~192K：0 -> 0.5；192K~576K：0.5 -> 1 |
| Trust 外层 loss 系数 | 256K 前为 0；256K~512K：0 -> 0.2 |
| Trust gate / Recovery 强度 | 768K 前为 0；768K~1.152M：0 -> 1 |

Trust 的 BCE/margin、Brier(0.05)、Recovery(内部 loss_weight=0.5、confidence_weight=0.1) 和 gate supervision(0.1) 按有效时间/边归一化、组合一次，再乘外层 Trust 系数。
没有再次单独加 Recovery，也没有再次乘 Recovery/Trust 系数。Recovery 的 Smooth-L1 与余弦差异组合误差不是 MSE。
gate=0 且无有效辅助监督时，仅跳过不能影响 Q 的 Recovery/router 图；信誉仍递推。
完整路径和此等价快捷路径的输出、信誉及梯度已有固定输入回归测试。

冻结入口包括 Clean、mixed（完整训练 profile）、seen_random_joint（固定 scale=1、epsilon=0.8）、Gaussian 和 PGD。
seen_random_joint 是训练攻击算子的固定参考强度，不是完全相同的回合强度分布。
Gaussian 使用归一化高斯方向的相对 L2 加性扰动；随机训练使用范数保持相对弦长，二者几何不同且日志分别注明。
PGD 只用于冻结测试，采用 Q-based legal-alternative margin，投影到方向单位球并通过相同相对弦长算子施加节点/边扰动；不是未说明约束的标准加性 L2-ball PGD。
PGD 不读 mixer/state 或 MAPPO actor/critic；只统计仍执行动作、存活且至少两种合法动作的智能体。
Q-softmax KL 只是 Q 分布代理，不称为策略 KL。

## 5. 地图、通信拓扑与 QMIX-att 边界

MMM2：10 个智能体、12 个敌人、episode_limit=180；局部半径 9、最多 5 个邻居。
1o_2r_vs_4r：3 个智能体、4 个敌人、episode_limit=50；最多 2 个邻居。
地图资源已在既有 `StarCraftII/Maps/SMAC_Maps` 中。
特殊单位、动作和奖励通过固定 PyMARL2 的本地 StarCraft2Env/smac_maps 处理，而不是修改安装版 SMAC registry。

runner 在 reset 后直接读取真实当前单位位置和存活状态，因此 positions_ready=true。
缺失坐标时仍必须 mask 图；不能把原点占位坐标当成全连接图。
无准备/死亡/空邻域等情况有确定性测试。

1o_2r_vs_4r 的实际日志显示：某些布局初始有全部 6 条边，另一些布局只有两条 Roach 间的边，Overlord 距离超出半径 9。
因此“入口可运行”不等于“该局部拓扑总能传递所有任务所需信息”。正式训练前必须确认是否接受这种拓扑约束；本次没有静默扩大视野或改全连接，也没有让全局观测绕过通信。

QMIX-att 保持独立官方基线，没有将它的 attention 叠加到 VITA。
当前明确是 Clean-only，攻击选项会拒绝。
如后续要攻击 QMIX-att，需要另做接收者特定 Key/Value/消息适配，并证明无攻击的输出和梯度等价。
不能攻击整个 agent input 后声称实现了同协议通信攻击。

## 6. 验证证据

迁移验收时的 22 项确定性回归覆盖配置映射、导入隔离、warmup、无通信 Q/梯度/一次完整 TD 更新等价、源通信固定权重回归、标签不泄漏、全局 state/非邻居不越权、节点/边作用范围与相对弦长、Gaussian L2 半径、replay 重放、ID/重置/丢包、online/target 信誉、死亡/空图/padding/time-limit、合法动作、辅助梯度、target 同步、activation checkpoint/dropout 等价、Q-PGD、checkpoint 保存、评估模式和训练/评估 RNG 隔离。零 gate 快捷路径另覆盖单边丢包、所有消息丢包、结构边缺失的输出和输入梯度等价。后续提速后的测试总数为 26，新增项与实际集成检查见速度验证报告。
无通信 TD 更新对照使用匹配权重与有效完整序列；变长 time-limit 的 padding 修正在单独测试中验证，不声称与原 padding 缺陷逐项等价。

训练 smoke 均 p8、learner batch=128；仅为了 bounded smoke 把 replay 5000 改为 128、评估 32 改为 8 局、test_interval 改为该 smoke 预算。
不因地图或算法调学习率、不缩减 learner batch。

| 地图 | 入口 / 训练场景 | 实际环境步 | learner 更新 | 端到端 FPS | Torch peak CUDA MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| MMM2 | VITA-QMIX Clean 20K | 20047 | 51 | 43.3 | 615.4 |
| 1o_2r_vs_4r | VITA-QMIX Clean 20K | 20366 | 37 | 96.3 | 67.8 |
| MMM2 | VITA-QMIX Mixed 100K | 100211 | 390 | 43.8 | 615.4 |
| 1o_2r_vs_4r | VITA-QMIX Mixed 100K | 100218 | 252 | 221.0 | 67.8 |
| MMM2 | 官方 QMIX Clean 20K | 20119 | 53 | 449.2 | 1164.2 |
| 1o_2r_vs_4r | 官方 QMIX Clean 20K | 20378 | 37 | 681.1 | 114.7 |
| MMM2 | 官方 QMIX-att Clean 20K | 20060 | 53 | 391.3 | 1744.9 |
| 1o_2r_vs_4r | 官方 QMIX-att Clean 20K | 20324 | 37 | 638.0 | 173.5 |

以上是特定早期轨迹/当时系统负载下的实测，不是公平的长期速度对比、收敛证据或性能结论。
VITA 的完整 episode+通信重算仍明显增加 learner 成本，本次没有证明比 MAPPO 更快。
100K 尚未启用完整 Trust/Recovery 日程，因此追加一次性完整模块检查，不修改正常日程：加载该短期权重，另采 128 条真实完整 episode，仅令此次验证的日程位置为 1.3M，做一次 TD+auxiliary 更新，不保存新权重。

| 地图 | 真正采样步 | 最大序列长度 | 一次完整 learner 更新秒 | peak CUDA MiB | 辅助 loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| MMM2 | 6182 | 181 | 8.30 | 1453.5 | 3.790 |
| 1o_2r_vs_4r | 6156 | 51 | 1.83 | 98.2 | 3.738 |

两项检查中 Q core、两处投影、sender encoder、Trust、Recovery、threshold、聚合、residual、mixer 均更新，target 无梯度；loss/grad 有限。
该诊断日程不等于权重已经训练至 1.3M，不报告它的胜率或把它纳入训练曲线。
checkpoint 重载检查的 14 项均通过：两张地图各验证 VITA 的 Clean、mixed、固定随机联合攻击、Gaussian、5 步 Q-PGD，以及两个官方基线的 Clean，每项 8 局。所有攻击入口统计非零、Clean 为零，实际步数与载入 checkpoint 一致；不把这些短期权重的 8 局 smoke 当作多 seed 鲁棒性或泛化结果。

结果根目录：

```text
/home/jiejie/VITA/.worktrees/vita-qmix-backbone/qmix-runs/audit/current.json
/home/jiejie/VITA/.worktrees/vita-qmix-backbone/qmix-runs/smoke/validation_20261001
/home/jiejie/VITA/.worktrees/vita-qmix-backbone/qmix-runs/smoke/active_replay_20261001
/home/jiejie/VITA/.worktrees/vita-qmix-backbone/qmix-runs/smoke/frozen_entries_20261001
```

首次原生 QMIX smoke 暴露 checkpoint 目录未创建，已在新启动器修复并补回归，不修改官方 NQLearner。
QMIX-att 特殊地图曾在训练前发生 PySC2 websocket/SC2 启动连接错误；无残留进程、内存充足，独立复测通过。两份失败目录/stdout 保留，不混入成功统计。

## 7. 保存、启动命令与交付边界

任何正的 t_max 到达后都会保存最终权重和实际步数；允许一个完整采样 batch 的自然超出，不伪造恰好整数预算。
保存 agent、mixer、optimizer、target agent/mixer、当前日程、更新数、回合数、target 更新位置。
无 replay、环境、进程 RNG 状态恢复，不是严格续跑；训练时 checkpoint_path 会拒绝，冻结重载可用。
输出目录非空时拒绝覆盖。

依赖恢复与检查：

```bash
/home/jiejie/VITA/.worktrees/vita-qmix-backbone/.venv/bin/python /home/jiejie/VITA/.worktrees/vita-qmix-backbone/tools/bootstrap_vita_qmix.py --verify-existing --archive /tmp/vita-qmix-pymarl2-8ccac7c5.tar.gz
/home/jiejie/VITA/.worktrees/vita-qmix-backbone/.venv/bin/python /home/jiejie/VITA/.worktrees/vita-qmix-backbone/tests/test_vita_qmix_backbone.py
```

单项 bounded 训练入口示例；换地图只改 --map，换对照只改 --method：

```bash
/home/jiejie/VITA/.worktrees/vita-qmix-backbone/.venv/bin/python /home/jiejie/VITA/.worktrees/vita-qmix-backbone/tools/run_vita_qmix.py --method vita_qmix --map MMM2 --output /home/jiejie/VITA/.worktrees/vita-qmix-backbone/qmix-runs/new-mmm2-smoke --overrides '{"t_max":20000,"buffer_size":128,"test_nepisode":8,"test_interval":20000}'
/home/jiejie/VITA/.worktrees/vita-qmix-backbone/.venv/bin/python /home/jiejie/VITA/.worktrees/vita-qmix-backbone/tools/run_vita_qmix.py --method qmix_att --map 1o_2r_vs_4r --output /home/jiejie/VITA/.worktrees/vita-qmix-backbone/qmix-runs/new-1o-att-smoke --overrides '{"t_max":20000,"buffer_size":128,"test_nepisode":8,"test_interval":20000}'
```

VITA-QMIX Clean：显式传 `attack_scenario=clean, eval_scenario=clean`；攻击训练默认是参考随机混合。
冻结入口：`evaluate=true, checkpoint_path=<完整 checkpoint 目录>, eval_scenario=<场景>, test_nepisode=64, seed=<评估seed>`；64 是 p8 的整数倍。
PGD 显式记录 pgd_steps、pgd_step_size、eval_epsilon、eval_scale；不会自动用 PGD 训练。
选择正式 t_max、replay 容量和多 seed 预算前，应先审查本报告的吞吐和拓扑限制。

迁移验收阶段没有启动 2M/10M、没有修改原实验分支、没有 push。用户随后授权启动 Clean 10M，并要求停止旧运行进行等价提速；该阶段配置、证据和新结果目录见速度验证报告，不将早期 smoke 当作正式结果。
完成全部检查后的本地提交由 Git 记录；测试时 provenance 的 HEAD 仍是源基线 SHA，实际新代码版本同时由 implementation_hashes 标识。
