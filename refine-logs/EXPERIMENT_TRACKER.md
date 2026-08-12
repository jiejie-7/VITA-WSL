# VITA 实验跟踪表

**更新时间**：2026-08-12
**当前分支**：`vita/legacy-canonical-final`
**当前方法**：canonical Full VITA
**最终主协议**：legacy joint node-link attack

状态：`DONE` 已完成；`RUNNING` 运行中；`TODO` 待开始；`BLOCKED` 缺少公平适配；`CUT` 已退出主线。

## 1. 当前状态

| 检查项 | 状态 | 说明 |
|---|---|---|
| 训练/SC2 进程 | DONE | 当前无活动训练进程 |
| 收敛分支 | DONE | `vita/legacy-canonical-final` |
| canonical Full 配置 | DONE | 保持原数值和前向行为 |
| w/o Temporal Memory | DONE | 配置和 seed1 结果已有 |
| w/o Recovery | DONE | 配置和 seed1 结果已有；`"off"` 已修正为 YAML 字符串 |
| w/o Sender Reputation | DONE | 严格配置已新增 |
| w/o Edge Trust | DONE | 独立开关、严格配置和 Agent 级测试已新增 |
| 定向单元测试 | DONE | 9 tests OK |
| 全量单元测试 | DONE | 193 tests OK（已设置项目 PYTHONPATH） |
| 两个新消融 100K smoke | DONE | 均完成 32 updates / 102.4K steps，无 NaN/Traceback |
| canonical checkpoint 攻击泛化 | DONE | Legacy/Random-L2/PGD，3 个评估 seed，每组 64 episodes；18/18 正常完成 |

当前未提交项：

- 本次需提交：`tools/evaluate_checkpoint_attack_sweep.py`、`tests/test_checkpoint_attack_sweep.py` 和两份实验文档。
- 继续保持不动：`configs/smac/MMM2/joint_node_link/tarmac_mmm2_realistic_heterogeneous_v1_full10m_comm9_n5.yaml`，它属于已退出主线的 heterogeneous-v1 诊断。

## 2. Legacy 主结果

### 2.1 MMM2，10M

| 方法 | Seed | AUC | Tail-10 | Tail-20 | Smooth-10 max | 状态 |
|---|---:|---:|---:|---:|---:|---|
| VITA Full | 1 | 0.5803 | 0.8156 | 0.7969 | 0.8406 | DONE |
| VITA Full | 2 | 0.6138 | 0.8469 | 0.8359 | 0.8844 | DONE |
| TarMAC | 1 | 0.4796 | 0.5906 | 0.6406 | 0.6938 | DONE |
| TarMAC | 2 | 0.5714 | 0.7344 | 0.7250 | 0.7781 | DONE |

两 seed 均值：

| 方法 | AUC | Tail-10 | Tail-20 |
|---|---:|---:|---:|
| VITA Full | 0.5970 | 0.8313 | 0.8164 |
| TarMAC | 0.5255 | 0.6625 | 0.6828 |

当前证据：VITA 在两个 seed 上 AUC 均高于 TarMAC，且 tail-10/tail-20 均值优势明显；正式结论仍需 seed3 和更强 baseline。

### 2.2 核心消融 seed1

| 变体 | AUC | Tail-10 | Tail-20 | 初步结论 |
|---|---:|---:|---:|---|
| Full | 0.5803 | 0.8156 | 0.7969 | 参考 |
| w/o Recovery | 0.5374 | 0.7688 | 0.7719 | Recovery 有中等正贡献 |
| w/o Temporal Memory | 0.4700 | 0.7563 | 0.7719 | 时序记忆贡献明确 |
| w/o Sender Reputation | - | - | - | TODO |
| w/o Edge Trust | - | - | - | TODO |

## 3. 攻击协议诊断

| 协议 | VITA AUC | TarMAC AUC | VITA Tail-20 | TarMAC Tail-20 | 处理 |
|---|---:|---:|---:|---:|---|
| legacy，seed1 | 0.5803 | 0.4796 | 0.7969 | 0.6406 | 主协议 |
| shared-v2，seed1 | 约0.5610 | 约0.5763 | 约0.8562 | 约0.7297 | CUT：AUC 无优势，Trust 识别接近随机 |
| heterogeneous-v1，seed1 | 约0.4288 | 约0.6756 | 约0.6562 | 约0.8250 | CUT：VITA 明显落后 |

shared-v2 显示 VITA 后期胜率仍可较高，但 Node/Edge Trust 没有学到有效区分且全程 AUC 不优于 TarMAC；heterogeneous-v1 则任务指标明显失败。因此两者只保留为攻击泛化和失败诊断，不再作为主训练协议。

### 3.1 Canonical checkpoint 跨攻击泛化

固定 VITA Full seed1 与 TarMAC seed1 的 10M checkpoint，仅改变测试攻击算子；`1101/1102/1103` 是评估环境 seed，每个运行 64 episodes。

| 测试攻击 | VITA Win Rate | TarMAC Win Rate | VITA - TarMAC |
|---|---:|---:|---:|
| Legacy joint | 0.7708 +/- 0.0631 | 0.6667 +/- 0.0239 | +0.1042 |
| Random-L2 Gaussian joint | 0.7917 +/- 0.0325 | 0.6563 +/- 0.0413 | +0.1354 |
| 5-step PGD joint | 0.7552 +/- 0.0239 | 0.6458 +/- 0.0361 | +0.1094 |

PGD 下平均动作翻转率为 VITA `0.00062`、TarMAC `0.08089`，平均动作 KL 为 VITA `4.28e-6`、TarMAC `0.02159`。因此 PGD 确实影响了基线策略，而 VITA 的通信过滤显著抑制了这种影响。

结论边界：这组实验缓解了“VITA 只对 legacy 固定方向有效”的质疑，但只有一个训练 seed，不能替代多训练 seed；Random-L2/PGD 与 legacy 的扰动标度不同，不能横向解释哪种攻击更强。

### 3.2 旧 PGD 诊断结论

- KL-PGD 能提高动作 KL，但影响很小。
- 策略损失 PGD 可提高动作翻转率，但未稳定降低真实 SC2 胜率。
- 新的配对泛化评估表明 VITA 在 PGD 下相对 TarMAC 保持优势，但仍不将 PGD 作为最终主要攻击，不再继续调攻击目标。

## 4. 当前配置

主方法：

- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_comm9_n5.yaml`

核心消融：

- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_wotemporalreputation_comm9_n5.yaml`
- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_wosenderreputation_comm9_n5.yaml`
- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_woedgetrust_comm9_n5.yaml`
- `configs/smac/MMM2/joint_node_link/vita_mmm2_joint_node_link_recovery_v3_worecovery_comm9_n5.yaml`

## 5. 实验队列

| 顺序 | Run | Seeds | 状态 | 通过条件 |
|---:|---|---|---|---|
| 1 | 全量单元测试 | - | DONE | 193 tests OK |
| 2 | w/o Sender Reputation 100K smoke | 1 | DONE | Node posterior 约 1e-5，Edge/Recovery 路径正常，约 169 FPS |
| 3 | w/o Edge Trust 100K smoke | 1 | DONE | Edge probability=0、edge keep=1、Recovery loss=0，Node 路径可训练 |
| 4 | canonical checkpoint 攻击泛化 | eval 1101,1102,1103 | DONE | Legacy/Random-L2/PGD 均完成 64 episodes，VITA 均值均高于 TarMAC |
| 5 | w/o Sender Reputation 10M | 1 | TODO | 自然跑满，不按中期胜率停止 |
| 6 | w/o Edge Trust 10M | 1 | TODO | 自然跑满，不按中期胜率停止 |
| 7 | VITA Full 10M | 3 | TODO | 补正式第三 seed |
| 8 | TarMAC 10M | 3 | TODO | 与 VITA seed3 配对 |
| 9 | 核心消融 | 2,3 | TODO | seed1 机制语义确认后补齐 |
| 10 | MAPPO/CommFormer/T2MAC | 1,2,3 | BLOCKED | 统一 legacy 攻击 hook 和 local graph |
| 11 | 3s5z、6h_vs_8z | 1,2,3 | TODO | MMM2 主结论稳定后启动 |

## 6. 已退出主线

| 方向 | 原因 |
|---|---|
| Top-k、双阈值、风险约束 | 未超过原始 Soft Gate |
| Beta/evidential topology | 分类不确定性未转化为任务收益 |
| Stage 3-5 显式无来源归因 | 本地异常证据不可稳定辨识 |
| 随机消息价值与时空摘要 | 机制指标改善未转化为胜率/AUC |
| shared-v2 主训练 | VITA AUC 未优于 TarMAC，Trust 识别退化 |
| heterogeneous-v1 主训练 | VITA 明显落后 |
| GAN、MI、VIB、PETR | 增加复杂度但无稳定收益 |
| 新 PGD 目标 | 没有稳定降低真实环境胜率 |

## 7. 下一次操作

1. 提交攻击泛化评估工具、测试和本次实验文档更新。
2. 先跑 w/o Sender Reputation seed1 的 10M 正式实验。
3. 完成后再跑 w/o Edge Trust seed1 的 10M 正式实验。
4. 不再修改 Full，不再新增攻击模型或路由模块。
