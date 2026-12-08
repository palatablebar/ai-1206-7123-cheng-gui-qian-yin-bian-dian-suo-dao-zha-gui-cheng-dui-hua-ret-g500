# 城轨牵引变电所倒闸规程对话检索系统设计文档

## 1. 项目定位与核心目标

- **应用领域**：AI/ML - 搜索与推荐（对话检索 RAG 与文档权限-版本失效）
- **工程定位**：面向城轨牵引供电检修场景的纯标准库后端检索引擎，在 SQLite WAL 版本仓库与前置权限/版本裁决之上完成双路融合排序、置信度校准拒答与哈希链核对单留痕。
- **目标场景**：城轨牵引变电所供电检修员、值班调度员与见习观摩人员在执行 1500V 直流馈线、35kV 交流母联及 110kV 主变倒闸前，通过多轮追问核查现行有效操作细则并留存可审计溯源凭证。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `substation_dialog_lexer` | 清洗 BOM/零宽符、全半角归一、保留字符与 UTF-8 字节偏移并完成指代消解 | `CLI ask` / `POST /api/rag/ask` | `src/traction_power_rag/substation_dialog_lexer/service.py` | `tests/test_substation_dialog_lexer.py` |
| `voltage_acl_pruner` | 检索打分前按电压等级资质硬过滤越权条文，显式优先级无序冲突消解 | `POST /api/rag/acl-prune` | `src/traction_power_rag/voltage_acl_pruner/service.py` | `tests/test_voltage_acl_pruner.py` |
| `switch_rev_resolver` | 修订依赖有向图 Tarjan/DFS 环检测与严格半开生效窗 `[start, end)` 裁剪；预发版未生效时现行版仍可检索 | `CLI ask` / `POST /api/rag/ask` | `src/traction_power_rag/switch_rev_resolver/service.py` | `tests/test_switch_rev_resolver.py` |
| `interlock_precondition_gate` | 联锁前置细则出单门禁：前置作废/越权/换版生效时关联操作不得出单，核对单不泄露越权细则编号与正文 | `CLI ask` / `POST /api/rag/ask` | `src/traction_power_rag/interlock_precondition_gate/service.py` | `tests/test_interlock_precondition_gate.py` |
| `feeder_clause_fuser` | BM25 与语义哈希投影余弦两路异构 RRF 融合及批不变检索排序 | `CLI ask` / `POST /api/rag/ask` | `src/traction_power_rag/feeder_clause_fuser/service.py` | `tests/test_feeder_clause_fuser.py` |
| `relay_ground_check` | 逐句溯源核验、平移温度缩放 Softmax 校准与 Helmholtz 自由能拒答门控 | `POST /api/rag/ground` | `src/traction_power_rag/relay_ground_check/service.py` | `tests/test_relay_ground_check.py` |
| `traction_edition_vault` | SQLite WAL `BEGIN IMMEDIATE` 乐观锁发版/作废并广播失效三下游缓存 | `CLI edition` / `POST /api/editions/publish` | `src/traction_power_rag/traction_edition_vault/service.py` | `tests/test_traction_edition_vault.py` |
| `breaker_cite_ledger` | SHA-256 哈希链核对单台账、配置指纹校验与 `fsync + os.replace` 原子导出 | `GET /api/ledger/chain` | `src/traction_power_rag/breaker_cite_ledger/service.py` | `tests/test_breaker_cite_ledger.py` |
| `substation_rag_eval` | 离线计算 Recall@k、MRR、忠实度与空正例/空检索池安全分桶统计 | `CLI eval` / `POST /api/eval/rag` | `src/traction_power_rag/substation_rag_eval/service.py` | `tests/test_substation_rag_eval.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 多字节混排与全半角归一 | 规范化改变长度导致原文切片偏移错位 | 建立逐字符映射表与 UTF-8 字节前缀表，同时输出原始字符与字节半开区间 | `src/traction_power_rag/substation_dialog_lexer/service.py` | `tests/test_substation_dialog_lexer.py` |
| 多条 ACL 规则同时命中 | 按列表书写顺序覆盖导致放行/拦截漂移 | 采用 `(priority, effect_rank, rule_id)` 显式全序格裁决，同优先级拒绝优先 | `src/traction_power_rag/voltage_acl_pruner/service.py` | `tests/test_voltage_acl_pruner.py` |
| 规程修订链环形引用与生效窗边界 | 递归遍历死循环或端点重复/漏判生效 | Tarjan SCC 检出完整环路径并拒绝，时间窗统一归一 UTC 后按 `[start, end)` 判定 | `src/traction_power_rag/switch_rev_resolver/service.py` | `tests/test_switch_rev_resolver.py` |
| 联锁前置细则换版/作废/越权 | 停发拖住合规操作或直接沿用新版漏查联锁；核对单泄露越权细则 | 按查询时刻判定前置细则是否仍为现行版：预发版未生效不影响出单，作废/越权/换版生效则关联操作拒单；受阻原因仅含原因码并屏蔽越权编号与正文 | `src/traction_power_rag/interlock_precondition_gate/service.py` | `tests/test_interlock_precondition_gate.py` |
| 异构召回尺度差异与混长拼批 | BM25 尺度垄断融合排序或填充位污染批打分 | 采用纯秩次倒数 RRF 融合；批检索逐样本应用有效 Token 掩码与固化 IDF | `src/traction_power_rag/feeder_clause_fuser/service.py` | `tests/test_feeder_clause_fuser.py` |
| 极端分数上溢与域外误判 | 指数溢出或未校准模型高置信误放行域外问询 | 减去局部最大值计算温度缩放 Softmax 与自由能，超阈显式返回 `ABSTAIN_INSUFFICIENT_EVIDENCE` | `src/traction_power_rag/relay_ground_check/service.py` | `tests/test_relay_ground_check.py` |
| 并发修订与配置缓存过期 | 陈旧版本覆盖新规程或下游继续复用旧缓存 | `BEGIN IMMEDIATE` 内校验 `expected_version`，发版后同步失效三下游缓存并绑定 `config_hash` | `src/traction_power_rag/traction_edition_vault/service.py` | `tests/test_traction_edition_vault.py` |
| 评估空正例或全无权限池 | 计算召回率与 MRR 时发生零除异常或指标虚高 | 显式分离标准集、空正例集与 ACL 空池三类桶并给出拒答准确率 | `src/traction_power_rag/substation_rag_eval/service.py` | `tests/test_substation_rag_eval.py` |

## 4. 核心一致性与工程不变式

- **前置安全裁剪不变式**：任意受限电压等级条文在送入 BM25 与语义融合打分前已被硬过滤，严禁出现在排序上下文或引用清单中。
- **联锁前置出单不变式**：未通过联锁前置门禁的条文不得出具核对单；受阻核对单仅说明原因码，不泄露越权细则的编号和正文。
- **版本单调与传播一致性**：`traction_edition_vault` 每次发版或作废均在单事务内递增 `active_version` 并重算 `config_hash`，随后强制失效 `voltage_acl_pruner`、`switch_rev_resolver` 与 `breaker_cite_ledger` 缓存。
- **批不变性与可复现性**：相同语料与 `config_hash` 下，单条追问与混长短填充批检索对同一问询输出完全一致的得分（误差 `< 1e-6`）与核对单决策；同批复查共享单一版本快照，无关查询结果一致且耗时与峰值内存不超过原来的 1.2 倍。
- **审计链不可篡改**：台账每条记录通过 SHA-256 链接前序摘要，`fsync + os.replace` 保证导出文件在异常中断下保持完整 JSON。

## 5. 当前范围与运行边界

- 纯 Python 3.11 标准库离线运行，不依赖第三方包、外网权重或在线大模型服务。
- 已知非目标范围：不包含变电站现场 SCADA 实时遥控下发与外部硬件继电保护报文直连通信。
