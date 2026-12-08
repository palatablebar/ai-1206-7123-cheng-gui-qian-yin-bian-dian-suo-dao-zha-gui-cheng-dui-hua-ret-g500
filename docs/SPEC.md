# 城轨牵引变电所倒闸规程检索与权限失效技术规格 (`SPEC.md`)

## 1. 数据契约与编码约定

### 1.1 对话词法与偏移契约 (`substation_dialog_lexer`)
- 输入文本允许包含 UTF-8 BOM (`\ufeff`)、零宽字符 (`\u200b`, `\u200c`, `\u200d`, `\u2060`)、全角 ASCII/数字/标点、多字节中文及 Emoji 标记。
- 输出 `LexedSpan` 必须满足不变量：
  - `raw_text[char_start:char_end] == raw_slice`
  - `raw_text.encode("utf-8")[byte_start:byte_end].decode("utf-8") == raw_slice`
  - 区间均为半开区间 `[start, end)`，且相邻字符单调递增无越界。

### 1.2 电压等级资质 ACL 契约 (`voltage_acl_pruner`)
- 支持资质等级：`TRAINEE_OBSERVER`（仅见习观摩）、`DC_1500V`（1500V 直流牵引）、`AC_35KV`（35kV 交流环网）、`MAIN_110KV`（110kV 主变及全所级）。
- 规则优先级排序键：`(-priority, -effect_rank, rule_id)`，其中 `DENY` 的 `effect_rank = 1`，`ALLOW` 的 `effect_rank = 0`。
- 缓存键：`(config_hash, operator_role, acl_scope_fingerprint)`。

### 1.3 修订图与 UTC 生效窗契约 (`switch_rev_resolver`)
- 修订节点依赖边：`supersedes_rev_id` 与 `requires_rev_ids` 构成有向图；入库与解析前执行 Tarjan SCC 环检测，发现长度 `>= 1` 的自环或长度 `>= 2` 的强连通分量即抛出 `RevisionCycleError` 并返回环路径。
- 所有时间字符串统一转换至 UTC 秒级时间戳（`Z` 与 `+08:00` 等偏移均先转换至 UTC）。
- 有效窗口判定：`effective_start_utc <= query_utc < effective_end_utc`（当 `effective_end_utc` 为空时视为正无穷）。同 `clause_id` 存在多个有效窗口交叠（`a_start < b_end and b_start < a_end`）时记录 `OVERLAPPING_EFFECTIVE_WINDOW` 冲突。
- 换版生效判定：仅当后继修订在查询时刻已生效（`ACTIVE` 且窗口覆盖）时，被替代修订才按 `REV_STATUS_SUPERSEDED` 剔除；预发版未生效时，现行版仍可检索并参与出单。

### 1.4 联锁前置细则出单门禁契约 (`interlock_precondition_gate`)
- 倒闸问答依据联锁前置细则出单：对每条 ACL 放行的现行修订，逐个核验其 `requires_rev_ids` 前置细则。
- 门禁判定（按序）：前置细则缺失 → `PRECONDITION_MISSING`；操作员无权查阅 → `PRECONDITION_ACL_DENIED`（屏蔽其编号与正文）；前置细则已作废 → `PRECONDITION_REVOKED`；前置细则已被生效新版替代 → `PRECONDITION_SUPERSEDED`（不直接沿用新版，待重新核验）；前置细则不在生效窗 → `PRECONDITION_NOT_EFFECTIVE`；否则 `PRECONDITION_SATISFIED`。
- 前置细则作废或检修员无权查阅时，关联操作不得出单；预发版未生效的前置换版不影响原规程出单。
- 当查询的最相关条文未通过门禁时，核对单以 `PRECONDITION_BLOCKED` 拒答并说明受阻原因；受阻原因仅含原因码，不泄露越权细则的编号和正文。

## 2. 检索融合与校准拒答数学规格

### 2.1 两路异构 RRF 融合 (`feeder_clause_fuser`)
- **稀疏 BM25 路**：在合法有效子集上基于预置语料统计（或传入的离线语料文档频率表）计算单文档 BM25 分数（`k1 = 1.5`, `b = 0.75`）。
- **语义特征余弦路**：基于领域概念桶与字符双字/词项确定性哈希投影至固定维度 `D = 64` 实数向量，L2 归一化后计算余弦相似度。
- **RRF 融合公式**：
  $$\text{RRF}(d) = \frac{w_{\text{bm25}}}{k + r_{\text{bm25}}(d)} + \frac{w_{\text{sem}}}{k + r_{\text{sem}}(d)}$$
  默认 `k = 60`, `w_bm25 = 0.55`, `w_sem = 0.45`。由于 `r_*(d)` 仅取决于各路单调排名，任意单路整体放大正常数倍 `c > 0` 不改变最终 RRF 分数与排序。
- **批不变性容限**：单条检索与含 `<PAD>` 填充位的多长度批检索之间，同一有效条文得分绝对差 `< 1e-6`。

### 2.2 校准 Softmax 与 Helmholtz 自由能 (`relay_ground_check`)
- 给定融合原始分向量 $z \in \mathbb{R}^n$ 与校准温度 $T > 0$：
  $$m = \max_i \frac{z_i}{T}, \quad p_i = \frac{\exp(z_i/T - m)}{\sum_j \exp(z_j/T - m)}$$
  $$E(z) = -T \left( m + \ln \sum_j \exp(z_j/T - m) \right)$$
- **拒答门槛**：
  - 全量条文被 ACL 裁剪时返回 `ACL_DENIED`；
  - 查询最相关条文未通过联锁前置门禁时返回 `PRECONDITION_BLOCKED`（附前置受阻原因码）；
  - 无有效修订条文时返回 `ABSTAIN_INSUFFICIENT_EVIDENCE`（附原因 `NO_ACTIVE_EDITION`）；
  - 当 $E(z) > E_{\max}$ 或 $\max_i p_i < p_{\min}$ 或逐句引用支持率 `< min_sentence_support` 时，触发拒答并返回 `ABSTAIN_INSUFFICIENT_EVIDENCE`。

## 3. 状态传播、台账与评估指标

- **乐观锁发版**：`traction_edition_vault` 在 SQLite `BEGIN IMMEDIATE` 中核对 `expected_version == active_version`，失败立即回滚并抛出 `StaleEditionVersionError`；成功后递增 `active_version`、重算 `config_hash` 并同步刷新三处下游缓存。
- **同批复查**：`ask_switching_sop_batch` / `POST /api/rag/ask-batch` 在单一版本快照上复用同一管线逐条复查；无关查询结果与逐条问询一致，且耗时与峰值内存不超过原来的 1.2 倍。
- **哈希链台账**：`entry_hash = SHA256(canonical_json(payload) + "|" + prev_hash)`，初始前驱为 `GENESIS`。
- **离线评估安全分桶 (`substation_rag_eval`)**：
  - `Recall@k` 与 `MRR` 仅在正例非空且存在合法候选池的样本上求均值；
  - 空正例样本单独统计 `ood_abstain_accuracy`；
  - 无权限空检索池单独统计 `acl_abstain_accuracy`；
  - 当可排序样本数为 0 时安全返回 `0.0` 及显式状态码 `EVAL_NO_RANKABLE_CASES`。
