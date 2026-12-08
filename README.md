> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 城轨牵引变电所倒闸规程对话检索系统 (`traction_power_rag`)

面向城市轨道交通牵引变电所供电检修员的纯 Python 3.11 标准库倒闸规程对话检索与合规核验引擎。系统在检索打分前执行电压等级资质 ACL 裁剪与修订链生效窗解析，对合法有效细则执行稀疏 BM25 + 语义向量特征两路 RRF 融合，并通过温度缩放校准、Helmholtz 自由能拒答与逐句引用溯源生成防越权、防过期引用的操作核对单。

## 核心子系统

- `substation_dialog_lexer`：多轮追问分词、BOM/零宽符与全半角归一化、字符/UTF-8字节精确偏移映射及指代消解。
- `voltage_acl_pruner`：1500V 直流 / 35kV 交流 / 110kV 主变 / 见习观摩四级资质前置裁剪，基于显式优先级格确保顺序无关裁决，并绑定 `config_hash` 缓存。
- `switch_rev_resolver`：规程修订 DAG 环检测（Tarjan/DFS）与严格 UTC 半开生效窗 `[start, end)` 裁剪，自动屏蔽已废止或未生效细则；预发版未生效时现行版仍可检索。
- `interlock_precondition_gate`：联锁前置细则出单门禁，逐条核验 `requires_rev_ids` 前置细则的存在性、生效状态与查阅权限；前置作废或越权时关联操作不得出单，且核对单不泄露越权细则编号与正文。
- `feeder_clause_fuser`：BM25 与语义哈希投影余弦两路异构 RRF 融合，严格保障单条与混长短拼批推理一致（Batch Invariance）。
- `relay_ground_check`：逐句引用溯源核验、极值平移温度缩放 Softmax 校准、Helmholtz 自由能与支持度双重拒答门控（`ACL_DENIED` / `PRECONDITION_BLOCKED` / `ABSTAIN_INSUFFICIENT_EVIDENCE`）。
- `traction_edition_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 事务乐观锁发版与废止规程修订，更新 `config_hash` 并广播失效下游三处缓存。
- `breaker_cite_ledger`：SHA-256 哈希链引用溯源核对单与越权拦截台账，支持 `fsync + os.replace` 原子 JSON 导出。
- `substation_rag_eval`：离线评估 Recall@k、MRR 与引用忠实度，显式分桶安全处理空正例与 ACL 空检索池。

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行端到端标准场景与退化异常场景演示
PYTHONPATH=src python3 -m traction_power_rag.cli demo
PYTHONPATH=src python3 -m traction_power_rag.cli degraded

# 启动 HTTP 服务（容器内 8000，Compose 映射宿主机 19623）
PYTHONPATH=src python3 -m traction_power_rag.server --host 0.0.0.0 --port 8000
```

## HTTP 接口清单

- `GET /healthz`：健康检查与当前版本指纹。
- `GET /routes`：导出全部 HTTP 路由清单。
- `POST /api/rag/ask`：多轮对话检索与引用核对单生成。
- `POST /api/rag/ask-batch`：同一版本快照上的同批复查，结果与逐条问询一致。
- `POST /api/rag/acl-prune`：前置电压资质 ACL 裁剪校验。
- `POST /api/rag/ground`：逐句引用溯源核验与自由能拒答测试。
- `GET /api/editions/state`：查询当前规程版本号、`config_hash` 及修订列表。
- `POST /api/editions/publish`：基于乐观锁发布规程新修订版本。
- `POST /api/editions/revoke`：基于乐观锁作废指定规程修订版本。
- `POST /api/eval/rag`：执行离线检索与拒答指标评估。
- `GET /api/ledger/chain`：校验并返回 SHA-256 引用台账链。
