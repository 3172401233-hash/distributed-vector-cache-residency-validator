# Distributed Vector Cache Residency Validator

面向“向量索引滚动更新、缓存淘汰、tombstone 传播、副本重连和查询策略版本切换”同时发生的场景，提供一个纯 Python 标准库实现的**代次固定参考系统 + 确定性故障验收器**。它不连接真实网络或向量数据库，而是在进程内实现 3 个副本、2 个索引、真实 top-k 计算、线程锁、段引用计数、tombstone 屏障、LRU 候选缓存、查询租约和有界同步队列。

`./run_checks.sh` 会执行编译、27 个 unittest、标准档性能基准和完整验收。最近一次本机运行全部通过：27 个测试 OK；确定性交错矩阵最大收敛虚拟时间 `540 ms`（门槛 `5000 ms`）；真实墙钟收敛 harness 约 `100.58 ms`；验收门中的吞吐保持率 `1.007`（门槛 `>= 0.75`），P99 比值 `0.977`（门槛 `<= 1.15`）；五类内存上限和朴素故障对照均通过。

## 题目风险与对应机制

题面中的故障不是靠“小心加锁”避免，而是把一次查询必须使用的所有状态绑定到同一个不可变索引代次。

| 题面风险 | 本项目的强制机制 | 验收证据 |
| --- | --- | --- |
| 活动查询仍引用旧段，段却被回收 | 每个查询创建 `QueryLease`，并对代次内所有 segment 增加 lease pin；`SegmentStore.reclaim_unreferenced()` 只删除无 lease pin 且无 generation 引用的段 | `active_query_reference_prevents_reclaim`、`active_old_query_still_protected_after_cutover`、`segments_reclaimed_after_lease_end` |
| 新查询从旧缓存返回已删除邻居 | 缓存条目绑定 `generation_id`、`tombstone_version`、`strategy_digest`；查找时三者必须匹配，并用当前 tombstone 集合复查候选；不匹配即 miss，含 tombstone 的条目直接淘汰 | `old_cache_contains_deleted_before_barrier`、`tombstone_cache_no_resurrection` |
| 证据不足的新版本被提升为权威 | `AuthorityManager.promote()` 校验 manifest 摘要、段存在性和 checksum、tombstone 摘要、策略摘要、epoch 单调和完整副本证据；默认需要 2/3 完整证据 | `incomplete_candidate_rejected`、`weak_evidence_rejected` |
| 副本重连的不完整版本覆盖权威 | 副本激活前执行本地完整性校验；缺段、checksum 不符、tombstone/策略缺失都会抛 `IncompleteGenerationError`，当前指针不变；完整制品经同步队列投递后才能激活 | `rejoin_incomplete_cannot_overwrite_authority`、`rolling_generation_converges_within_5s` |
| 多节点同一 top-k 返回不同结果 | 同一代次内使用同一组不可变段、tombstone 快照和策略；结果包含规范候选指纹；战役对 3 个副本的结果和独立参考求值器逐一比较 | `warm_replica_results_consistent`、`cross_replica_topk_consistent` |
| 切换后超过 5 秒才收敛 | 确定性虚拟时间剧本覆盖删除代次、弱证据、坏重连、制品分发和提交传播；另有真实 `time.perf_counter` + 线程负载 harness | `convergence_max_elapsed_ms=540 <= 5000`；`realtime_convergence_elapsed_ms≈100.5` |
| 更新影响其他索引 | `VectorCluster` 按索引隔离 authority、段、tombstone、缓存、租约和队列；`vector-analytics` 在主索引切换期间持续服务 | `unaffected_index_normal` |
| 内存无真实上限 | 段、tombstone、查询引用、候选结果缓存、副本同步队列均有 count 和 byte 双上限；记账失败抛明确异常，资源采样和 invariant checker 硬校验 | `resource_caps_passed`、`resource_cap_gate` |

项目还包含一个刻意不安全的 `naive.py`。它复现了无引用回收导致的段缺失、无版本缓存返回 tombstoned 邻居、单证据提升和部分重连覆盖，以及三个副本结果指纹不同。验收要求这些故障全部被复现，避免只验证安全实现的“自说自话”。

## 代次协议

```text
G0：seg-main v1 + tombstone v0 + dense-topk v1，3 副本完整
  │
  ├─ 预热 canonical query，旧缓存包含 v-deleted-neighbor（rank 1）
  ├─ 创建长查询租约 L0，pin G0 的 seg-main-*
  │
  ├─ 删除 v-deleted-neighbor
  │    └─ G2 = 同一段集合 + tombstone v1 + 同策略；分发、校验、法定人数、提交
  │       新查询的缓存上下文不匹配 G1 旧条目；参考结果不再包含删除向量
  │
  ├─ 尝试提升缺少 seg-missing 的 complete=False 候选 → 拒绝
  ├─ 尝试只用 replica-a 的证据提升 G3 候选 → quorum 不足，拒绝
  ├─ replica-b 应用 gen-rejoin-partial（seg-ghost）→ 完整性校验失败，保留 G2
  │
  └─ 完整滚动候选 G4：seg-new-* + tombstone v1 + dense-topk v2
       ├─ 经每副本有界 SyncQueue 投递 segment/tombstone/strategy/manifest
       ├─ drain 后收集 3 份完整 ReplicaEvidence
       ├─ AuthorityManager 原子切换当前权威并投递 commit
       └─ 所有副本激活 G4、队列清空、同一 query 指纹一致

L0 结束并释放 pin；退役 G1/G2 的 generation retention 后，旧 seg-main-* 才被 GC
```

回滚或内容相同的重建也必须使用新的 monotonic `epoch/generation_id`；旧缓存条目的精确代次绑定不会因为内容相似而重新生效。

## 有界资源默认值

所有默认值集中在 `vector_residency_validator.models.Limits`，可在代码中覆盖。

| 资源 | 默认上限 | 强制点 |
| --- | ---: | --- |
| 向量段 | 96 个 / 16 MiB | `SegmentStore.add()` 与 `MemoryLedger` |
| tombstone | 4096 条 / 2 MiB | `TombstoneStore.add()` |
| 活动查询引用 | 512 个 / 8 MiB | `QueryReferenceRegistry.acquire()` |
| 候选结果缓存 | 256 个结果集、4096 个候选、4 MiB | `CandidateResultCache.put()` LRU + 三类上限 |
| 副本同步队列 | 128 条消息 / 2 MiB | `SyncMessageQueue.put()` |
| 权威证据法定人数 | 2/3 | `AuthorityManager.promote()` |
| 收敛预算 | 5000 ms | 战役和真实墙钟 harness 断言 |
| 吞吐 / P99 SLO | 0.75 / 1.15 | `benchmark.py` 与 acceptance gates |

超过上限时不会无限排队或静默越界：段/tombstone/引用/缓存会抛 `ResourceLimitError` 子类，同步队列抛 `QueueFullError`。缓存达到条目、候选数或字节上限时按 LRU 淘汰；被活动租约固定的段不受缓存淘汰或普通 GC 影响。

## 一分钟运行

```bash
# 完整检查：编译、27 个测试、标准基准、完整验收
./run_checks.sh

# 只跑测试
python3 -m unittest discover -s tests -v

# 快速验收并写 artifacts/vector-residency-report.json
python3 -m vector_residency_validator check --quick --profile fast

# 完整验收（标准基准 + 4 个交错种子）
python3 validate.py acceptance

# 单独运行性能基准
python3 -m vector_residency_validator benchmark --profile standard \
  --output artifacts/benchmark-standard.json

# 运行单个确定性混沌战役
python3 -m vector_residency_validator campaign --seed 7 --quick
```

验收命令任何门失败都会返回非零退出码。报告中的 `gates` 是机器可读结果，`primary_campaign.checks` 保存每个不变量的触发细节，`naive_baseline` 保存故障对照，`performance` 保存 P50/P99、吞吐和模型口径。

## API 示例

```python
from vector_residency_validator.cluster import VectorCluster
from vector_residency_validator.fixtures import build_fixture, canonical_main_query
from vector_residency_validator.models import Limits

fixture = build_fixture()
cluster = VectorCluster(Limits())
cluster.bootstrap_index(
    fixture.main_index,
    fixture.main_segments_v1,
    (),
    fixture.strategy_v1,
)

request = canonical_main_query(fixture.strategy_v1)
results = cluster.query_all_replicas(fixture.main_index, request)
assert len({result.fingerprint for result in results}) == 1
```

长查询可以显式持有响应上下文，直到旧段使用完毕：

```python
replica = cluster.indexes[fixture.main_index].replicas["replica-a"]
with replica.query(request) as response:
    _ = response.result
    # 此处旧 generation 的 segment 一定仍被 lease pin 住
# 退出 with 后释放查询引用和 segment pin
```

## 目录结构

```text
vector_residency_validator/
  models.py        # Segment/Tombstone/Generation/Lease/Candidate/SyncMessage/Limits
  hashing.py       # canonical JSON、SHA-256、距离、稳定 top-k、百分位
  errors.py        # 资源、代次、证据和不变量错误
  budget.py        # MemoryLedger、BoundedQueue、SyncMessageQueue
  residency.py     # SegmentStore、TombstoneStore、QueryReferenceRegistry
  cache.py         # 代次/tombstone/策略感知的 LRU 候选缓存
  generation.py    # StrategyRegistry、GenerationManifest、AuthorityManager
  service.py       # Replica 查询路径、租约、结果指纹和响应生命周期
  cluster.py        # 多副本集群、同步队列、证据收集、提升和收敛
  fixtures.py      # 确定性向量、删除近邻、新旧段和第二索引
  invariants.py    # 独立参考求值器与集群巡检
  naive.py         # 不安全基线和事故复现
  scenario.py      # 混沌战役、交错矩阵、并发压力和真实墙钟收敛
  benchmark.py     # 基线/切换窗口配对吞吐与 P99
  acceptance.py     # 汇总门限并写 JSON 报告
  cli.py           # check/acceptance/benchmark/campaign 命令
tests/             # 27 个 unittest
run_checks.sh      # 一键验证
validate.py        # 根目录验收入口
pyproject.toml     # 标准库项目元数据，无第三方依赖
```

## 性能数字的口径

基准中的控制面计时是真实 `time.perf_counter_ns()` 测量，查询本身也真实执行确定性 top-k 扫描。端到端 SLO 模型在此基础上为每次查询加入固定 `5000 us` 的段读取/网络服务步长，用来代表离线进程无法覆盖的生产存储和网络延迟，并降低共享容器调度噪声对 P99 比值的影响。报告同时保留 `baseline_control_p99_us`、`disrupted_control_p99_us` 和原始 QPS；接入真实向量数据库、网络和副本存储后，应把固定步长替换为实测延迟，再跑同一组门限。

确定性战役中的 `convergence_elapsed_ms` 是显式虚拟时间，用于可重复地验证协议顺序和 5 秒预算；`run_realtime_convergence()` 另外使用真实线程、`time.sleep` 传播延迟和并发的第二索引负载测量墙钟收敛，本机约 `100 ms`。

## 生产集成边界

这个仓库是可运行的协议参考和验收器，不是完整分布式数据库。落到生产时应保留以下边界，并用真实适配器替换进程内对象：

- `GenerationManifest` 的摘要和证据协议映射到 Raft/共识或控制面版本提交；
- `SegmentStore` 的 pin/引用计数映射到段文件 mmap/句柄和 GC 租约；
- `SyncMessageQueue` 映射到副本复制流和有界反压队列；
- `CandidateResultCache` 映射到各节点本地查询缓存，但代次、tombstone 屏障和策略摘要校验不能省略；
- `benchmark.py` 替换为真实客户端压测，保留基线窗口与切换窗口的配对比较。
