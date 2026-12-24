# dev-0.34-layerwise · FAWA 同轮加载与跨请求预取

本分支基于 `dev-0.34` 的 `f9f093b5`。本次先对照 **`sync` 和 `layerwise`**。
两组均按同步命中调度。新模式在同一轮 Forward 内延后 FA 等待，WA 仍在 Forward 前等完。
不需要修改 vLLM、vllm-ascend 或 Store。默认模式仍为 `async`，需要显式选模式。

目标环境为 A5（950DT）两节点、DeepSeek-V4.1-Flash、PD 分离、P/D 各 DP8 + TP1。
以下步骤假定已有可用的 vLLM 0.34.0 + vllm-ascend 0.34.0rc1 服务和 UCM FAWA 配置。
只改 P 节点，保留原模型、量化、存储、PD 传输、D 节点及 proxy（1999）配置。
使用原生调度器，**不要应用仓库里的 0.32 调度器补丁**。

先用单请求确认能否去掉加载引起的空轮，再用不同前缀的排队请求确认能否在计算 A 时加载 B。
最后关掉 trace 测吞吐和 TTFT。下文中的调度示例来自 CPU 回放，A5 上的收益待测。

## 1. 在 P 节点安装并检查版本

在原推理容器内使用服务对应的 Python 环境。已有源码目录可以直接切换分支。

```bash
git clone -b dev-0.34-layerwise --single-branch https://github.com/CoooolHai/unified-cache-management.git
cd unified-cache-management
export PLATFORM=ascend-a5
python3 -m pip install -v -e . --no-build-isolation
export ENABLE_UCM_PATCH=1
git rev-parse --short HEAD
python3 -m pip show vllm vllm-ascend | grep -E '^(Name|Version):'
vllm serve --help=all | grep -F -- '--max-num-inflight-kv-loads'
python3 - <<'PY'
import inspect
from ucm.integration.vllm.hma_connector import UCMFAWAConnector
print(inspect.getfile(UCMFAWAConnector))
assert 'layerwise' in inspect.getsource(UCMFAWAConnector)
PY
```

确认路径指向本次安装，且启动参数存在。构建依赖见[源码安装说明](../../../docs/source/developer-guide/build_from_source.md)。
若 P 节点有多个启动进程，所有进程都要使用相同的分支、模式和参数。

## 2. 在原 P 启动脚本中切换模式

| 模式 | UCM YAML 顶层 `fawa_load_mode` | P 端新增参数 | 验证目的 |
| --- | --- | --- | --- |
| 原始基线 | `async`（默认） | 无 | 统计异步加载后的空轮和排队时间 |
| 同步基线 | `sync` | 无 | 测同一轮加载并计算能省多少等待 |
| 同轮延迟等待 | `layerwise` | 无 | 验证前几层计算能否掩盖批量 FA 搬运 |
| 跨请求预取 | `native_overlap` | `--max-num-inflight-kv-loads 1` | 测 B 的加载能否与 A 的计算重叠 |

按[原有 PD 示例](../../../docs/source/user-guide/pd-disaggregation/distributed_pd.md)，
外层 `MultiConnector` 使用 `kv_producer`，UCM 子项使用 `kv_both`。
把原脚本传给 `--kv-transfer-config` 的整段 JSON 字符串赋给 Bash 变量 `P_KV_JSON`，
保留原来的端口和路径变量展开。下面的片段沿用 UCM 子项中的 `UCM_CONFIG_FILE`，
生成 YAML 副本并更新该子项。Mooncake 等其他子项保持不变。

```bash
: "${P_KV_JSON:?请先设置原 P 节点的 kv-transfer-config JSON}"
MODE=${MODE:-layerwise}
FAWA_ARGS=()
case "$MODE" in
  async|sync|layerwise) ;;
  native_overlap) FAWA_ARGS=(--max-num-inflight-kv-loads 1) ;;
  *) echo "Unknown FAWA mode: $MODE" >&2; exit 1 ;;
esac
FAWA_KV_JSON=$(python3 - "$P_KV_JSON" "$MODE" <<'PY'
import json, sys, tempfile, yaml
cfg = json.loads(sys.argv[1])
children = cfg["kv_connector_extra_config"]["connectors"]
ucm, = [c for c in children if c["kv_connector"] in ("UCMConnector", "UCMConnectorV1")]
ucm.update(kv_connector="UCMConnector", kv_role="kv_both",
           kv_connector_module_path="ucm.integration.vllm.ucm_connector")
extra = ucm["kv_connector_extra_config"]
with open(extra["UCM_CONFIG_FILE"]) as f:
    config = yaml.safe_load(f)
config["fawa_load_mode"] = sys.argv[2]
with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
    yaml.safe_dump(config, f, sort_keys=False)
    extra["UCM_CONFIG_FILE"] = f.name
    print("FAWA", sys.argv[2], f.name, file=sys.stderr)
print(json.dumps(cfg))
PY
) || exit 1
```

将原命令的 `--kv-transfer-config` 换成下面的写法。`P_ARGS` 表示原服务其余参数的 Bash 数组，
也可以直接在原启动命令末尾替换最后两个参数。去掉原有的同名上限，避免传两次。

```bash
vllm serve "$MODEL_PATH" "${P_ARGS[@]}" \
  --kv-transfer-config "$FAWA_KV_JSON" "${FAWA_ARGS[@]}"
```

每次选一种模式，在执行上面的配置生成脚本前设置 `MODE=sync` 或 `MODE=layerwise`，然后重启 P 服务。
确认日志含 `Init UCM FAWA connector` 和 `is_v41_layout=True`。
临时 YAML 路径会打印到标准错误，须对所有 P worker 可读。跨容器时指定共享的 `TMPDIR`。
若直接传入 UCM 配置，跳过生成副本的片段，在 UCM 子项的 `kv_connector_extra_config` 内改模式，
使用上文的类名、角色和模块路径，并按表格加启动参数。

- Ascend 的 `UCMConnectorV1` 在该版本没有转发 `may_load_async`。若日志出现
  `may_load_async() never reached`，检查模块路径和实际使用的调度器。
- `native_overlap` 要求正数上限，先用 1。已加载完但还没开始计算的请求也占用名额。
  保持 `enable_event_sync: true`（默认值）。拿不到有效设备事件时，后续加载可能延迟到 forward 之后。
- 回退时用原 YAML、去掉新增的上限参数并重启 P 服务。原 YAML 未设置模式时默认为 `async`。

### 2.1 验证同轮延迟等待

也可直接在 P 端的 UCM YAML 顶层指定以下配置，保持原有 Store 和 PD 配置。

```yaml
fawa_load_mode: layerwise
```

初版只在 Ascend V4.1、PCP=1、无微批切分、运行时图模式为 `NONE` 的 Forward 尝试延后等待。
保持原本的异步调度设置。若预填充走图模式，用 `--enforce-eager` **同时重测两组**。
不需要 `--max-num-inflight-kv-loads`，也不需要改通用的 `use_layerwise`。
先用 `kv_load_failure_policy=fail`，保持两组的 SWA bounded replay 设置一致。

```text
sync       提交 FA/WA → 等 FA/WA → L0 → L1 → L2 …
layerwise  提交 FA/WA → 等 WA    → L0 → L1 → 等 FA → L2 …
```

每个命中请求沿用一次整批 FA 提交。没有持久化 WA 时不提交 WA。首次 FA 使用层从模型的
`kv_source_layer_ids` 和实际注册的缓存确定，Flash 常见为第 2 层（从 0 编号）。
先确认前面各层只用窗口 KV，再验证 Ascend 能把复合 Attention 回调路由到 UCM。

- 命中时，P worker 的 `FAWA layerwise FA wait at …layers.2.self_attn.v41_attn` 表明实际走到等待点。
- `FAWA layerwise fallback to sync` 表示该路径在 Forward 前已同步等待。检查模型、图模式、PCP、微批及子 Connector 类名。无外部命中时没有 FA 等待日志。
- 如果预期的回调被跳过或顺序异常，Worker 会收回任务并报错。停止测试，改回 `sync`。不要用这轮输出计算性能。

先用固定输入和贪心解码对比多 token 输出、命中长度、失败与无效块计数，再跑下文的单 token 性能测试。
用 1 请求检查时序，随后复测 `N=128 POOL=128 CC=128`，两组均使用 4096 token 预算、清 HBM、全 DRAM。
交替运行两组并记录每轮各 DP 的请求数和实际计算步数。不要把不同图模式或发生回退的样本混在一起。

## 3. 准备一组可重复的 64K 请求

使用 [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/tree/c8af996)
的 `config.py` 配好模型、tokenizer 和 proxy 地址。以下命令在该工具根目录运行。
有现成的预热和测试 JSONL 时可直接复用，分别设置 `WARM` 和 `TEST` 为绝对路径。

```bash
export CASE_DIR=$(mktemp -d /tmp/fawa-data.XXXXXXXX)
export N=128 POOL=128 CC=64
python3 - <<'PY'
import os
from pathlib import Path
from config import MODEL_PATH
from generate_dataset import create_multi_prefix_dataset
out = Path(os.environ["CASE_DIR"])
warm, test = create_multi_prefix_dataset(
    MODEL_PATH, 65536, int(os.environ["N"]), str(out), prefix_flag=1,
    dp=8, repeat_rate=0.9, seed=1, prefix_num=int(os.environ["POOL"]),
)
(out / "warm.jsonl").symlink_to(warm)
(out / "test.jsonl").symlink_to(test)
PY
WARM="$CASE_DIR/warm.jsonl"
TEST="$CASE_DIR/test.jsonl"
wc -l "$WARM" "$TEST"
```

生成器按 65,536 × 90% 生成 58,982 token 前缀，每个前缀重复 8 次用于预热。
正式集的每条请求带不同后缀。记录实际分词长度，历史测试约为 65,505 token，
按 128 token 对齐后外部命中 58,880，剩余 6,625。不同模板可能改变这些数字。

**每个模式、每轮都按以下顺序执行。** 同一对照组复用相同的两份文件。独立隔离各轮的
UCM 测试存储，防止上轮的完整后缀也命中。若无法隔离，换用新后缀并核对命中长度。

1. 只发前缀预热。确认每个 P rank 都已写入所需前缀，等待保存完成、在途请求归零。

   ```bash
   python3 aisbench_test.py --dataset "$WARM" --output_len 1 --concurrency 8 --request_rate 0
   ```

2. 用现有流程清掉全部 8 个 P rank 的 HBM 前缀缓存，保留外部 DRAM。若测试服务已开放
   vLLM 的开发接口，将 `P_URL` 设为 P 服务地址（含协议和端口），对每个独立 P 服务执行并确认返回
   `{"success":true}`。不要发到 PD proxy。若失败，等待请求和保存完成后重试。

   ```bash
   curl -fsS -X POST "${P_URL:?请设置 P 服务地址}/reset_prefix_cache?reset_external=false"
   ```

3. 采集各 rank 的计数器起点，发送正式请求，完成后再次抓取计数器。只统计这段区间的增量。

   ```bash
   python3 aisbench_test.py --dataset "$TEST" --output_len 1 --concurrency "$CC" --request_rate 0
   ```

该工具的 `--prefix_test` 默认紧接着跑全量请求，跳过了中间的清 HBM 步骤。
`--request_rate 0` 取消发请求的速率限制，并发上限仍由 `--concurrency` 决定。

## 4. 先看时间线，再测性能

诊断时按[采集步骤](../README.md#在-p-节点采集)设置 trace 并重启 P 服务。
先测单请求，再发至少 24 个不同前缀的请求。用同一主机、同一 rank、同一请求 ID 关联事件。

```bash
LC_ALL=C sort -n "$UCM_FAWA_TRACE_DIR"/*.log > "$UCM_FAWA_TRACE_DIR/timeline.txt"
grep ' dp=0 ' "$UCM_FAWA_TRACE_DIR/timeline.txt" |
  grep -E ' (loop|schedule|submit|fawa_start|wait_load|get_finished|execute_dummy_batch|npu_dummy) '
```

- **同轮等待**。两组调度均应为 `sync=['A'] prefetch=[]`。检查 `fawa_start` 的结束时间。
  `sync` 的 FA、WA `wait_load` 均在该时间前结束。`layerwise` 的 `deferred_to` 应为目标层，
  FA `wait_load` 在该时间后开始。WA 若存在仍在该时间前等完。
  查看 `ucm:layerwise_batch_load_wait_duration_sum_ms` 观察 FA 等待残余，
  `ucm:layerwise_batch_load_duration_sum_ms` 包含从首个 FA 提交返回到整批等待结束的计算时间。
  这两项均为主机侧耗时。用 NPU profiler 检查拷贝与计算是否重叠，最终比较关闭 trace 后的 TTFT 和吞吐。
- **单请求**。外部命中时，`sync` 和 `native_overlap` 的首次计算应出现 `sync=['A']`，
  同轮有计算 token。对比 `async` 的加载专用零 token 步、dummy 次数与持续时间。
  其他 DP rank 的同步仍可能引发 dummy。
- **连续请求**。当同一 rank 已有 A、B、C 排队且 B 及时完成时，期望看到下列顺序。
  每个请求的 FA、WA 各提交一次。B 转入计算后不应重复加载。时间线能确认同轮下发，
  实际 DMA 与计算是否重叠需查看 NPU profiler。

```text
schedule tokens=6625 compute={'A': 6625} sync=['A'] prefetch=['B']
schedule tokens=6625 compute={'B': 6625} sync=[] prefetch=['C']
schedule tokens=6625 compute={'C': 6625} sync=[] prefetch=[]
```

正式压测前恢复原 `PYTHONPATH`、取消 `UCM_FAWA_TRACE_DIR` 并重启 P 服务。
每档先测同步基线和同轮等待，建议各测至少 3 轮，按相同规则剔除预热数据。单请求档保留每次正式样本。

| 场景 | 请求数 N | 前缀池 POOL | 并发上限 CC | 关注项 |
| --- | ---: | ---: | --- | --- |
| 空闲单请求 | 1 | 1 | 1 | 首次分配、dummy 开销、TTFT |
| 连续预取 | 24 | 24 | 24 | 同 rank 连续两轮是否预取，是否重复提交 |
| 全外部加载 | 128 | 128 | 8、16、64、128 | 平均 TTFT、P90、queue P50、吞吐和实际并发 |
| 历史口径复测 | 128、256、1024、2048 | 64 | 分别为 8、16、64、128 | HBM 复用、DRAM 容量和读盘比例 |

**判断收益。** 先确认请求无失败、固定输入的确定性输出一致、每组外部命中 token 可比。
全外部加载组要求 HBM 命中接近零且无读盘。UCM 各 DP 的缓存独立，若有 rank 读盘，
缩小前缀池和请求数并保持 1:1，或增大 DRAM，单独报告发生读盘的结果。

比较 `native_overlap` 和 `sync` 时，额外记录每步计算 token 数和抢占次数。
建议在现有预算外再对照 `--max-num-batched-tokens 8192` 与 `16384`。
预算够两个后缀时，`sync` 可以同轮计算 A 和 B，预取可能让 B 多等一轮。
若空轮减少但吞吐下降，先查批次利用率，再看加载耗时。详见[调度回放与限制](../README.md#vllm-0340-和-vllm-ascend-0340rc1)。

记录结果时每轮一行，便于比较波动。

```text
commit,mode,token_budget,N,pool,cc_limit,cc_actual,round,ttft_mean_ms,ttft_p90_ms,queue_p50_ms,tok_s,hbm_hit_pct,external_hit_pct,disk_read_pct,preemptions,errors
```
