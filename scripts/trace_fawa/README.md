# FAWA 异步加载后约 447 ms 的调度延迟排查

单请求测试中，M1b 把提交加载到 worker 感知完成的时间从 223.2 ms 缩短到
9.9 ms。此后到调度器恢复分配仍有 447.5 ms。当前优先验证 DP8 下的
两轮 dummy batch 能否解释这段延迟。**尚未在 A5 上测得这两轮的实际耗时。**

目录中的 [sitecustomize.py](sitecustomize.py) 用于在现有服务上采集时间线。
M1b 指测试构建在 `get_finished` 中每 1 ms 轮询一次、最多等待 30 ms 的改动。
本目录只提供观测脚本，复测 M1b 时沿用原测试构建。

## 测试记录

使用两节点 A5（950DT），PD 分离，P、D 各 DP8 + TP1，proxy 端口 1999。
模型为 DeepSeek-V4.1-Flash（W8A8/FP8，Engram offload）。aisbench 每条输入
65,505 token，输出 1 token。20 条请求使用 20 个不同的 58,982 token 前缀，
后缀各不相同。并发 20，rr=0。预热后清空 8 个 rank 的 HBM 缓存再测，
剔除首组。各方案的 token 命中率均为 89.85%（1,177,600 / 1,310,680）。

| 方案 | 实测并发 | 平均 TTFT（ms） | P90（ms） | 吞吐（tok/s） |
| --- | ---: | ---: | ---: | ---: |
| vLLM HBM 前缀缓存 | 14.95 | 2,828.9 | 3,645.9 | 345,836 |
| AscendStore DRAM 400 GiB | 15.0 | 2,902.3 | 3,699.3 | 341,052 |
| UCM，32 GB/rank + Posix | 15.6 | 3,469–3,500 | 4,250–4,330 | 约 290,000 |
| UCM，M1b 后 | 15.5–15.7 | 3,323.7 / 3,396.5 | 4,120–4,166 | 约 295,000 |

热身后单请求隔离测试（`data_num=1`）中，HBM 的平均 TTFT 为 1,159.3 ms。
UCM 改前为 1,831.9 ms（+672.6 ms），M1b 后为 1,627.6 ms（+468.3 ms）。
原测试使用同机跨进程单调时钟分段。

| 阶段 | 改前（ms） | M1b 后（ms） |
| --- | ---: | ---: |
| ① 开始匹配到提交加载，含哈希、FA/WA 查找和元数据处理 | 24.0–26.7 | 26.3 |
| ② 提交加载到 worker 感知完成 | 223.2 | 9.9 |
| ③ worker 感知完成到调度器恢复分配 | 438.3 | 447.5 |
| ④ 恢复分配到首 token，含后缀 prefill | 约 1,100 | 约 1,100 |

单请求 vLLM 指标中，HBM 与 UCM 的 prefill 分别为 784.2 和 751.3 ms，
queue 分别为 0 和 490.4 ms，指标口径的 TTFT 分别为 910.8 和 1,367.6 ms。
M1b 后前三段合计 483.7 ms，与 queue 接近。指标和客户端 TTFT 的计时边界不同。

Store 任务加载耗时 p50 为 10.12 ms（460 分片，约 208 MB），后端提交均值为
0.35 ms/任务，分片后端等待均值为 0.09 ms。裸拷贝约 2.2 ms，460 次小拷贝约
14.5 ms，实测 `local_rank_size=1`。这些数据支持先排查完成后的调度路径。

## 为什么先查两轮 dummy batch

在本地 vLLM v0.32.0 和 `6d779a4ff1` 的代码中，可以沿以下路径核对。

1. [UCMFAWAConnector](../../ucm/integration/vllm/hma_connector.py) 的
   `get_finished` 轮询 FA/WA 任务。worker 报告完成与调度器消费结果是两个时间点。
2. [Scheduler](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/core/sched/scheduler.py)
   仍将等待远端 KV 的请求计入未完成请求。正常情况下，引擎有工作可做，
   不满足空闲时阻塞在 `input_queue.get` 的条件。
3. [EngineCore.step_with_batch_queue](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/engine/core.py)
   在队列未满时可能先返回，留到下一轮才消费结果。零 token 步可返回
   `model_executed=False`。DP MoE 的 `DPEngineCoreProc.run_busy_loop` 在仍有
   未完成请求且执行器未休眠时可以调用 `execute_dummy_batch`，随后检查全局状态。
4. vLLM-Ascend `4d0899584` 的 `vllm_ascend/worker/worker.py` 中，
   `NPUWorker.execute_dummy_batch` 调用 `model_runner._dummy_run`。
   其主机侧耗时可能包含执行和同步等待。

使用上述两个 vLLM 版本的引擎循环和模拟 worker 做 CPU 回放，观察到如下顺序。
回放覆盖首轮和第二轮轮询返回完成两种情况，未模拟设备执行时间。

| 队列深度 | 首轮返回完成后，到恢复分配的顺序 | 第二轮才返回完成时，完成后经历的 dummy 次数 |
| --- | --- | ---: |
| 1 | 调度器收取结果 → dummy → 恢复分配 | 1 |
| 2 | dummy → 调度器收取结果 → dummy → 恢复分配 | 2 |

若每轮约 223 ms，两个周期合计约 446 ms，接近实测的 447.5 ms。
提交加载与首次轮询处于同一执行流程，尚无依据假设相位均匀。
仅凭两个耗时的倍数关系，无法判断目标环境的队列深度或每轮耗时。

## 在 P 节点采集

从仓库根目录执行以下命令，再在同一环境中启动原 P 服务。使用装有 UCM
依赖 `wrapt` 的 Python 环境，确保 EngineCore 和 worker 都继承这两个环境变量。
脚本通过 Python 的 `sitecustomize` 加载。如果部署已有同名模块，先核对加载路径，
避免覆盖原有启动逻辑。

```bash
export UCM_FAWA_TRACE_DIR="$(mktemp -d /tmp/fawa_trace.XXXXXX)"
export PYTHONPATH="$PWD/scripts/trace_fawa${PYTHONPATH:+:$PYTHONPATH}"
echo "$UCM_FAWA_TRACE_DIR"
```

先热身，按原口径清 HBM，再发一条 UCM 命中请求。各进程向本地目录写入
`<pid>.log`。在同一主机上按开始时间合并，其他终端可使用上面打印的目录。

```bash
LC_ALL=C sort -n "$UCM_FAWA_TRACE_DIR"/*.log > "$UCM_FAWA_TRACE_DIR/timeline.txt"
grep -E ' loop | get_finished .*recv=\{' "$UCM_FAWA_TRACE_DIR/timeline.txt"
```

前三列依次为单调时钟的开始、结束和耗时，单位均为 ms。后续列给出 DP rank、
PID、方法和事件字段。先看 `loop` 中实际使用的 step 方法和队列深度，再按完成请求
的 ID 和同一 `dp=` 跟踪。不同主机的单调时钟不可直接相减。

| 日志事件 | 如何判读 |
| --- | --- |
| `submit`、`get_finished` | 对齐 FA/WA 提交和含目标 ID 的 `recv`。相邻入口间隔为 `gap_ms`，首条为 `-`。 |
| `schedule`、`step_fn` | 检查 `tokens=0`、`executed=False` 和返回时队列长度 `queued`。 |
| `_update_from_kv_xfer_finished` | 含目标 ID 的 `recv` 表明调度器已收到完成结果。 |
| `execute_dummy_batch`、`npu_dummy` | 分别是引擎调用和 Ascend worker 方法的主机侧耗时，区间可重叠，不能相加。 |
| `_has_global_unfinished_reqs` | 测量全局状态检查，部分轮次可能直接返回。 |
| `_process_input_queue`、`get input_queue block=True` | 查看是否实际阻塞在取输入的路径上。 |
| `_update_waiting_for_remote_kv`、`allocate_slots`、`update_state_after_alloc` | 找到完成后恢复调度的成功分配，排除加载前 `delay_cache=True` 的首次分配。 |

以目标 `get_finished` 的结束时间和恢复分配时间界定③。用调度器接收结果的时间把③
分成两段，分别检查两段内与 dummy、全局状态检查、输入等待和调度重叠的时间。
若引擎调用早于 worker 返回完成，只计算与③重叠的部分。长时间空隙还需检查
worker 输出传递及队列消费。不要将跨进程或嵌套区间直接求和。

若确认启用了异步调度且深度为 2，可在支持该选项的版本上单独加入
`--no-async-scheduling`，保持 M1b、DP 和请求不变。若深度降为 1、dummy 次数
从两次降为一次且③约减半，便支持上述假设。不要单独跳过某个 rank 的 dummy，
以免破坏集合通信顺序。

脚本会记录请求 ID，逐事件写文件也会引入开销，仅用于短时定位。
正式比较 TTFT 时，恢复原来的 `PYTHONPATH`，取消 `UCM_FAWA_TRACE_DIR` 并重启服务。
