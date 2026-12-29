# R23 原生与框架闭环核验

run_id 为 `R23_20261228_170352_8290af20a979`。实现和版本见 [harness_api.md](harness_api.md)。

## clean 工程局

场景键 `engineering.click_bell.clean.23000000`，候选种子 23000000，原生指令 “Direct the right arm to click the blue bell with glossy finish's top.”。
框架 eval ID 为 `R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e`。SQLite 领取行号 0，shard 0，session `2b736cdd-51b4-45df-9050-fa0762724544`，episode `cf224898-e20b-497e-aebd-91379529f9f8`。
环境 PID 2059916 使用渲染设备 `GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a`，Vulkan PCI `0000:d0:00.0`。预测 PID 2024374 使用 `GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2`。

|入口|实际规划|控制步/任务上限|原生终局|成功位|建场至终局 s|
|---|---:|---:|---|---:|---:|
|作者 deque|3|55/400|eval_success|1|166.613|
|harness|3|55/400|eval_success|1|167.037|

第一包请求于北京时间 2026-12-28T17:20:40.319+08:00。客户端与服务端逐字节核对三路 RGB、本体和原始指令。噪声 SHA-256 为 `85c365abcaf0154bfe45d3fda53cfd614263ea230a27fdbc76a5fe8b117379e9`。服务实际调用 60 块，两次分别按原槽 0–29、0–29 顺序执行。32×14 动作包 SHA-256 为 `af72dedd7e5ca82f06fea2eb96a8bdee65cf67164a3d8648ad194ccfa17a9dac`。本局累计调用 180 次。

第一条绝对 qpos 命令为 `[0.0018464194145053625, 0.00414889445528388, 8.214348054025322e-05, -0.00041081864037550986, -0.000130187559989281, 0.002719934331253171, 0.999376654624939, -0.0010491255670785904, -0.004780778661370277, 0.0029575908556580544, 0.004433243535459042, -0.0003316856164019555, 0.002825575415045023, 0.997460663318634]`。
环境在执行前的状态为 `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]`，执行后为 `[0.0018464194145053625, 0.00414889445528388, 8.214348054025322e-05, -0.00041081864037550986, -0.000130187559989281, 0.002719934331253171, 0.999376654624939, -0.0010491255670785904, -0.004780778661370277, 0.0029575908556580544, 0.004433243535459042, -0.0003316856164019555, 0.002825575415045023, 0.997460663318634]`。

第 24 个命令在 2026-12-28T17:20:47.295+08:00 执行完成。重新观测时刻为 2026-12-28T17:20:48.134+08:00。第二次服务请求于 2026-12-28T17:20:48.143+08:00 抵达。新本体向量与上一次执行后逐元素相同，和上个规划边界相比有变化的相机为 `['head', 'left', 'right']`。新本体向量为 `[-0.0018449433846399188, -0.0010431609116494656, -0.0014714478747919202, -0.00033671813434921205, -0.0009709965670481324, 0.00058569828979671, 1.0, 0.2172008603811264, 1.7834829092025757, 1.470914602279663, -1.0695607662200928, 0.0035450535360723734, 0.22765527665615082, 1.0]`。

同噪声核验通过。两端复核字段全部精确一致。

* 原生逐步记录 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/native/native_clean_302552f079/engineering.click_bell.clean.23000000/controls.jsonl`
* 框架逐步记录 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/controls.jsonl`
* 仿真反馈 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/sim_steps.jsonl`
* 客户端请求 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/requests.jsonl`
* 服务端请求 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/service_requests.jsonl`
* 首包输入、动作及张量目录 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/plans/0000`
* 原始数据库 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/recording-R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e.sqlite`
* 复核报告 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/checks/clean_pair.json`

## randomized 工程局

场景键 `engineering.click_bell.randomized.23010000`，候选种子 23010000，原生指令 “Click the top center of the palm-sized bell.”。
框架 eval ID 为 `R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb`。SQLite 领取行号 0，shard 0，session `10587852-a1f1-4f4d-a34d-51a762186605`，episode `3b41ca9f-0bee-4ecb-8631-db1a7d803d34`。
环境 PID 2599100 使用渲染设备 `GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a`，Vulkan PCI `0000:d0:00.0`。预测 PID 2561489 使用 `GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2`。

|入口|实际规划|控制步/任务上限|原生终局|成功位|建场至终局 s|
|---|---:|---:|---|---:|---:|
|作者 deque|3|55/400|eval_success|1|128.023|
|harness|3|55/400|eval_success|1|158.600|

第一包请求于北京时间 2026-12-28T17:26:25.228+08:00。客户端与服务端逐字节核对三路 RGB、本体和原始指令。噪声 SHA-256 为 `85c365abcaf0154bfe45d3fda53cfd614263ea230a27fdbc76a5fe8b117379e9`。服务实际调用 60 块，两次分别按原槽 0–29、0–29 顺序执行。32×14 动作包 SHA-256 为 `4add0a4dfbab8950fab1b8d11758358c3dc066fbdb535ca5225a8d7833e74f66`。本局累计调用 180 次。

第一条绝对 qpos 命令为 `[0.0018464194145053625, 0.012049575336277485, 0.0031583465170115232, -0.005881111137568951, -0.000130187559989281, -1.8526689018472098e-05, 0.999376654624939, -0.00033961847657337785, 0.0032198624685406685, 0.0029575908556580544, -0.002611581701785326, 0.000733192078769207, -0.004240951035171747, 0.997460663318634]`。
环境在执行前的状态为 `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]`，执行后为 `[0.0018464194145053625, 0.012049575336277485, 0.0031583465170115232, -0.005881111137568951, -0.000130187559989281, -1.8526689018472098e-05, 0.999376654624939, -0.00033961847657337785, 0.0032198624685406685, 0.0029575908556580544, -0.002611581701785326, 0.000733192078769207, -0.004240951035171747, 0.997460663318634]`。

第 24 个命令在 2026-12-28T17:26:31.875+08:00 执行完成。重新观测时刻为 2026-12-28T17:26:32.672+08:00。第二次服务请求于 2026-12-28T17:26:32.677+08:00 抵达。新本体向量与上一次执行后逐元素相同，和上个规划边界相比有变化的相机为 `['head', 'left', 'right']`。新本体向量为 `[-0.3416030704975128, 1.6403234004974365, 1.1832151412963867, -0.9738777875900269, 0.0004449572879821062, -0.3384700119495392, 0.9999864101409912, -0.0013273160438984632, -0.004660407546907663, -0.002949628746137023, 0.00019589978910516948, -0.0003151281562168151, 0.00011313170398352668, 0.9981525540351868]`。

同噪声核验通过。两端复核字段全部精确一致。

* 原生逐步记录 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/native/native_randomized_e0de594ac1/engineering.click_bell.randomized.23010000/controls.jsonl`
* 框架逐步记录 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/episodes/3b41ca9f-0bee-4ecb-8631-db1a7d803d34/controls.jsonl`
* 仿真反馈 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/episodes/3b41ca9f-0bee-4ecb-8631-db1a7d803d34/sim_steps.jsonl`
* 客户端请求 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/episodes/3b41ca9f-0bee-4ecb-8631-db1a7d803d34/requests.jsonl`
* 服务端请求 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/episodes/3b41ca9f-0bee-4ecb-8631-db1a7d803d34/service_requests.jsonl`
* 首包输入、动作及张量目录 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/episodes/3b41ca9f-0bee-4ecb-8631-db1a7d803d34/plans/0000`
* 原始数据库 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/recording-R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb.sqlite`
* 复核报告 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/checks/randomized_pair.json`

## 同清单吞吐与重置

|运行|进程 / 副本 / shards / B|有效局|总时长 s|有效局/h|建场均值 s|排队均值 / P95 ms|模型峰值 MiB|进程合计采样峰值 MiB|异常数 / 尝试数|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|单环境|1 / 1 / 1 / 1|2|203.762|35.34|74.007|0.19 / 0.22|3470.6|10144|0/2|
|多环境|2 / 1 / 2 / 1|2|207.243|34.74|150.230|749.47 / 3371.64|3470.6|15570|0/2|

同一输入清单从首次开始建场计时至最后一个原生终局，包含专家筛选、二次建场、推理、仿真与录制，不含加载常驻模型。模型峰值取 PyTorch 实际分配高水位，进程合计使用每 5 秒 nvidia-smi 采样的本轮进程，短峰可能漏采。排队时间从服务端完成解码计算至开始单请求处理，不能据此推断独立 B1 延迟。

本次并发测试在各分片完成第一帧观测后同步开始推理，等待时间计入总墙钟。单环境连续重置可复用已初始化的仿真资源。
这是同清单工程测试。局数和各进程的首次初始化开销会影响吞吐估计。
输入行逐项一致，重建后场景、相机和首帧哈希精确相同的局数为 2/2。

* `R23_20261228_170352_8290af20a979_eng_single` 的录制原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_single/recording-R23_20261228_170352_8290af20a979_eng_single.sqlite`。
* `R23_20261228_170352_8290af20a979_eng_parallel` 的录制原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_parallel/recording-R23_20261228_170352_8290af20a979_eng_parallel.sqlite`。

同一环境 PID 3387435 由 `engineering.click_bell.clean.23000000` 切换至 `engineering.click_bell.randomized.23010000`。前一局还有 17 条可执行命令。后一局从第 0 次请求开始，第一条命令逐元素等于其新动作包行 0。指令分别为 “Direct the right arm to click the blue bell with glossy finish's top.” 和 “Click the top center of the palm-sized bell.”。
分片 1 与 0 的环境 PID 2952601 和 2952693 同时存活 204.275 秒。两个进程的原生 take_action 调用时间交集之和为 5.159 秒。第 45 与第 55 个控制调用在北京时间 2026-12-28T17:30:44.435+08:00 至 2026-12-28T17:30:44.639+08:00 重叠。二者共享预测服务 PID 2906142。

分片明细、时间戳及显存采样证据位于 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/checks/harness.timing.json`。

## 复算

在本轮 WORK 内执行以下命令。

```bash
source bin/active
python checks/recheck.py --native /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/native/native_clean_302552f079/engineering.click_bell.clean.23000000/result.json --harness /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/result.json --out /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/checks/clean_pair.json
python checks/recheck.py --native /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/native/native_randomized_e0de594ac1/engineering.click_bell.randomized.23010000/result.json --harness /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/episodes/3b41ca9f-0bee-4ecb-8631-db1a7d803d34/result.json --out /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/checks/randomized_pair.json
python checks/throughput.py --single R23_20261228_170352_8290af20a979_eng_single --parallel R23_20261228_170352_8290af20a979_eng_parallel --pair /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/checks/clean_pair.json --pair /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/checks/randomized_pair.json
```
