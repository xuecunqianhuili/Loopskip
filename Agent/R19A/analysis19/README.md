# R19A 统计接口

`stats19.py` 仅依赖 Python 和 NumPy。所有输出写入调用方传入的域目录。调用方须先通过路径、权重、模拟器、首帧和逐局台账的验签。四路顺序为 F60、U36、P42、BS2-42。域名为 libero、robotwin 和 robocasa_gr1。

## RoboTwin-Dev200 研发子集

`robotwin` 现仅指 RoboTwin-Dev200。每条路径 50 个任务，在 clean、randomized 两种模式下各有 2 个不同的场景，合计 200 局。两种模式各统计 100 局，同时报告 200 局的配对总结果。每个任务和模式内固定两条身份，所有路径共用这些身份。每层只有两局，重抽区间可能退化。该子集不能代表官方完整基准，也不能证明独立泛化或路径等效。

B1 固定 100 组，两个模式下每个任务各一组真实输入。正式计时由 bench19 写入 inputs.json 和 raw.jsonl。统计时再核对输入编号、任务、模式和唯一性，并将 inputs.json 的摘要记录在 timing.json。只有数值样例时 input_coverage_verified 为 false，此结果不可验收。

[原始统计脚本及配套测试](archive/robotwin-10000/) 按变更前原文件保存，文件摘要见 [SHA256SUMS](archive/robotwin-10000/SHA256SUMS)。当前测试在相同合成样例上同时运行两个版本，确认 LIBERO 和 GR1 的成功率、配对、计时、正文及数据摘要完全一致。

## 调用接口

- `summarize(domain, cases, out)` 接收四路记录字典。每行含 id、pairing_key、mode、task、success。id 是共享场景编号，pairing_key 是已核验的完整身份摘要。mode 分别保存 LIBERO 套件名、RoboTwin 模式或 tabletop。success 须为布尔值。完整时生成 summary.json、summary.md、paired.jsonl。数据少于分母或身份不匹配时只写 coverage.json 与 coverage.md，不计算子集成绩。重复身份、异常分母结构或非法数据会抛出 ValueError。
- `timing(domain, groups, out)` 接收按输入组排列的列表，每组含四路，每路含 total_ms 与 modules_ms。后者为同名的模块耗时字典，单位毫秒。调用方保存同卡独占、输入、噪声、任务与模式、次序、预热及加速设置的原始凭据。不要把预热计入 groups。生成 timing.json、timing.md、timing_groups.jsonl。
- 两个函数均返回可直接序列化的字典。读取成绩或报告前核对 status 等于 COMPLETE。主比较位于 overall 下的 comparisons 的 P42 项，方向为 BS2-42 减 P42。speedup 为参照均值除以 BS2-42 均值。成功率检验中 p_text 保留很小的尾概率。模块均值为零时，相应除法结果为空。

闭环先按共享 id 稳定排序，在模式与任务内逐局有放回抽样，用同一组索引同时取四路。各层保持原局数，整体与任务组共享相应重抽。B1 以完整输入轮次为抽样单位，四路和所有模块共享组索引。均重抽 20,000 轮，NumPy default_rng(42)，区间取 2.5% 和 97.5% 分位数。

下列命令仅测试统计实现。所有合成台账及派生的示例成绩都在隔离临时目录中生成并清理。仅保留测试代码签名与断言清单。

```bash
cd /home/jmguo/code/LooSkip/Agent/R19A/analysis19
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 /home/jmguo/miniconda3/envs/loopskip/bin/python -B test_stats19.py
```
