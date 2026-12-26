# R16 两级 Block Router 验收结果

**总体 1941/2,000（97.05%）　Long 476/500（95.20%）　对 BS2-42 胜/负 38/38，净 +0 局，+0.00 个百分点**

**B1 同场均值 204.12 ms**，R16 减各基线分别为 F150 -227.30 ms，F60 -34.45 ms，BS2-42 +4.31 ms。

1. 开发集超额误差中，R15 提案占 63.55%，R16 提案占 58.47%、开关占 41.53%，R16 的主要损失在提案。
2. 保持 R15 权重和决策相同，原执行器减优化执行器为 +6.65 ms，配对 95% 区间 [+0.69, +13.09] ms。
3. 建议暂保留 BS2-42，同预算下 R16 的 B1 相对 BS2-42 变化 +4.31 ms，未达到 1,946 局的研究参考下限。

## 闭环对照

|方法|成功数|Long|
|---|---:|---:|
|R16|1941/2000|476/500|
|BS2-42|1941/2000|474/500|
|R15|1939/2000|474/500|
|P42|1938/2000|476/500|
|F60|1937/2000|475/500|
|F150|1941/2000|472/500|

R16 每次只执行接受的路径或 P42。三块提前执行保持总预算为 42 个动作块。只新增一组正式 R16，八个代表波两次冷启动的 64 局不计分。

|对照|范围|配对局数|胜|负|净差|百分点|95% 区间，百分点|精确 p|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|BS2-42|all|2000|38|38|+0|+0.00|[-0.85, 0.85]|1.00000|
|BS2-42|Long|500|14|12|+2|+0.40|[-1.60, 2.40]|0.84502|
|R15|all|2000|15|13|+2|+0.10|[-0.40, 0.65]|0.85055|
|R15|Long|500|7|5|+2|+0.40|[-1.00, 1.80]|0.77441|
|P42|all|2000|7|4|+3|+0.15|[-0.15, 0.45]|0.54883|
|P42|Long|500|4|4|+0|+0.00|[-1.20, 1.00]|1.00000|
|F60|all|2000|32|28|+4|+0.20|[-0.55, 0.95]|0.69888|
|F60|Long|500|9|8|+1|+0.20|[-1.40, 1.80]|1.00000|
|F150|all|2000|33|33|+0|+0.00|[-0.80, 0.80]|1.00000|
|F150|Long|500|15|11|+4|+0.80|[-1.20, 2.80]|0.55720|

逐局匹配套件、任务、初态号和稳定状态哈希，同时核对初噪、首帧、波和槽位。F150 未直接保存输入与本体哈希，其余四条历史路径已额外核对两项。区间采用任务内成对重抽 20,000 次，种子 42，p 值采用双侧精确 McNemar。

## 同卡 B1 同步端到端

|方法|均值 ms|p50|p95|减 R16 的均值差 ms|均值差 95% 区间|均值比|比值 95% 区间|
|---|---:|---:|---:|---:|---:|---:|---:|
|F150|431.42|422.73|492.60|+227.30|[220.39, 234.75]|2.114|[2.065, 2.159]|
|F60|238.57|234.99|273.97|+34.45|[28.30, 40.94]|1.169|[1.136, 1.203]|
|P42|200.26|191.43|250.04|-3.86|[-9.45, 1.79]|0.981|[0.954, 1.009]|
|BS2-42|199.81|193.31|228.46|-4.31|[-8.96, 0.06]|0.979|[0.957, 1.000]|
|R15|211.53|197.85|280.07|+7.41|[0.49, 14.29]|1.036|[1.002, 1.070]|
|R15_opt|204.88|194.16|266.53|+0.76|[-4.42, 5.62]|1.004|[0.979, 1.028]|
|R16|204.12|195.86|246.94|—|—|1|—|

本轮使用 GPU 3（GPU-07690882-4a11-05d3-1d37-985ed2ea27a8），每条路径预热 20 次，交错正逆序计时 120 次，区间按完整同输入轮次重抽。相同优化执行器下，R16 比 R15_opt 改变 -0.76 ms，其中包含选路不同带来的耗时变化。F150 到 F60 的步数减少来自求解配置，不能归功于 Router。

早期插桩的原 R15 在 CUDA 上运行，主机等待编号平均 16.54 ms，路由相关设备时间 1.44 ms。等待和设备计算重叠。优化使用常驻表和异步回读，提交两步共用的条件与第一步固定前段后才读取路径。正式同场无插桩结果为准，模块分解见 results/module_latency.csv。

## 动态执行和墙钟

|方法|请求数|末步 30 层|末步 27 层|使用多条路径的任务数|同局相邻切换率|B4 批次|平均物理调用|占位率|局/小时|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|R15|40409|94.390%|5.610%|34|6.944%|16259|42.304|37.87%|3951.8|
|R16|40226|97.489%|2.511%|28|3.252%|16169|42.117|37.80%|1671.4|

涉及拆分的任务数为 R15 34/40，R16 28/40。逐任务掩码计数、涉及的局数和同局切换见 results/dynamic_tasks.csv。

末步违规 0 次。B4 总物理调用 680,985 次，比每批 42 次多 1,887 次。正式评测墙钟 71.8 分钟，等卡 0.0 秒。各阶段累计 6.14 卡时。跨时段 B4 受共享负载影响，仅用于描述运行成本。

R16 平均整局 15.778 s，p95 为 32.325 s，含超时。按套件成功数为 libero_spatial 486/500，libero_object 492/500，libero_goal 487/500，libero_10 476/500。

## 开发集与复现

Selector 采用块对残差，每折及最终训练均固定 4 轮。Gate 锁定第 14 轮，严格大于 0 才拆分。复用 9,145 条折外提案标签，补算 21,453 条。开发集平均 e 为 0.01390462，固定 P42 为 0.01389225，R15 为 0.01394401。这些数值仅解释离线动作误差。完整分解与分布偏移见 review/diagnosis.md。

部署包为 weights/router.pt 与同目录 router.json，签名见 plans/deployment.json。复现和只读核验分别使用 bash reproduce_commands.sh 和 bash reproduce_commands.sh verify。逐局、逐请求、逐任务和同场计时原始数据均在 results 与 recordings 下。

## 40 项任务

|套件|任务|指令|成功|超时|平均秒|p95 秒|规划次数|拆分率|
|---|---:|---|---:|---:|---:|---:|---:|---:|
|libero_spatial|0|pick up the black bowl between the plate and the ramekin and place it on the plate|50/50|0|18.63|91.98|473|0.00%|
|libero_spatial|1|pick up the black bowl next to the ramekin and place it on the plate|50/50|0|15.95|57.46|692|0.00%|
|libero_spatial|2|pick up the black bowl from table center and place it on the plate|50/50|0|15.69|70.46|601|0.00%|
|libero_spatial|3|pick up the black bowl on the cookie box and place it on the plate|50/50|0|15.38|57.63|535|0.00%|
|libero_spatial|4|pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate|47/50|3|17.38|34.99|917|0.33%|
|libero_spatial|5|pick up the black bowl on the ramekin and place it on the plate|44/50|6|23.72|97.82|808|2.72%|
|libero_spatial|6|pick up the black bowl next to the cookie box and place it on the plate|50/50|0|9.25|10.88|678|0.29%|
|libero_spatial|7|pick up the black bowl on the stove and place it on the plate|49/50|1|12.92|15.68|771|0.13%|
|libero_spatial|8|pick up the black bowl next to the plate and place it on the plate|46/50|4|14.50|38.27|748|0.00%|
|libero_spatial|9|pick up the black bowl on the wooden cabinet and place it on the plate|50/50|0|11.76|13.41|748|0.00%|
|libero_object|0|pick up the alphabet soup and place it in the basket|49/50|1|14.44|21.20|996|0.20%|
|libero_object|1|pick up the cream cheese and place it in the basket|50/50|0|13.54|16.26|781|0.00%|
|libero_object|2|pick up the salad dressing and place it in the basket|50/50|0|14.79|17.84|720|0.97%|
|libero_object|3|pick up the bbq sauce and place it in the basket|50/50|0|15.28|25.77|875|0.11%|
|libero_object|4|pick up the ketchup and place it in the basket|50/50|0|11.60|15.25|875|0.46%|
|libero_object|5|pick up the tomato sauce and place it in the basket|49/50|1|10.64|13.48|846|1.30%|
|libero_object|6|pick up the butter and place it in the basket|47/50|3|12.85|24.35|1021|1.67%|
|libero_object|7|pick up the milk and place it in the basket|50/50|0|10.50|12.99|799|0.63%|
|libero_object|8|pick up the chocolate pudding and place it in the basket|48/50|2|17.10|48.20|1045|0.48%|
|libero_object|9|pick up the orange juice and place it in the basket|49/50|1|17.53|71.46|808|0.00%|
|libero_goal|0|open the middle drawer of the cabinet|50/50|0|10.77|15.55|795|0.00%|
|libero_goal|1|put the bowl on the stove|49/50|1|7.41|8.70|585|2.56%|
|libero_goal|2|put the wine bottle on top of the cabinet|47/50|3|8.77|20.65|679|2.36%|
|libero_goal|3|open the top drawer and put the bowl inside|46/50|4|16.20|28.51|1241|0.00%|
|libero_goal|4|put the bowl on top of the cabinet|49/50|1|9.22|17.09|584|0.00%|
|libero_goal|5|push the plate to the front of the stove|50/50|0|13.56|15.53|778|0.00%|
|libero_goal|6|put the cream cheese in the bowl|47/50|3|14.81|37.87|716|3.63%|
|libero_goal|7|turn on the stove|50/50|0|9.54|22.33|462|8.66%|
|libero_goal|8|put the bowl on the plate|50/50|0|7.16|9.77|483|0.62%|
|libero_goal|9|put the wine bottle on the rack|49/50|1|11.62|14.22|920|0.22%|
|libero_10|0|put both the alphabet soup and the tomato sauce in the basket|47/50|3|23.64|41.76|1916|0.26%|
|libero_10|1|put both the cream cheese box and the butter in the basket|50/50|0|20.76|26.22|1647|1.76%|
|libero_10|2|turn on the stove and put the moka pot on it|48/50|2|22.96|39.37|1609|5.28%|
|libero_10|3|put the black bowl in the bottom drawer of the cabinet and close it|48/50|2|24.17|36.29|1513|7.07%|
|libero_10|4|put the white mug on the left plate and put the yellow and white mug on the right plate|43/50|7|27.67|64.53|1879|4.31%|
|libero_10|5|pick up the book and place it in the back compartment of the caddy|50/50|0|16.79|28.11|1071|9.06%|
|libero_10|6|put the white mug on the plate and put the chocolate pudding to the right of the plate|46/50|4|19.19|48.30|1677|18.78%|
|libero_10|7|put both the alphabet soup and the cream cheese box in the basket|49/50|1|19.94|21.92|1678|1.07%|
|libero_10|8|put both moka pots on the stove|48/50|2|30.67|36.37|2471|1.09%|
|libero_10|9|put the yellow and white mug in the microwave and close it|47/50|3|22.81|45.70|1785|3.59%|
