## 归一化字段预注册

单位为四个 LeRobot v3.0 train 分片中每个原始有效帧，每帧计一次。统计总体标准差（ddof=0），FP64 累积，eps=1e-6。先确定字段再统计。动作尾部重复末帧夹爪、物理位姿增量填零，action_is_pad=True 排除。DDP 哨兵行也排除。连续值正反变换均无限幅。仅环境执行时施加物理约束。

|字段|从 0 起列号|含义|原变换|L30-V1|
|---|---:|---|---|---|
|action|0|x 增量|Min-Max|Z-score|
|action|1|y 增量|Min-Max|Z-score|
|action|2|z 增量|Min-Max|Z-score|
|action|3|roll 增量|Min-Max|Z-score|
|action|4|pitch 增量|Min-Max|Z-score|
|action|5|yaw 增量|Min-Max|Z-score|
|action|6|二值夹爪命令|0/1 → −1/+1|保留 2g−1，末端逆变换还原 0/1 坐标，R05 环境转换 sign(1−2g)，0.5 映射为 0|
|observation.state|0|x|Min-Max|Z-score|
|observation.state|1|y|Min-Max|Z-score|
|observation.state|2|z|Min-Max|Z-score|
|observation.state|3|roll，部署为轴角第一分量|Min-Max|Z-score|
|observation.state|4|pitch，部署为轴角第二分量|Min-Max|Z-score|
|observation.state|5|yaw，部署为轴角第三分量|Min-Max|Z-score|
|observation.state|6|夹爪关节位置 0|Min-Max|Z-score|
|observation.state|7|夹爪关节位置 1|Min-Max|Z-score|

图像、VAE 潜码、文本、有效性掩码、时间和标准高斯噪声均保留各自原坐标。任何速度张量均不使用位置正反变换。
