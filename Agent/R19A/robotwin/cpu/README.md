# 两域官方 E 的 CPU 工程核验

[机器人双臂轨迹](robotwin.json) 取 R13B 修复版 000-000 的首帧、关节量和原始 unseen 指令。R13A 归档保留的三路 RGB 与 14 维关节值和本次自检的字段摘要逐项相符。指令使用修复后 R13B 自检清单中的原文。

[GR1 轨迹](robocasa_gr1.json) 取 NVIDIA PhysicalAI Robotics GR00T X Embodiment Sim 的已发布演示，版本为 ea7ac0b68f87da62f1e726771bba0fe74300802f，许可及来源见 [R13B 数据审阅](../../../R13B/robocasa_gr1/review/gr1_data.md)。选择 PnPBottleToCabinetClose 第 0 局第 0 帧。读取原视频及对应 Parquet 和指令表，按官方关节索引从 44 维选取 29 维。帧和状态摘要均核对 R13B 的独立抽检。修复版模拟器自检只留状态和画面哈希，本次使用真实演示做离线核验。

两域均载入官方 E、原生 UMT5、VAE 与统计量。预处理图像和文本编码为 BF16，CPU 前向不使用 CUDA 自动混合精度。每路在相同图像 latent、原生提示、状态与噪声上执行两次独立视觉前向和两步求解。三条整轮路径分别核对原生调度，BS2-42 核对独立显式槽位表。两次比较保存原始视觉槽、真实物理块、键值张量、速度、更新与控制命令摘要。经 [复核脚本](verify_cpu.py) 验证，每域四路逐位通过。CPU 证据只用于工程检查，未计入 GPU 门禁、单请求计时或闭环试次。

```bash
cd /home/jmguo/code/LooSkip/Agent/R19A/robotwin/cpu
./run.sh robotwin
./run.sh robocasa_gr1
python -B verify_cpu.py
```
