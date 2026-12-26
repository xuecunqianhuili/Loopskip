# GR1 评测恢复记录

北京时间 2026-12-26 02:51:32，旧运行在第一个场景生成临时 XML 时被隔离检查拦截。评测尚未向策略发出请求，正式局数为零。[原始错误](failure.json) 保留了原进程和日志位置。

在 R13B 的仿真子进程中给 MJCFObject 和 BlenderObject 的输入 XML 建立临时目录与只读来源链接。Robosuite 在解析网格和纹理时继续使用原资产目录。文件审计保持开启。初始验签摘要和旧入口分别保留为 release.sha256.before 与 sim_entry.py.before。

- [独立测试](test.log) 使用原故障对象 bottled_water_11，确认 34 处文件依赖均可读，来源目录文件列表未变化，临时目录已清理。
- [训练及部署复核](verify.log) 重新验签第 10,850 步和部署文件。
- [首次场景](scene.json) 记录新旧签名，原始初态等九个字段与 R13A 归档匹配。首局属于工程验收，不计分。

11:43:54 使用原命令 `./reproduce_commands.sh eval robocasa_gr1` 从部署权重恢复。需要两个任务的加速对照、确定性、续评、显存及同模型速度门禁全部通过才会开始正式计分。实时状态见 [评测进程记录](../../../robocasa_gr1/run/eval.json)。
