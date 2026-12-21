# LooSkip 实验目录

每项新实验按开始日期归档到 `YYYY-MM-DD/NN-主题/`。日期取服务器 UTC 时间，序号每天从 01 开始。一次研究的多轮训练、不同随机种子、跨天续跑和断点恢复都放在同一实验目录。

在终端运行下面的命令创建新实验。主题可用中文、字母、数字、短横线和下划线。

```bash
cd /home/jmguo/code/LooSkip
exp=$(bash experiments/new.sh intra-loop-skip) && cd "$exp"
```

示例目录如下。脚本创建实验目录、独立 Git 仓库、`.gitignore` 和记录模板 `README.md`。其余子目录按需创建。

```text
experiments/
├── 2026-12-15/
│   ├── 01-intra-loop-skip/
│   │   ├── README.md
│   │   ├── configs/
│   │   ├── runs/
│   │   ├── checkpoints/
│   │   ├── autoresearch/
│   │   └── reports/
│   └── 02-loop-count/
└── 2026-12-16/
    └── 01-joint-routing/
```

在实验目录中运行和提交代码。先用 `git rev-parse --show-toplevel` 核对仓库根目录。父仓库忽略日期目录，子仓库默认忽略训练产物和自动迭代日志。脚本不会提交、推送或启动实验。使用 Autoresearch 前，先在子仓库提交已验证的基线，便于单独回滚。

将实验假设、基线来源、启动命令和主要结论记入该实验的 `README.md`。共享数据和基础权重可从原工程只读引用，新增文件写入实验目录。复制原工程代码时排除 `.git/` 和 `experiments/`，避免把历史实验复制进新实验。
