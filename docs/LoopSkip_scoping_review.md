# 生成式机器人操作策略的自适应推理

**13 篇论文的范围回顾**　·　2026 年 12 月 14 日　·　[按技术想法查重](#prior)　[从论文分歧找优化方向](#ideas)　[原文与检索记录](#sources)

机械臂正在靠近杯子。再算几层，可能让手指对得更准。早点重新观测，可能让机器人及时发现杯子已经移动。机械臂还可以边伸手边计算下一段动作。**时间有限时，该把计算花在改进当前动作、获取新信息，还是让推理和执行更好地衔接上？**

这份回顾把**世界动作模型（WAM）** 和 **视觉语言动作模型（VLA）** 放在一起读。前者借助视频建模学习动作，后者利用视觉语言模型理解场景与指令。两条路线都可能需要反复调用动作网络生成一段动作，因此都面临三个选择。哪些计算在部署时可以省掉？哪些只在操作难点值得做？哪些可以和机械臂的运动同时进行？

## 快速阅读地图

| 主要问题 | 论文及正文入口 | 最值得记住的方法 |
|---|---|---|
| 一次规划的成本从哪里来？ | [01 Diffusion Policy](#p01) | 一次生成一段动作，执行前几步就重新观测 |
| | [03 Fast-WAM](#p03) | 训练时学习预测未来，部署时只编码当前画面 |
| | [04 LoopedWAM / E](#p04) | 共享核心层节省参数，再用蒸馏使多种预算都能工作 |
| 少算几层，丢失的信息怎么补？ | [06 MoLe-VLA](#p06) | 选留关键层，用教师的任务相关特征补偿跳层损失 |
| | [07 Decoupled Early Exits](#p07) | 用提前退出时的表示生成深层动作网络需要的视觉缓存 |
| | [08 FGA-WAM](#p08) | 联合检查视觉和动作的变化，用历史计算近似当前更新 |
| 怎样判断已经算够？ | [05 Looped-WAM](#p05) | 每个去噪步内，逐轮判断继续计算是否划算 |
| | [11 LoopVLA](#p11) | 比对各轮动作和示范，学习在哪一轮停止 |
| | [12 FLUENT](#p12) | 让浅层更早接近深层，再权衡预测差异和迭代代价 |
| 预算该留给生成还是反馈？ | [09 DA-SIP](#p09) | 按当前子任务难度切换求解器与积分步数 |
| | [13 Refinement vs. Replanning](#p13) | 分开测多去噪几次和多观测几次的价值 |
| | [10 Real-Time Chunking](#p10) | 一边执行一边生成，约束相邻两段动作连续 |
| 结果到底能说明什么？ | [02 LIBERO](#p02) | 分开检验物体、空间关系、动作目标与知识迁移 |

想快速了解动态深度，先读 **04 → 05 → 11 → 12**。想改进跳层与缓存，先读 **06 → 07 → 08**。想弄清为什么模型变快了，任务却没更快完成，先读 **01 → 13 → 10**。编号沿用[选文记录](LoopSkip_screening.csv)，按问题组织阅读顺序。

## 一、一次规划的计算量从哪里来？

先区分四个量。策略一次预测 **H 个动作**，最多执行前 **E 个**就重新观测。为了生成这一整段动作，模型可能进行 **N 次去噪更新**，每次更新又经过 **L 层网络**。如果每次都用相同深度，一段动作就要执行 N × L 个动作网络层，另加视觉编码等开销。当 N 为 2 时，同一段动作会被修改两遍。增大 L 是让每次修改用更深的网络，增大 N 是让模型多改几遍，减小 E 则让机器人更早得到新观测。

后文会遇到两种生成方式。**扩散策略**学习怎样从加噪后的动作中去掉噪声。**流匹配策略**学习一个速度场，指引一整块随机噪声逐步变成动作。这里的“速度”描述生成过程中的数值变化，和机械臂的运动速度是两个概念。为便于对读，后文把两类生成过程的更新次数统称为去噪步数，保留各篇自己的训练目标。

<a id="p01"></a>

### 01　Diffusion Policy｜为什么要一次预测一段动作？

Chi 等 · RSS 2023　·　[原文 §II-C、图 4、图 6](https://diffusion-policy.cs.columbia.edu/diffusion_policy_2023.pdf)<!--ref:chi2023--><!--anchor:section:II-C-->

**动机**　同一个推物体的画面里，从左绕和从右绕都可能成功。直接回归一个平均动作，机械臂可能迎面撞上物体。即便每一步都能给出多个合理动作，连续几步之间也可能来回换方向。

**方法**　把整段动作看成一个需要联合生成的样本。训练时给示范动作加噪，网络根据观测和噪声等级学习预测噪声。推理时从随机噪声出发，逐次还原出一段彼此协调的动作。为保留纠错机会，机器人只执行开头一段，再用新观测重新规划。这就是滚动时域控制。

**关键实验**　图 4 的推块案例中，策略能生成左右两种路线，并在一次执行中坚持其中一种。图 6 改变实际执行长度，所测多数任务在 8 步附近取得较好折中。执行太短容易破坏连续性，太长则来不及响应变化。

**结论边界**　图 6 中提到的 8 步指执行长度 E。仅凭这个结果选定预测长度 H 或去噪次数 N，都会把三个独立问题混在一起。

<a id="p03"></a>

### 03　Fast-WAM｜动作预测需要先生成未来视频吗？

Yuan 等 · 2026 · arXiv v2　·　[原文 图 2、§3.3、表 2](https://arxiv.org/html/2603.16666v2)<!--ref:yuan2026--><!--anchor:section:3.3-->

**动机**　世界动作模型把视频预测与动作学习放在一起。早期做法常先生成未来画面，再据此生成动作。效果好可能有两种原因。模型在训练中学到了物体如何运动，或者机器人每次做决定前都需要看到模型想象出的未来。这两种解释对部署成本的要求差别很大。

**方法**　作者用注意力掩码控制训练中的信息流。视频分支和动作分支都能读当前画面，动作分支看不到未来视频，当前帧特征也不会从未来帧读取信息。视频预测仍能训练共享表示，部署时却可直接移除未来视频分支。当前帧只编码一次，动作网络反复使用这些特征。

**关键实验**　LIBERO 上，只用当前画面推理的版本为 97.6%，联合生成视频和动作为 98.5%，先视频后动作为 98.0%。保持首种推理方式，撤掉训练中的视频预测，成功率降到 93.5%。最有解释力的是 97.6% 与 93.5% 这组对照，仅改变训练信号就相差 4.1 个百分点。

**结论边界**　这些结果支持保留训练期的视频监督。三种推理路线之间还存在训练设置和注意力结构差异，无法据此排除显式预测未来对某些任务的价值。

<a id="p04"></a>

### 04　LoopedWAM / LoopedWAM-E｜模型变小了，为什么机器人还在等？

Dao 等 · 2026 · arXiv v3　·　[原文 §§3.2–3.5、图 3、表 4–6](https://arxiv.org/html/2611.25595v3)<!--ref:dao2026--><!--anchor:section:3.5-->

**动机**　存一份权重和运行一次网络是两笔开销。同一组层反复使用，可以减小模型，但相同深度下依然要依次计算。直接砍掉几轮又会让后面的层接收到训练时很少见到的特征。作者想让一个小模型在多种延迟预算下都能用。

**方法**　LoopedWAM 的视觉和动作网络各存 12 个不同的块。开头 3 个、结尾 3 个，中间 6 个可重复 K 轮。K 等于 4 时实际执行 30 层。两侧循环次数可以不同，最后一轮动作总是读取最深一轮视觉特征。

同一篇论文的 **LoopedWAM-E** 通过蒸馏让一份学生模型支持动作循环 1、2、4 轮与去噪 2、5、10 步的九种组合。以两步学生和十步教师为例，每次都从学生当前的动作状态出发，让冻结的教师走五小步。学生学习用一大步逼近这五小步的结果。即使学生已经偏离教师原来的轨迹，也能得到当前位置的纠偏目标。

**关键实验**　同一张 H100、批量 1、10 步采样下，14.2 亿参数的 Dense-30 需 90.5 毫秒，5.8 亿参数的 LoopedWAM 需 91.8 毫秒。另一组训练周期更短的 LIBERO 消融中，保持十步去噪，把四轮模型的动作计算直接减到一轮，成功率只剩 12.3%，经弹性训练后的一轮学生为 93.7%。

再看主实验的弹性学生，固定两步去噪，动作跑 1、2、4 轮的 LIBERO 成功率依次为 95.18%、95.98%、95.63%。在 RoboTwin 2.0 上，同样三个设置则为 89.3%、90.6%、91.5%。

**结论边界**　一份权重能覆盖多个预算，不同任务选出的合适预算也会不同。文中九种配置按预设预算执行，如何根据当前状态在线选预算留给了后续工作。

**把三篇串起来。** [01](#p01) 把一段动作作为生成单位，[03](#p03) 让画面只编码一次、动作反复更新，[04](#p04) 再利用这一成本差异，给重复运行的动作网络分配更小预算。下一步要问的是，若只跳过部分层，后面的网络还能拿到需要的信息吗？

## 二、少算几层后，丢失的信息怎么补？

把网络想成依次修改同一份预测的过程。**跳层**跳过一次修改，后面的层仍可继续运行。**早退**在某处交出结果，后面一整段都不执行。**复用**则从先前的计算中取回一部分结果。这三条路线需要解决不同的信息缺口。

<a id="p06"></a>

### 06　MoLe-VLA｜为什么跳过中间层，有时比提前截断更合适？

Zhang 等 · AAAI 2026　·　[原文 方法、图 2–3、表 3](https://ojs.aaai.org/index.php/AAAI/article/download/38945/42907)<!--ref:zhang2026--><!--anchor:section:Methods-->　·　[作者预印本方法](https://arxiv.org/html/2503.20384v2)<!--ref:zhang2026--><!--anchor:section:3.3-->

**动机**　视觉语言动作模型常用大型语言网络融合画面和指令。若从中间某层直接退出，最后几层对任务语义的加工也一起消失了。对于“拿起左边的红杯”这样的指令，保留哪几层，可能与保留多少层同样重要。

**方法**　把每一层视为一个可选计算单元。STAR 路由器从图像空间结构和文本序列中提取信号，一次给全部层打分。分数最高的若干层按原顺序运行。跳过的层直接传递输入。作者另用 CogKD 蒸馏，让学生重点匹配完整教师和学生都认为与任务有关的特征。

**关键实验**　正式版表 3 在 RLBench 上从 OpenVLA 的 46.7% 出发。线性路由跳层后为 42.6%，换 STAR 后为 45.6%，再加入 CogKD（均方误差与反向 KL 散度）后为 56.4%。只换路由器，成功率仍低于原始模型。

**结论边界**　这组消融提示，研究跳层时应分别验证“选对了层”和“学会了在缺层条件下工作”。结果来自语言主干，动作去噪网络是否也有类似的层分工，仍需单独检验。

<a id="p07"></a>

### 07　Decoupled Early Exits｜视觉网络提前退出，动作网络还能算得更深吗？

Izzo 等 · 2026 · arXiv v2　·　[原文 图 2、§III-B–D、表 II–III](https://arxiv.org/html/2609.29382v2)<!--ref:izzo2026--><!--anchor:section:III-C-->

**动机**　在这篇论文研究的流匹配 VLA 中，动作层要读取对应视觉语言层提供的注意力键和值（K/V）。如果视觉侧在第 16 层退出，动作第 17 层就可能无数据可读。看起来能独立调节的两个深度，实际被缓存绑在了一起。

**方法**　冻结原模型，给两侧的候选出口加小型 Transformer，让中间输出模仿完整网络的末层表示。视觉侧提前退出后，把这个表示送进每个缺失层自己的键、值投影，补出深层动作网络要读的缓存，省去完整的注意力和前馈计算。这样就能分别设置视觉深度、动作深度和去噪次数。

**关键实验**　LIBERO 上，SmolVLA 从 (32, 32, 10) 改到 (16, 24, 3)，A100 上的单次延迟从 798 降到 159 毫秒，成功率从 66.6% 变为 68.2%。表 III 单独研究补缓存，在各自最浅的视觉出口，SmolVLA 和 π₀.₅ 的总运算量分别减少 11.6% 和 54.6%。两种模型原本花在视觉侧的计算比例相差很大。

**结论边界**　第一组延迟同时受三项配置变化影响。论文展示了哪些组合可行，按当前观测在线选择组合仍是作者提出的后续问题。

<a id="p08"></a>

### 08　FGA-WAM｜上一段动作算过的结果，下一段还能用吗？

Kim 等 · 2026 · arXiv v1　·　[原文 图 3、§§3.3–3.4、表 2、附录 E.3](https://arxiv.org/html/2612.12151v1)<!--ref:kim2026--><!--anchor:section:3.3-->

**动机**　相邻两次规划的输入往往相似，逐层重算可能浪费时间。不过，机械臂的动作看起来没变，杯子却可能已经移动。作者分别用上一次规划的视觉条件和动作输入替换当前的对应输入，发现两种替换都可能显著改变层输出，而且不同层的敏感性不同。

**方法**　对每个“去噪步 × 动作层”组合，用少量视觉特征与当前动作做注意力计算，得到能同时反映二者变化的特征。若这些特征与上次实际计算时足够相似，就跳过该层的大部分计算，用最近两次真正算出的残差（该层对输入的改变量）外推本次更新。模型用连续动作块训练以适应复用误差，还会根据实际跳过比例调节下一次阈值。

**关键实验**　表 2 中，Fast-WAM 在 LIBERO 上采用完整推理、固定规则缓存（C³ache）和 FGA 的成功率分别为 96.78%、96.60%、96.48%。换成 LingBot-VA，完整推理为 97.20%，一种固定缓存配置降到 87.55%，跳过比例相近的 FGA 为 95.65%。动态判断的价值在第二种模型上更明显。

**结论边界**　Fast-WAM 跳过 58.65% 的动作计算单元，整次推理运算量只从 2.55 降到 2.11 TFLOPs，约少 17%。视觉开销、相似度判断和设备同步仍要计入实际时间。

**视觉网络到底可以缩到多浅？** [04 表 7](https://arxiv.org/html/2611.25595v3)<!--ref:dao2026--><!--anchor:section:4.5--> 的短训练实验中，视觉四轮、动作一轮为 94.0%，交换后为 91.7%。[07](#p07) 在另一种模型上为提前退出训练了补偿模块，能让更深的动作网络继续读到视觉信息。两组实验同时改变了模型与信息传递方式。真正值得追问的是，下游还需要哪些视觉信息，保留它们要花多少计算？

## 三、模型怎样判断已经算够了？

先把三个相近的名字对上。**LoopedWAM**（Dao）在一份模型上提供多种预算。**Looped-WAM**（Yang）在去噪过程中决定要不要再跑一轮。**LoopVLA**（Shen）让多模态表征反复细化，学习各轮预测有多可靠。

<a id="p05"></a>

### 05　Looped-WAM｜每次去噪都要把循环跑满吗？

Yang 等 · 2026 · arXiv v1　·　[原文 §§3.2–3.3、表 2、表 5、附录 B.1 表 9](https://arxiv.org/html/2611.36219v1)<!--ref:yang2026--><!--anchor:section:3.3-->

**动机**　接近目标、对准物体、完成抓取所需的精度可能不同。同一次动作生成里，噪声很大和动作接近成形时，多跑一轮的收益也可能不同。固定轮数让所有状态付出同样成本。

**方法**　作者让不同循环深度共用一个输出模块，并给中间预测也加训练损失。随后冻结主干，把所有轮都跑一遍，找出“流匹配损失加深度代价”最小的轮次。负责做决定的小网络称为门控。它在目标轮之前学会继续计算，到目标轮时学会退出。若继续与退出的代价几乎相同，这条训练样本的权重也较低。

部署时，动作网络在每个去噪步重新决策。第一轮根据动作隐状态、已用深度和噪声水平判断。后续各轮额外观察隐状态与上一轮的差值，判断再算一轮是否划算。

**关键实验**　在引入多种分布变化的 LIBERO-Plus 上，固定三轮为 70.45%，自适应最多四轮、平均执行 2.59 轮时为 71.47%。换到 RoboTwin 2.0，固定版和自适应版分别为 92.8% 和 92.6%。作者另观察到，五个较难任务的十种任务与场景组合中，自适应版在八种情况下取得了最少的平均完成步数。

**结论边界**　这是“每个去噪步根据中间状态选择循环深度”的直接先例。平均轮数、环境步数和真实延迟各有不同含义。用 2.59 轮去线性折算整局加速，缺少计时依据。

<a id="p11"></a>

### 11　LoopVLA｜怎样让模型知道此时的表征已足够生成动作？

Shen 等 · 2026 · arXiv v2　·　[原文 §§3.2–3.4、式 12–15、表 1](https://arxiv.org/html/2605.09948v2)<!--ref:shen2026--><!--anchor:section:3.3-->

**动机**　伸手接近目标时，精确的空间位置可能比更多高层语义更有用。即便相邻两轮动作很像，也可能是两轮都错。作者希望用动作质量告诉模型何时已经算够，但示范中没有标注最佳停止轮次。

**方法**　在视觉语言表征上反复运行同一组层，每轮既预测动作，也给出停止分数。先联合训练表示与动作，再冻结其余模块，专门校准停止分数。某轮的动作与示范越接近，分到的目标概率就越高。预测时，每一轮只从前面轮次剩下的概率中分走一部分。模型学习整组概率，允许多个出口都合理。

推理时有两种选择。可以算完所有轮次再选概率最高的动作，也可以一边算一边累计停止概率。若当前最佳轮的概率已经超过剩下所有概率之和，未计算的轮次就不可能反超，此时可提前停止。论文另设累计概率阈值以更早退出。

**关键实验**　在 LIBERO 上，同一 LoopOFT 配置算完再选为 96.0%、每秒 10.93 次预测，提前停为 95.3%、每秒 12.15 次预测。前者能选回更合适的中间动作，但要算完所有轮次。后者才实际省掉了后面的计算。

**结论边界**　从示范误差学习停止有一个前提，示范动作能代表好动作。如果同一场景允许左右两条路线，另一条路线也可能完成任务。这个问题可对照 [01 的推块案例](#p01)。

<a id="p12"></a>

### 12　FLUENT｜既然最终结果已经不错，能不能更早算出它？

Seo 等 · 2026 · arXiv v1　·　[原文 §§3.2–3.4、§4.1 式 7、§4.4 表 2](https://arxiv.org/html/2611.33722v1)<!--ref:seo2026--><!--anchor:section:4.1-->

**动机**　循环网络各轮共享权重。为了让第二轮更准而更新权重，第八轮也会变，甚至会退化。随着浅层能力改变，原来决定何时退出的规则也会过时。作者研究怎样同时改善早期预测、保住原有能力并更新停止规则。

**方法**　以 RD-VLA 的动作头为例。冻结初始模型，用它第八轮的动作教学生第二轮，同时要求学生第八轮继续贴近同一教师。训练停止门时换一个参照，衡量每轮动作与**当前学生最终预测**的归一化均方误差，再加迭代成本。这样做可利用已有策略的预测，无需人为标注理想停止时刻。

**关键实验**　LIBERO 上按各自停止规则运行，RD-VLA 和 FLUENT 分别平均执行 6.27、3.97 轮，成功率为 91.9%、93.5%。更能解释机制的是固定四轮的对照，成功率从 82.2% 升到 92.3%。两边都不能择时退出，差距说明浅层预测本身也变好了。

**结论边界**　论文按任务套件分别训练动作头。迭代数只覆盖动作头，不能直接换算成整套系统的时间降幅。若深层模型存在稳定错误，模仿它也可能把错误传给浅层。

### 把三种停止规则放到同一场景里

假设机械臂可以从左右任一侧拿起物体。示范从左走，模型最后一轮从右走，浅层恰好也选择了右边。这是一个帮助理解监督信号的设例。

| 论文 | 训练时拿什么判断“好” | 在设例中会发生什么 |
|---|---|---|
| [05 Looped-WAM](#p05) | 当步速度场与训练目标的误差，再加深度代价 | 只有继续计算能带来足够的误差下降，训练目标才会偏向更深的轮次 |
| [11 LoopVLA](#p11) | 不同轮次的动作相对示范的损失 | 如果某一轮更接近左侧示范，它会分到更多目标概率 |
| [12 FLUENT](#p12) | 与当前模型最终预测的差异，再加迭代成本 | 若浅层已经很接近最终的右侧动作，退出代价就可能较低 |

三套训练信号都可以在没有实际执行这个候选动作时获得。它们都不能单独回答“从右边走到底能不能拿起来”。这也是为什么比较停止策略时，离线误差和闭环成功率都值得看。

## 四、预算应该留给动作生成，还是留给下一次观测？

跳层和早退主要改变一次网络计算的成本。也可以改变每个动作块要调用几次网络，或让下一次计算更早开始。去噪步数决定把生成路径分成几段，求解器决定每段怎样走。

<a id="p09"></a>

### 09　DA-SIP｜能否根据当前动作的难度选求解器？

Chun 等 · NeurIPS 2025　·　[原文 §§3.2–3.3、§§4.4–4.6、表 3–5](https://papers.neurips.cc/paper_files/paper/2025/file/49eadcc4a329fc6b74b9f8a82b78cbc3-Paper-Conference.pdf)<!--ref:chun2025--><!--anchor:section:4.6-->

**动机**　机械臂还在远处时，只需大致向目标移动。抓取、对准和持续推动对精度的要求各不相同。全程使用最贵的生成配置会浪费计算，全程采用最便宜的配置又可能在精细动作上失败。

**方法**　作者让标注者判断示范处于什么阶段，据此训练难度分类器。每次规划前从彩色图像和深度图判断阶段，再查表选择积分步数、数值求解器和是否在积分时引入随机性。论文用随机插值方法统一不同生成方式，使同一策略能切换这些设置。

**关键实验**　在 Transport 上，最高与最低固定预算的汇总计算时间分别为 342.54 秒和 73.04 秒，成功率分别为 80% 和 62%。用轻量卷积分类器调度后，只花 77.36 秒就达到 77%。换到 Lift，三者成功率均为 100%。

**结论边界**　与最低预算相比，选择性多算可能很有价值。复现时要留意，§3.3 讲的是三级难度映射，实验表 3 列的是六种状态及各自配置，二者不能互换。多项设置同时改变，也无法把收益归给某一种求解器。

<a id="p13"></a>

### 13　Refinement vs. Replanning｜同一笔预算，用来多改几遍动作，还是更早看下一帧？

Téllez Fernández · 2026 · arXiv v1，研讨会工作　·　[原文 §§4–5、表 1、附录 C.4](https://arxiv.org/html/2611.19034v1)<!--ref:tellez2026--><!--anchor:section:5-->

**动机**　缩减去噪次数能让一次规划更便宜，但如果更频繁地重新观测，图像编码等固定成本也要多付几次。单次推理的运算量不足以决定整局的计算预算。

**方法**　冻结一个 SmolVLA，固定每块预测 50 个动作。分别改变去噪次数 N 和每次实际执行长度 E，先在四个任务上选配置，再在八个留出任务上用相同初态和随机种子做配对比较。统计整局成本时包括失败局和最后只用了一部分的动作块。

**关键实验**　固定 E=2，把 N 从 5 减到 2，成功数从 122/160 升到 139/160，差 10.6 个百分点，在这组任务上的 95% 区间为 +4.4 至 +16.9 个百分点。另看 N=2，把 E 从 2 延到 5，成功数由 139/160 变为 138/160，平均每局运算量从 41.1 降至 16.1 TFLOPs。

**结论边界**　第一项比较事先选定，第二项是看到结果后追加的分析。只差一局无法证明两种执行长度等效。一款冻结模型上的结果也不能推出两步去噪普遍最优。

<a id="p10"></a>

### 10　Real-Time Chunking（RTC）｜如果机械臂不停下来等模型，前后两段动作怎么接？

Black 等 · NeurIPS 2025　·　[原文 §§2–3、图 3–4、§4.2 图 6](https://arxiv.org/html/2506.07339v2)<!--ref:black2025--><!--anchor:section:3-->　·　[会议版](https://proceedings.neurips.cc/paper_files/paper/2025/file/300ccb2187dedd4edcc07f7e76d8e553-Paper-Conference.pdf)<!--ref:black2025--><!--anchor:section:4.2-->

**动机**　同步控制要等旧动作执行完再算新动作，机械臂会停一下。提前启动下一次推理能消除部分等待，却带来一个麻烦，预测算完时机械臂已经移到了别处。若前一段从左绕，新一段改从右绕，直接拼接会突然转向。

**方法**　作者将衔接写成动作序列补全问题。假设推理需要四个控制周期，那么接下来四个动作已由上一段决定。生成新动作时，以这四步为强约束，对其余重叠部分施加逐渐减弱的约束，尚未覆盖的未来段自由生成。这个推理时引导方法无需重训基础策略。

**关键实验**　六项真实双臂任务使用同一基础策略。基线单次模型延迟为 76 毫秒，RTC 为 97 毫秒。尽管多付了引导成本，RTC 在论文测试的各档延迟下都取得最高平均任务吞吐量。作者将吞吐量定义为每局完成的任务比例除以实际用时，再对各局取平均。

**结论边界**　收益与能否重叠计算、动作块间有多少可用重叠区间直接相关。单看生成一段动作花了多少毫秒，会低估这种安排对控制的帮助。

**三篇文章的目标有何不同？** [09](#p09) 花额外判断成本给难动作分配更多生成计算。[13](#p13) 分开计算减少去噪步数和减少规划次数各能省多少运算。[10](#p10) 允许单次推理更慢，换来更少的停顿。读到“加速”时，先找分母究竟是一次网络调用、一次规划、一局任务，还是单位时间内的任务进展。

## 五、同一个基准的成功率，为什么不能直接排名？

<a id="p02"></a>

### 02　LIBERO｜同样是抓取失败，如何区分认错物体和不会操作？

Liu 等 · NeurIPS 2023　·　[原文 图 1、§4.2、§§5.1–5.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c3c666820ea055a77726d66fc7d447f-Paper-Datasets_and_Benchmarks.pdf)<!--ref:liu2023--><!--anchor:section:4.2-->

**动机**　一个机器人刚学会拿杯子，接着学开抽屉。再让它拿杯子时失败了，可能忘了杯子在哪，也可能忘了怎样抓。持续学习需要分别考察物体与位置知识、动作技能，以及学习新任务后保留旧能力的程度。

**方法**　作者构造 130 个带示范的任务。Spatial 用相同物体的相对位置区分目标，Object 更换目标物体，Goal 固定物体和布局、改变要完成的动作目标。三套各 10 个任务。余下的 LIBERO-100 包括 90 个短任务与 10 个长任务。按顺序训练后，作者分别度量新任务学习、旧任务遗忘和全程表现。

**关键实验**　原论文发现，所测持续学习算法往往更能抑制遗忘，顺序微调在向前迁移上却通常更强。哪种视觉编码器表现更好也随知识类型而变。把所有结果压成一个最终成功率，这些差异就看不见了。

**结论边界**　后续常用 Spatial、Object、Goal、Long 四套共 40 个任务评估多任务操作。联合训练后的四套平均成功率能反映这一组任务的完成情况。要评估遗忘还需检查学习顺序和历史成绩，要评估分布变化还需说明扰动条件。

**同一模型也会有两个分数。** [03 的表 2](https://arxiv.org/html/2603.16666v2)<!--ref:yuan2026--><!--anchor:section:4.3.2--> 报告 Fast-WAM 在 2,000 局中为 97.6%。[04 的附录表 A1](https://arxiv.org/html/2611.25595v3)<!--ref:dao2026--><!--anchor:section:A--> 在自己的评测流程中用已发布权重重跑 6,000 局，得到 96.63%。现有资料不足以把这 0.97 个百分点的差距归给某个单独因素。比较改进幅度时，优先找同一论文用相同任务、初态和运行环境做的对照。

<a id="prior"></a>

## 六、按技术想法查重

先把想法拆成四个问题。**在哪个模块省计算？什么时候决定？依据什么信号？跳过后怎样补偿？** 同样叫“动态深度”，在入口选一组层和在每轮结束后决定是否继续，能利用的信息不同。下面按容易写成论文贡献的表述反查原文。

| 准备提出的想法 | 先查哪篇、哪一处 | 已有工作覆盖到哪里 | 继续检索的英文关键词 |
|---|---|---|---|
| 训练视频模型，部署只输出动作 | [03](#p03) 图 2、表 2 | 用注意力掩码阻断动作对未来视频的依赖，保留视频训练信号 | `video co-training` `action-only inference` |
| 一份权重切换多种循环次数和去噪步数 | [04](#p04) §3.5、表 5 | 九种预设组合，共享教师、视觉特征和学生权重 | `elastic self-distillation` `action loops` |
| 随噪声进度改变动作网络深度 | [05](#p05) §3.3 式 6–9 | 每次去噪都能换轮数。退出门读噪声、深度和隐状态变化 | `per-denoising-step` `adaptive loop depth` |
| 提前给整条路径打分，保留深处的层 | [06](#p06) 图 2、表 3 | 输入相关的层子集选择与特征蒸馏，作用在语言主干 | `dynamic layer skipping` `mixture of layers` |
| 视觉浅算，动作仍能深算 | [04](#p04) 式 3、[07](#p07) §III-C | 前者将动作轮次对齐到可用视觉轮次，后者用投影合成缺失缓存 | `decoupled early exits` `KV cache synthesis` |
| 用视觉和动作共同决定跳算 | [08](#p08) 图 3、§3.3 | 一次规划中的每个动作层、每个去噪步均能判断，并用历史残差补偿 | `cross-chunk reuse` `residual prediction` |
| 学一个“已经够好”的停止门 | [05](#p05) 式 7、[11](#p11) 式 12、[12](#p12) §4.1 | 分别用当步生成误差、相对示范质量、与当前深层预测的一致性 | `learned halting` `action sufficiency` `adaptive depth` |
| 按操作阶段少做生成或更早反馈 | [09](#p09) 表 3、[13](#p13) 表 1、[10](#p10) 图 3 | 三篇分别覆盖按难度换求解配置、比较固定执行长度、异步衔接 | `adaptive denoising` `execution horizon` `real-time chunking` |

<details>
<summary>继续查重时，另有四条相邻路线值得核对</summary>

下面四篇来自同一份候选表。这里只核对与想法直接相关的方法，不将它们的实验结果纳入上面的 13 篇综合。

- **如果打算用一层动作网络取代动态深度**，先看 [Ma 等，Faster-WAM §2.1](https://arxiv.org/html/2608.02365v2)<!--ref:ma2026--><!--anchor:section:2.1-->。为让很浅的动作网络读到多层视觉信息，作者用 Lite KV-Fusion 按注意力头学习融合各视觉层的键和值。这是检验复杂路由是否必要的强对照。
- **如果打算联合调节时间、空间和层数**，先看 [Yu 等，AC²-VLA §3.2](https://arxiv.org/html/2601.19634v1)<!--ref:yu2026--><!--anchor:section:3.2-->。面对连续观测的多种冗余，作者把上一动作、当前视觉和指令一起用于特征复用、视觉标记筛选和层执行决策。
- **如果打算用任务回报学计算预算**，先看 [Li 等，ELASTIC §§4.1–4.2](https://arxiv.org/html/2606.31132v1)<!--ref:li2026--><!--anchor:section:4.1-->。为在多试几条候选轨迹和把一条轨迹算得更细之间选择，作者冻结基础策略，用强化学习调节去噪步长和保留的并行候选数。
- **如果打算用去噪不确定性决定执行几步**，先看 [Feng 等，DVAC §3.2](https://arxiv.org/html/2606.03847v1)<!--ref:feng2026--><!--anchor:section:3.2-->。为区分稳定移动和需要重新观测的动作，作者看最后几次去噪得到的干净动作估计的方差，用随近期数据变化的阈值确定稳定前缀。

</details>

**与 LoopSkip 的关系。** 按[项目说明](LoopSkip_LIBERO.md#L55-L75)，它在一次规划开始时选择视觉深度，再在每个去噪步的共享首层后选定后续动作路径，可跳过环内部分层或重复完整核心。视觉选择还会限制后续候选范围。最应核对的组合是 **04 的多预算训练、05 的逐步早退、06 的提前选层、07 的视觉与动作深度解耦**。若写作时还强调视觉和动作联合判断，需要再对读 **08**。这些重合点能帮助缩小研究问题，不能据此断言某个组合首创。

<a id="ideas"></a>

## 七、从已有工作的分歧找优化机会

下面三条是读完论文后提出的假设，尚需实验和更广泛的查重。优先级按能否用较少改动区分原因排列。

### 1. 先弄清停止门在模仿谁

**线索**　[05](#p05)、[11](#p11)、[12](#p12) 对“足够好”给出三种参照。如果深层预测本身会错，用它教门控可能把有价值的浅层输出排除掉。

**最小检验**　冻结一个有多个出口的模型，在相同输入上分别按示范动作和当前最深动作给出口排序。为避免把速度场和最终动作直接比较，先把候选都解码到同一动作空间。优先看两种排序发生分歧的样本，再从同一仿真状态分别执行两条候选，比较完成率和剩余步数。

**怎样决定是否继续**　若分歧很少，改监督信号能影响的决策就很有限。若分歧集中在夹取、放下等时刻，且其中一项参照更能预测成功，再考虑按阶段调整监督权重。

### 2. 只在视觉信息不足时补算

**线索**　[04](#p04) 复用已有视觉特征，[07](#p07) 合成缺失的缓存，[08](#p08) 表明即使动作输入相似，视觉变化也可能使历史更新失效。能否先用廉价缓存，只在它最容易出错时补算真实视觉层？

**最小检验**　固定动作网络与去噪步数，对同一批状态分别用完整视觉、浅层复用和投影合成。先看哪些状态补全真实视觉后会改变动作，再测试廉价的视觉变化信号能否识别这些状态。部署比较要计入判断和补算本身的时间。

**怎样决定是否继续**　若总是使用合成缓存就能达到同样的表现，增加门控可能只会拖慢推理。若只有少数状态需要真实深层特征，选择性补算才值得投入。

### 3. 把多算一轮和提前观测放在同一个预算下比较

**线索**　[09](#p09) 把困难时刻当作需要更细生成的信号，[13](#p13) 提醒我们对同一观测继续去噪可能收益很小。若困难来自物体已经移动，继续加工旧画面可能不如尽早重新观测。

**最小检验**　固定预测长度和策略权重，交叉比较深浅两种计算量、长短两种执行前缀。把静态精确对齐和目标突然移动分开测，记录每局真实耗时、成功率和重新观测次数。若采用 [10](#p10) 的异步方案，另外报告真正阻塞执行的等待时间。

**怎样决定是否继续**　若不同场景偏好的预算分配发生稳定反转，再尝试在线选择。若同一固定配置在各组都占优，优先保留简单方案。

<a id="sources"></a>

## 原文与检索记录

本次范围回顾覆盖 2023 年至 2026 年 12 月 14 日的英文原始研究。以机器人操作中的生成式策略为中心，优先选取有清楚方法对照、能解释计算成本或改变评测判断的工作。主文从 [58 条去重候选](LoopSkip_screening.csv) 中选了 13 篇。查重表后另列 4 条已核对方法的候选，仅作扩展检索入口。

5 篇有正式会议记录。[Fast-WAM 作者主页](https://hangzhaomit.github.io/)另列 NeurIPS 2026 Oral，本文依据 arXiv v2。其余 7 篇按预印本使用。文中数字均为论文作者报告，比较以同文对照为主。检索偏重 arXiv，未作独立双人筛选或全面复现，不能据此排除其他相近工作。

<details>
<summary>13 篇完整题名、作者、版本与出版记录</summary>

**[01](#p01)　[Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://diffusion-policy.cs.columbia.edu/diffusion_policy_2023.pdf)**<!--ref:chi2023--><!--anchor:section:II-C-->  
Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., Burchfiel, B. C. M., & Song, S. (2023). *Robotics: Science and Systems XIX*. [会议记录](https://roboticsproceedings.org/rss19/p026.html) · DOI 10.15607/RSS.2023.XIX.026

**[02](#p02)　[LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://proceedings.neurips.cc/paper_files/paper/2023/file/8c3c666820ea055a77726d66fc7d447f-Paper-Datasets_and_Benchmarks.pdf)**<!--ref:liu2023--><!--anchor:section:4.2-->  
Liu, B., Zhu, Y., Gao, C., Feng, Y., Liu, Q., Zhu, Y., & Stone, P. (2023). *Advances in Neural Information Processing Systems, 36*. [会议记录](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html) · DOI 10.52202/075280-1939

**[03](#p03)　[Fast-WAM: Do World Action Models Need Test-time Future Imagination?](https://arxiv.org/html/2603.16666v2)**<!--ref:yuan2026--><!--anchor:section:4.3.2-->  
Yuan, T., Dong, Z., Liu, Y., & Zhao, H. (2026). arXiv:2603.16666v2. [作者列出的会议信息](https://hangzhaomit.github.io/) · [项目页](https://yuantianyuan01.github.io/FastWAM/)

**[04](#p04)　[LoopedWAM: Looped World Action Models for Elastic Inference](https://arxiv.org/html/2611.25595v3)**<!--ref:dao2026--><!--anchor:section:3.5-->  
Dao, A., Liu, X., Yu, H., Chan Santiago, J. A., & Shang, Y. (2026). arXiv:2611.25595v3. [版本记录](https://arxiv.org/abs/2611.25595)

**[05](#p05)　[Looped-WAM: Efficient Robotic Manipulation via Looped World Action Modeling](https://arxiv.org/html/2611.36219v1)**<!--ref:yang2026--><!--anchor:section:3.3-->  
Yang, J., Wang, Y., Liu, P., Zhuang, X., Xu, W., Deng, J., Zhou, W., & Li, H. (2026). arXiv:2611.36219v1. [版本记录](https://arxiv.org/abs/2611.36219)

**[06](#p06)　[MoLe-VLA: Dynamic Layer-skipping Vision Language Action Model via Mixture-of-Layers for Efficient Robot Manipulation](https://ojs.aaai.org/index.php/AAAI/article/download/38945/42907)**<!--ref:zhang2026--><!--anchor:section:Methods-->  
Zhang, R., Dong, M., Zhang, Y., Heng, L., Chi, X., Dai, G., Du, L., Wang, D., Du, Y., & Zhang, S. (2026). *Proceedings of the AAAI Conference on Artificial Intelligence, 40*(22), 18764–18772. [机构出版记录](https://researchportal.hkust.edu.hk/en/publications/mole-vla-dynamic-layer-skipping-vision-language-action-model-via-/) · [DBLP](https://dblp.org/rec/conf/aaai/ZhangDZHCDDWDZ26.html) · DOI 10.1609/aaai.v40i22.38945

**[07](#p07)　[Decoupled Early Exits for Task-Dependent Compute Allocation in Flow-Matching VLAs](https://arxiv.org/html/2609.29382v2)**<!--ref:izzo2026--><!--anchor:section:III-C-->  
Izzo, R. A., Rubavicius, R., Bardaro, G., Ramamoorthy, S., Matteucci, M., & Suglia, A. (2026). arXiv:2609.29382v2. [版本记录](https://arxiv.org/abs/2609.29382)

**[08](#p08)　[FGA-WAM: Flexible Grounded Acceleration Across Autoregressive and Non-Autoregressive World Action Models through Joint Video-Action Signals](https://arxiv.org/html/2612.12151v1)**<!--ref:kim2026--><!--anchor:section:3.3-->  
Kim, J., Han, S., Wang, D., Zheng, Y., Tang, Z., Liu, Y., Shao, Z., Fu, Y., Jeon, K. E., Chen, Y., Ko, J. H., & Yang, H. (2026). arXiv:2612.12151v1. [版本记录](https://arxiv.org/abs/2612.12151)

**[09](#p09)　[Dynamic Test-Time Compute Scaling in Control Policy: Difficulty-Aware Stochastic Interpolant Policy](https://proceedings.neurips.cc/paper_files/paper/2025/file/49eadcc4a329fc6b74b9f8a82b78cbc3-Paper-Conference.pdf)**<!--ref:chun2025--><!--anchor:section:3.3-->  
Chun, I., Lee, S., Albergo, M. S., Xie, S., & Vanden-Eijnden, E. (2025). *Advances in Neural Information Processing Systems, 38*. [会议记录](https://papers.nips.cc/paper_files/paper/2025/hash/49eadcc4a329fc6b74b9f8a82b78cbc3-Abstract-Conference.html) · DOI 10.52202/085713-1714

**[10](#p10)　[Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/html/2506.07339v2)**<!--ref:black2025--><!--anchor:section:3-->  
Black, K., Galliker, M. Y., & Levine, S. (2025). *Advances in Neural Information Processing Systems, 38*. [会议记录](https://proceedings.neurips.cc/paper_files/paper/2025/hash/300ccb2187dedd4edcc07f7e76d8e553-Abstract-Conference.html) · DOI 10.52202/085713-1122

**[11](#p11)　[LoopVLA: Learning Sufficiency in Recurrent Refinement for Vision-Language-Action Models](https://arxiv.org/html/2605.09948v2)**<!--ref:shen2026--><!--anchor:section:3.3-->  
Shen, B., Yang, K., Wang, H., Yu, Q., Xie, Q., Li, Q., & Wang, Z. (2026). arXiv:2605.09948v2. [版本记录](https://arxiv.org/abs/2605.09948)

**[12](#p12)　[Practice Makes Fluent: Learning to Use Earlier Predictions in Looped Models](https://arxiv.org/html/2611.33722v1)**<!--ref:seo2026--><!--anchor:section:4.1-->  
Seo, M., Kim, H.-S., & Kim, C. (2026). arXiv:2611.33722v1. [版本记录](https://arxiv.org/abs/2611.33722)

**[13](#p13)　[Refinement vs. Replanning: Inference Compute Allocation in Robot Policies](https://arxiv.org/html/2611.19034v1)**<!--ref:tellez2026--><!--anchor:section:5-->  
Téllez Fernández, A. M. (2026). arXiv:2611.19034v1. [版本及研讨会说明](https://arxiv.org/abs/2611.19034)

</details>

<details>
<summary>检索式、筛选口径与扩展查重范围</summary>

使用 Codex 和 academic-research-suite 辅助检索、来源核查和综合。检索同一工作多个版本时只计一次，论文相关方法和实验章节优先于摘要与项目页。网页返回的片段可能重复，以下数量记录本次筛选经过，不代表数据库全量命中数。

九组检索返回 245 段材料。标题行有 arXiv 编号的 138 段合并为 52 篇。沿仓库、会议与题名线索补 6 篇，得到 58 条候选。首次初筛去掉 38 篇，复核 20 篇的相关章节，保留 10 篇核心和 3 篇补读。优先考虑方法相关性，同类方法选择有区分力的对照。没有汇总跨论文效应量。

[筛选表](LoopSkip_screening.csv)保留原始取舍。此次为查重补看了入选范围外的四个方法，Faster-WAM 和 AC²-VLA 在原复核组，DVAC 和 ELASTIC 在原初筛组。后两篇的补看不改变首次筛选记录。四篇均按文中链接所列预印本版本使用。部分 DOI 和 AAAI 下载页无法稳定直连，MoLe-VLA 的方法可参考作者预印本，数值取正式版第 7 页表 3 的可读内容。

学术检索使用 arXiv 全文检索入口，网页检索用来寻找论文与正式出版页。“含编号”按标题行识别，重复片段在该列照计。另用锁定仓库、论文全名、作者、会议、DOI 和对应图表定位原文。网页返回顺序会变，重跑时以候选清单核对。

| 组 | 入口 | 返回段数 | 含编号 | 同组各查询 |
|---|---|---:|---:|---|
| S1 | 学术 | 24 | 24 | `"adaptive" "denoising" layer skipping action experts VLA depth robot manipulation diffusion` <br> `"early exit" dynamic depth denoising VLA action flow matching robots LIBERO compute` |
| S2 | 网页 | 28 | 4 | `Fast-WAM World Action Model action-only LIBERO arxiv` <br> `"looped" action expert "LIBERO" LoopVLA "depth"` <br> `"Looped-DiT" diffusion transformers loop recurrence arxiv` |
| S3 | 网页 | 25 | 4 | `VLA acceleration adaptive denoising skips layers robot action experts dynamic layer flow cache "LIBERO"` <br> `inference compute adaptive diffusion policy denoising depth budget robot manipulation steps action chunk adaptive horizon` |
| S4 | 学术 | 35 | 35 | `"LoopVLA" robot action adaptive loop VLA inference "LIBERO"` <br> `"Looped-WAM" "adaptive" robot diffusion "early" joint layers dynamic denoising` <br> `dynamic depth inference fast WAM "layer" "denoising" robot "Faster-WAM"` |
| S5 | 学术 | 31 | 31 | `"depth" "denoising steps" "flow matching" "action expert" adaptive skip vision language action timestep layer-wise` <br> `"recurrent depth" "flow matching" VLA action "layer skipping" robot denoising adaptive allocation` <br> `adaptive "depth" early exit robot policies diffusion skip layers "timestep" robot LIBERO` |
| S6 | 网页 | 28 | 4 | `robot control receding horizon policy adaptive chunk length LIBERO action chunking optimal execution horizon longer shorter counter evidence` <br> `Diffusion policy Chi receding horizon RSS 2023 action execution horizon ablation` <br> `LIBERO benchmark knowledge transfer 130 tasks NeurIPS 2023` |
| S7 | 网页 | 24 | 4 | `"Faster-WAM" "action" depth adaptive inference architecture layer skips "WAM" robotic` <br> `adaptive world action model depth early exit key reuse video action denoising WAM LIBERO` <br> `"VeloLoop" and "LoopVLA" flow matching robotics` |
| S8 | 学术 | 29 | 29 | `"FGA-WAM" "World Action Models" action expert computation dynamic skip "denoising"` <br> `"LoopedWAM" test-time compute "action" visual depth reducing inference adaptive "layer" robot denoising` <br> `inference-time acceleration WAM layer skipping "action expert" "denoising step" adaptive depth` |
| S9 | 网页 | 21 | 3 | `"per-denoising-step" adaptive layer skip "action" policy dynamic depth robotics denoising "expert" action VLA` <br> `"adaptive" layer skip "action" denoising depth routing "world action" model robot dynamic` <br> `"LoopedWAM" "dynamic" adaptive robot routing layers denoising policy` |

</details>

<details>
<summary>展开查看证据类型和方法局限核对表</summary>

按 academic-research-suite 的证据等级近似分类，原始基准 02 的任务划分是描述性资料（VI）。主文 13 篇引用的模型或配置对照，按受控计算实验近似归为 III。等级针对所引用的证据，无法反映论文的评审状态，也不代表实验已被独立复现。

下表只检查会影响本文判断的段落。“有条件限制”指改变场景或解释方式时可能影响结论。“所读部分未见”只覆盖每篇正文链接标明的章节。每条的具体限制与原文位置见对应的逐篇解读。

| 编号 | 有条件限制（checked: found） | 所读部分未见（checked: none found） | 未系统检查（not checked） |
|---|---|---|---|
| 01、02、05、10、11、12 | 外部效度 | 变量定义 | 假设、内部效度、统计报告、结论克制程度 |
| 03、06、07 | 内部效度，重点是多项设置一起改变 | 变量定义 | 假设、外部效度、统计报告、结论克制程度 |
| 09 | 变量定义、内部效度，难度映射有两种且配置项联动 | — | 假设、外部效度、统计报告、结论克制程度 |
| 04、08 | 外部效度，重点是计时对运行环境的依赖 | 变量定义 | 假设、内部效度、统计报告、结论克制程度 |
| 13 | 外部效度，限单一模型和留出任务 | 变量定义、结论克制程度 | 假设、内部效度、统计报告 |

作者在 01 的 §V 脚注 1 说明 robomimic 实验只用了 22 个初态，在 04 的 §4.3 说明相同计算计时差异可达 15%。08 的主机同步（附录 E.3）和 13 的事后比较（§5、附录 C.4）也由作者指出（author-acknowledged）。其余关于应用边界与因果归属的判断为本文根据研究设计作出的推断（reader-inferred），尚未通过重跑验证其实际影响。

<!--
cross_paper_tensions:
  - pair_id: "CP-001"
    paper_a: "yuan2026"
    paper_b: "dao2026"
    candidate_basis: "shared construct/outcome/measure"
    overlap_topic: "Fast-WAM 的 LIBERO 成功率"
    a_finding: "97.6%，2,000 局"
    a_evidence_pointer: "§4.3 表 2"
    b_finding: "96.63%，6,000 局"
    b_evidence_pointer: "附录 A 表 A1"
    pair_assessment: "conditional_difference"
    resolution_status: "flagged_unresolved"
    scholar_confirmation: "pending"
  - pair_id: "CP-002"
    paper_a: "dao2026"
    paper_b: "izzo2026"
    candidate_basis: "shared RQ subtopic"
    overlap_topic: "较浅的视觉主干能否支持较深的动作专家"
    a_finding: "短训练中，减少视觉环比减少动作环表现更差"
    a_evidence_pointer: "§4.5 表 7"
    b_finding: "SmolVLA 能使用较浅主干和合成缓存"
    b_evidence_pointer: "§IV 表 II"
    pair_assessment: "conditional_difference"
    resolution_status: "resolved_in_synthesis"
    resolution_pointer: "第二节末尾对 04 和 07 的对读"
    scholar_confirmation: "pending"
  - pair_id: "CP-003"
    paper_a: "chi2023"
    paper_b: "tellez2026"
    candidate_basis: "shared RQ subtopic"
    overlap_topic: "执行前缀的长度"
    a_finding: "在所测多数任务中执行 8 步的折中较好"
    a_evidence_pointer: "§V-C 图 6"
    b_finding: "固定 N=2，从 2 步改到 5 步能减少运算量，成功率等效性未验证"
    b_evidence_pointer: "§5 表 1"
    pair_assessment: "conditional_difference"
    resolution_status: "resolved_in_synthesis"
    resolution_pointer: "第四节 13 的结论边界，结合第一节 01 的执行长度消融"
    scholar_confirmation: "pending"
  - pair_id: "CP-004"
    paper_a: "black2025"
    paper_b: "tellez2026"
    candidate_basis: "shared RQ subtopic"
    overlap_topic: "重规划与整局成本"
    a_finding: "异步重叠能够改善任务吞吐"
    a_evidence_pointer: "§4.2 图 6"
    b_finding: "延长执行前缀可减少每局运算量"
    b_evidence_pointer: "§5 表 1"
    pair_assessment: "no_material_conflict"
    resolution_status: "not_applicable"
    scholar_confirmation: "pending"
  - pair_id: "CP-005"
    paper_a: "yang2026"
    paper_b: "shen2026"
    candidate_basis: "shared RQ subtopic"
    overlap_topic: "每轮计算后怎样监督早退"
    a_finding: "用流匹配损失和深度代价选轮次"
    a_evidence_pointer: "§3.3 式 6–9"
    b_finding: "用示范相对损失监督停止分布"
    b_evidence_pointer: "§3.3"
    pair_assessment: "no_material_conflict"
    resolution_status: "not_applicable"
    scholar_confirmation: "pending"
  - pair_id: "CP-006"
    paper_a: "yang2026"
    paper_b: "seo2026"
    candidate_basis: "shared RQ subtopic"
    overlap_topic: "深档是否适合做停止参照"
    a_finding: "训练目标以流匹配损失和深度代价定义"
    a_evidence_pointer: "§3.3 式 6–9"
    b_finding: "以学生自身的最终输出及迭代代价定义"
    b_evidence_pointer: "§4.1"
    pair_assessment: "no_material_conflict"
    resolution_status: "not_applicable"
    scholar_confirmation: "pending"
-->

**交叉核对范围**　围绕预算、停止条件和评测指标，重点核对了 13 篇中的 6 对，涉及 03 与 04、04 与 07、01 与 13、10 与 13、05 与 11、05 与 12。03 与 04 报告值的差异没有单一可确认的解释。其余几对的研究设计或目标不同。没有穷举全部 78 对、共同引文与所有子任务，可能遗漏相反结论，判断也没有经过独立研究者逐对确认。

</details>
