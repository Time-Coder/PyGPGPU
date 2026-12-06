# 实现 docs/kernel-and-graph-reference.md §8 的四项已决定变更

## 任务

`docs/kernel-and-graph-reference.md` 的 §8("Decided changes (not implemented yet)")
记录了四项**已决定、尚未实现**的变更。逐项实现:每一项都是
"实现 → 用测试钉住(每个后端)→ 删除该条目"的循环,和缺陷行离开文档的方式一样。
完成一项提交一项,不要攒成一个大提交。

**这不是缺陷修复**——§8 开头写明"Nothing here is a defect: today's behaviour is
the safe failure mode"。今天的拒绝是正确的行为,新行为是对契约的放宽,每一项都要
想清楚"谁因此获得了新的表达能力、旧的拒绝在哪里必须保留"。

## 范围

- 8.1 graph 节点可以写 receiver 成员
- 8.2 graph 调用像 kernel 调用一样选择后端
- 8.3 body 里的设备选择器忽略并警告;节点的工作尺寸括号变为可选
- 8.4 graph 可以调用另一个 graph,作为内联子图

按顺序做。8.2 和 8.3 相互独立,先做哪个都行;8.1 和 8.4 都动 audit/plan,
各需要一轮完整设计;8.4 最大(涉及 plan 构建的递归展开),放最后。

**K-13 不在范围内**(§5 里唯一剩下的缺陷行,记录在案的限制,不要动)。

## 每一项的规格

规格在文档条目里已经写全:"Today"小节描述现状(和代码逐条对应,先去读代码
核实),"Decided"小节是决定,跟在后面的编号列表是**实现必须承载的后果**——
这些后果清单是主规格,不是脚注。开始前把对应条目和它引用的小节
(2.1/2.2/2.3/2.4/2.5/2.6/2.7)读完。

代码入口(先读再动手):

- 8.1:`pygpgpu/graph/vet.py`(`_vet_receiver_writes`)、
  `pygpgpu/graph/audit.py`(数据流)、三个 executor 的 receiver 打包
  (`cuda/oop/graph_base.py` 的 `ReceiverState`,hip/opencl 各自的
  `graph_receiver.py`/record 路径)。plain path 的对照实现在
  `plan.receiver_write_back`(成员 scalar 赋值和 `self.table[i] = ...`
  在 plain path 已经验证过会到达调用者的实例)。
- 8.2:`pygpgpu/graph/device_path.py`(`_probe`)对照
  `pygpgpu/kernel/decorator/devices.py` 的 `_default_target`——graph 要走的就是
  kernel 的这条路。**无静默回退策略不变**:解释器只有被列表点名才会被选。
- 8.3:`pygpgpu/graph/build.py`(`_resolve_callee`/`_bracket_of`)、
  `pygpgpu/graph/call_forms.py`(`_GraphCall.__getitem__`,G-19 修过)、
  对照 `pygpgpu/kernel/translator/nested_launch.py`(剥括号、字符串=选择器)。
  oracle 侧:`pygpgpu/graph/oracle_path.py` 的 `_python_kernels()`——它绑的是
  `kernel["python"]`,body 选择器若不被吸收会把串行运行变成设备 launch
  (文档后果 1)。
- 8.4:`pygpgpu/graph/build.py`(walk)、`pygpgpu/graph/plan.py`
  (`_Recording` 的栈式上下文——条件节点已把它建成栈)、
  `pygpgpu/graph/bindings.py`、`pygpgpu/graph/audit.py`。
  **决定是内联展开,不是 `cuGraphAddChildGraphNode`**——文档明确列了拒绝
  child-graph-node 形状的理由,不要做驱动绑定。六条"必须承载"里特别注意:
  子图 token 不能逃出子图(`fa.wait()` 从父侧看是连到块的每个节点,
  `_Recording.parents` 现在是节点索引集合,块是新事实);
  子图返回值没有去处,要么拒绝值返回子图、要么值必须可忽略——**选一个并写进
  文档,不要留给第一个撞上的人**;递归/环在 build 时拒绝。

## 硬性约定(AGENTS.md 是最高权威,通读一遍再开始)

- **语言:代码/注释/文档/错误信息一律英文,零 CJK**。唯一例外是
  `README.zh-CN.md` 镜像。完成任务前用 CJK 码点扫描一遍
  (`rg -n '[\p{Han}]' --glob '!README.zh-CN.md'`,允许的命中只有两个镜像和
  pyproject.toml 的作者字段)。
- **文件红线 500 行,200 行是拆分信号**。按主题拆,不按行数拆
  (包 facade / mixin / 数据模块 / 测试包,AGENTS.md 有四种机制)。
  新增 mixin 的类级属性要声明(ty 才能解析 `self`),
  这是 `_BranchWalkMixin`/`KernelVetMixin` 立下的先例。
- **类型:名字要真实,`Any` 是最后手段**。`any_budget.py` 有配额,
  新增 `Any` 要用移除旧的来换。固定键的 dict 写 `TypedDict`(从
  `typing_extensions` 导入,无条件,不要版本条件分支);独立类共享的形状写
  `Protocol`;形状放进 `launch_plan.py` 的 `_VOCABULARY`,否则运行时报
  "has no attribute"。
- **定义只写一次**:`dup_defs.py` 会抓重复的类属性和 dict 键
  (OpenCL 错误表曾因此丢过一行)。两张表是一张常量,驱动只读。
- **只支持 python>=3.7 的语法**:`typing_extensions` 拥有
  TypedDict/Protocol/ParamSpec;不要 `match`、`|` union、PEP 695。
- **工作尺寸括号契约**(本批次已改,新代码必须遵守):只接受
  `(blocks, threads)` 及多轴 `((bx, by), (tx, ty))`,裸数量
  `k[n]` / `k[(n,)]` 拒绝并指出两种替代,`None` 自动。文档 §2.1/§4.1
  已同步,新测试的括号写 `[(1, n)]` 形式。

## 测试与验证

- 新测试放 `tests/test_graph_*.py` 或 `tests/test_graph_defects/`
  (按主题命名文件)。graph 测试用 `@graph` 直接构建+断言消息
  (`tests/test_graph_defects/test_graph_defects_messages.py` 是消息钉子的样例)。
  **oracle(串行 python)也要断言**——它是正确性的参照物。
- 测试参数化在 `tests/conftest.py`:`backend` fixture 是"python + 本机所有设备
  后端";`gpu_backend` 用于必须真设备的测试。本机设备:`cuda:0`、`hip:0`、
  `opencl:0`(NVIDIA)、`opencl:1`(AMD)、`opencl:2`(PoCL CPU,拒绝图像)。
- **不要每个缺陷跑全套件**——只跑目标测试;全部做完后跑一次
  `python -m pytest tests/ -q`(约 25 分钟,完整套件 6642 通过是当前基线,
  metal 三件套 `tests/test_metal_codegen` / `test_metal_launch_path` /
  `test_metal_queue_pool` 在这台 Windows 机器上跳过)。
- 每项做完跑 `python check.py`(ruff → ty → 行数 → Any 预算 → 重复定义;
  ruff 只检查不自动修,要修用 `python -m ruff check --fix` 并 review)。
- 译码器/launch 侧改动后,删陈旧缓存再验证:
  `tests/**/__clcache__`、`__cucache__`、`__hipcache__`。

## 文档

- 每项完成后:删除 §8 对应条目(整节,从 `### 8.x` 到下一个标题),
  并把它承载的行为**写进 §2**(2.1 语句表加行、2.2 callees 表更新拒绝行、
  2.6 receiver 节改写)。§1 摘要表不动(§8 不是缺陷)。
- AGENTS.md 的 @graph 大节要跟上:新能力进了正文 bullet,拒绝列表更新,
  "load-bearing"的机制写清楚(照现有 bullet 的密度写)。

## 工作方式

- 先读后写:动手前把该项的 Today 代码路径全部读完并**复现现状**
  (写一个小脚本确认今天的拒绝消息),再设计。
- 每项一个小提交,提交信息说明决定、机制、钉住的测试。
- 遇到与文档描述不符的代码(文档比代码旧),停下来核对,不要猜。
- 不要扩大范围:条件节点、值返回 kernel、驱动 child-graph 绑定都不做,
  除非文档条目明确决定要做。
