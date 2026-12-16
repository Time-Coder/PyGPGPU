# 示例 (examples)

[English](README.md) | **中文**

这里存放覆盖 PyGPGPU 各种用法的可直接运行示例。每个文件都是独立的脚本,
在仓库根目录下用 `python examples/xxx.py` 运行(不要在会破坏 `inspect.getsource`
的环境中用 `exec`/stdin 运行)。示例内的注释与输出文本按仓库语言规范统一使用英文。

## 依赖

- 一条 GPU 后端即可运行 `01`–`05`(未指定后端时按 `DEFAULT_BACKEND_ORDER` 探测 —— macOS 上 Metal 优先);
- `06` 导入单个手写 `.cl` 文件(默认 OpenCL, 几乎全平台可用);
- `07` 使用底层 OOP API, 默认 OpenCL 设备;
- `08` 三后端对比只在机器上实际存在的后端上运行, 缺哪个跳过哪个, 总能出结果;
- `09` 只用 `@kernel` + 原子操作, 任意单后端均可;
- `10` 装饰后 kernel 的 `launch()` 非阻塞启动(任意后端);
- `11` 完全不需要 GPU: 全部运行在纯 Python 解释器后端上;
- `15` 用它找到的设备后端运行: `vecops` 每个后端一份源文件, 缺某个运行时只会让该后端的中括号不可用;
- `17` 需要 Metal 设备才能真正启动; 没有 Metal 的机器上, 它会打印 Mac 上会做的操作而不是报错。

## 目录

| 文件 | 覆盖内容 |
|---|---|
| [01_basic_kernel.py](01_basic_kernel.py) | `@kernel` 最基础用法: SAXPY, 自动 work size, 中括号切后端/设备 |
| [02_backend_device_selection.py](02_backend_device_selection.py) | `list_devices()` / `get_device()` 与设备选择语法 |
| [03_nd_loop_and_class_method.py](03_nd_loop_and_class_method.py) | 多维 `np.ndindex`/`np.ndenumerate` 与类方法/静态方法; 以及按名字调用辅助函数: 同一个类的另一个方法、任意类的静态方法、模块函数 |
| [04_vector_types.py](04_vector_types.py) | 向量类型(float4/...)、swizzle、双面函数库 `pygpgpu.funcs` |
| [05_gnp_zero_copy_and_atomics.py](05_gnp_zero_copy_and_atomics.py) | `gnp` 设备驻留数组零拷贝、原子操作直方图与本地内存归约 |
| [06_handwritten_kernels.py](06_handwritten_kernels.py) | 把手写 `.cl` 文件当作模块 import: 单后端情形、struct 参数, 以及括号指到别的后端时抛出的 KeyError |
| [07_low_level_oop.py](07_low_level_oop.py) | 底层 OOP API: Platforms/Device/Context/Buffer/Program/Kernel |
| [08_compare_backends.py](08_compare_backends.py) | 同一内核在 OpenCL / CUDA / HIP 上的速度对比 |
| [09_reduction.py](09_reduction.py) | 数组求和归约: 逐元素原子、跨步私有累加、本地内存树形归约三种写法 |
| [10_async_launch.py](10_async_launch.py) | 装饰后 kernel 的非阻塞启动: `launch()` |
| [11_python_backend.py](11_python_backend.py) | 纯 Python 后端: `k["python"]`、魔法循环与 gid 写法、`launch()` |
| [11_returns_and_scope.py](11_returns_and_scope.py) | 返回值(以参数形式传递, 首个返回者胜出)与外层作用域变量(参数化, `nonlocal` 会写回) |
| [12_print_in_kernel.py](12_print_in_kernel.py) | kernel 里的 `print()`: 自动翻译成设备端 `printf`, 输出与 Python 完全一致的文本 |
| [13_image.py](13_image.py) | 与后端无关的 `Image` 类型: kernel 里像数组一样下标(`src[y, x]`), 在 CUDA 上翻译为 `tex2D`/`surf2Dwrite`, 在 OpenCL 上翻译为 `read_imagef`/`write_imagef`, 在 `python` 后端由宿主实现执行, 三者结果逐元素一致 |
| [14_heterogeneous_data.py](14_heterogeneous_data.py) | kernel 能承载的每一种数据, 且每种都在三种角色下演示(传参 / 体内创建 / 返回值): 标量, 1/2/3 维标量数组, 按值传递的向量, 1/2/3 维向量数组, 继承自 `ctypes.Structure` 的结构体(成员含标量 / 向量 / 数组 / 嵌套结构体 / 结构体数组), 以及 1/2/3 维结构体数组 |
| [15_kernel_import.py](15_kernel_import.py) | `kernel_import`: 同名的 `.cl`/`.cu`/`.hip` 文件(见 [kernel_import/](kernel_import/))合并为一个模块; 中括号语法、重载分派、缺失实现时括号处抛出的 KeyError |
| [16_scientific_math.py](16_scientific_math.py) | 科学计算函数库(`erf`、`tgamma`、`normal_cdf`、快速近似与正确舍入的 CUDA 内建), 以及 `device_function`: 给已有的设备端函数起个名字 -- 这里用的是 [mylib.h](mylib.h) 里的 `__device__` 函数 |
| [17_metal_backend.py](17_metal_backend.py) | Metal 后端：用 `k["metal"]`/`k["mtl"]` 选择它、拓展一次启动编译出的 MSL，以及在没有 Apple GPU 的机器上脚本会输出什么（Metal 需要 macOS 和真实设备，因此 Mac 虚拟机也没有） |
| [18_metal_device_check.py](18_metal_device_check.py) | 在真实 Apple GPU 上端到端验证 Metal 后端：八项检查 (MSL 编译、标量绑定、dispatch、线程组内存、原子、向量、两阶段、返回值)，是没有 Metal.framework 的机器回答不了的。成功退出 0，检查失败退出 1，本机没有 Metal 设备退出 2 |
| [19_device_resident_arrays.py](19_device_resident_arrays.py) | `pygpgpu.numpy`(gnp)端到端: 构造、多次启动之间数据留在设备上、公开的异步 `to_host`/`to_device` 传输、一个缓冲区被多个视图共用、跨设备经宿主机转存, 以及与 torch 的零拷贝互通。API 简要总览; 更深入的零拷贝与原子见 [05_gnp_zero_copy_and_atomics.py](05_gnp_zero_copy_and_atomics.py) |
| [20_inline_kernel.py](20_inline_kernel.py) | 内联 kernel 块: `with inline, kernel(...):` 把 `@kernel` 函数体直接写在调用处, 不需要 `def`。数据来自外层作用域; 迭代域由函数体自己的 magic loop 声明(gid 风格函数体被拒绝); 需要时头部只带选项(`device=`、`blocks_per_grid=`/`threads_per_block=`), 无选项时可直接写成 `with inline, kernel:`; `return` 被拒绝(`with` 无法让外层函数返回——结果通过函数体写入的内容传出); 同一处无论执行多少次都只翻译一次 |
| [21_random_numbers.py](21_random_numbers.py) | kernel 函数体里的随机数: `random.random()`、`random.uniform()`、`np.random.normal()` 以及整数取值; 种子与 work item 由发射方掌握, 所以辅助函数取随机数既不传 `tid` 也不传 `seed`。每个 work item 一条自己的序列, `the host generator's state` 让整条序列可复现 |

`@kernel` 函数体支持 docstring(第一行的字符串字面量会被翻译器自动忽略,
不会进入生成的 GPU 源码), 所以可以放心在装饰函数里写说明文字。

## 关于自动 work size

kernel 有两种方式声明自己的迭代域, 自动 work size 需要其中之一:

- **魔法循环**, 即 `for i in range(x.shape[0]): ...`(二维/三维用 `np.ndindex`/`np.ndenumerate`), 循环边界就是迭代域;
- 对基于 `get_global_id` 的 **gid 写法** kernel, 用装饰器指明: `@kernel(domain="x")`。迭代域会贡献 `x` 的全部维度, 与 `np.ndindex(x.shape)` 的语义一致; 它不生成任何设备代码, 只决定启动形状。两者都没有时, 调用会直接报错, 而不是静默猜测。

有了迭代域后, `@kernel` 依据这些 extent 推导 local size, 并可能把 global size 向上取整到 local 的整数倍(这样在 shape 尴尬时——例如长度为质数——仍能保持高效的工作组划分, 而不是退化成单个 work item)。生成的 kernel 会为每个 work-item 做越界保护, 所以对 `@kernel` 是安全的。

手写 kernel 必须自己 clamp, 而且不能用 `get_global_size(0)` 来做: 它返回的是取整后的启动规模, 不是元素个数。请像 `vecadd.cl` 那样把真实元素数作为 kernel 参数传入并据此比较。

纯 Python 后端(`k["python"]`)对两种写法保持同样的语义: 魔法循环 kernel 按原样只跑一次(循环本身已覆盖所有元素), gid 写法 kernel 按其迭代域的每个工作项跑一次。工作组内存是模拟的: `local_array_per_group` / `shared_array_per_block` 给出真正的 block 到数组映射, `local_array` / `shared_array` 给出当前 block 的数组, 由该 block 的工作项共享。串行运行中 `barrier()` 不提供顺序保证, 所以依赖后续工作项写入结果的函数体, 读到的是串行顺序到目前为止产生的内容。

## 关于后端初始化

`pygpgpu` 顶层导入本身不需要任何 GPU 运行时。后端运行时的加载失败被**推迟到首次使用**:
`import pygpgpu.cuda` 在没有 `nvcuda.dll` 的机器上照样成功, 失败会在真正需要驱动的操作
(设备枚举、编译、启动) 时以驱动自身的错误抛出。`kernel_import` 正是依赖这一点: 模块会解析
它找到的每一个后端源文件, 即使机器上没有 CUDA; 同名的 `.cu` 只在真正写了 `["cuda"]` 括号
时才会失败。所以 `06` 和 `15` 在任何机器上都能跑并适配实际存在的运行时; 指到没有实现的
后端的中括号抛 `KeyError`, 运行时缺失的后端则在调用时抛驱动自己的错误。
