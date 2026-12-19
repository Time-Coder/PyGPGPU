<div align="center">

<img src="https://raw.githubusercontent.com/Time-Coder/PyGPGPU/main/docs/logo/pygpgpu_256.png" alt="PyGPGPU logo" width="200"/>

# PyGPGPU

[English](README.md) | **中文**

</div>

用 `@kernel` 装饰一个 Python 函数, 它就运行在 GPU 上——同一份代码, 四个后端 (**OpenCL / CUDA / HIP / Metal**), 外加一个在 CPU 上串行执行的解释器后端。

```python
import numpy as np
from pygpgpu import kernel

@kernel
def saxpy(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    out = np.zeros_like(x)
    for i in range(out.shape[0]):
        out[i] = x[i] * alpha + y[i]

    return out

x = np.arange(1_000_000, dtype=np.float32)

out = saxpy(x, x, 2.0)              # 未指定后端: 按 DEFAULT_BACKEND_ORDER 探测 (macOS 上 Metal 优先)
out = saxpy["cuda:0"](x, x, 2.0)    # 中括号在每次调用时切换后端
out = saxpy["hip:0"](x, x, 2.0)     # 后端:设备
out = saxpy["opencl:0"](x, x, 2.0)
out = saxpy["python"](x, x, 2.0)    # 同一个函数, 在解释器里串行运行
```

不需要写任何 GPU 代码、不需要拷贝内存、不需要关心工作区尺寸，像普通函数一样使用，顶层 for 循环自动并行化在 GPU 上运行。首次调用时自动翻译/编译并缓存, 之后零开销调用。

一个完整的 Mandelbrot 渲染器, 全部用普通 Python 写成 ([examples/fractal/Mandelbrot.py](examples/fractal/Mandelbrot.py)): 子函数就是普通函数, 调色板返回 `float3` 向量, `@kernel(float=np.float64)` 以双精度运行, 图像就是返回值:

![examples/fractal/Mandelbrot.py 在 GPU 上渲染的 Mandelbrot 集](https://raw.githubusercontent.com/Time-Coder/PyGPGPU/main/docs/Mandelbrot.jpg)

```python
import numpy as np
from numpy.typing import NDArray
from pygpgpu import kernel, float3
import imageio.v3 as iio
import math


def escape_steps(c: complex, max_iter: int) -> int:
    zn = 0j
    abs_zn = abs(zn)
    n: int = 0
    while abs_zn <= 2 and n < max_iter:
        zn = zn**2 + c
        abs_zn = abs(zn)
        n += 1

    return n

def palette(x: float)->float3:
    return float3(
        math.exp( - 60 * abs(x-3/4)**3.2 ),
        math.exp( - 60 * abs(x-2/4)**3.2 ),
        math.exp( - 60 * abs(x-1/4)**3.2 )
    )

image_width, image_height = 600, 400
default_pixels_per_value = 150
max_iter = 890

@kernel(float=np.float64)
def draw_MandelbrotSet(view_center: complex, scale: float) -> NDArray[np.uint8]:
    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    value_per_pixel = 1 / (scale * default_pixels_per_value)
    left_top_complex = complex(
        view_center.real - 0.5*value_per_pixel*image.shape[1],
        view_center.imag + 0.5*value_per_pixel*image.shape[0]
    )
    for i, j in np.ndindex(image.shape[0], image.shape[1]):
        c = complex(
            left_top_complex.real + j*value_per_pixel,
            left_top_complex.imag - i*value_per_pixel
        )
        steps = escape_steps(c, max_iter)
        color = palette(steps/max_iter)
        image[i, j, 0] = 255 * color.r
        image[i, j, 1] = 255 * color.g
        image[i, j, 2] = 255 * color.b

    return image

image = draw_MandelbrotSet(-0.74364 + 0.13183j, 8000)
iio.imwrite("Mandelbrot.jpg", image)
```

另外，已有手写 kernel 也没关系——PyGPGPU 还支持将 `.cl`/`.cu`/`.hip`/`.metal` 文件像 Python 模块一样直接 `import`，然后像使用普通 Python 函数一样调用其中的内核函数。

## 安装

```bash
pip install pygpgpu
```

Python >= 3.7。GPU 运行时按需自备——任一即可:

| 后端 | 需要安装 | 说明 |
|---|---|---|
| OpenCL | GPU 驱动(通常已带) | 零额外安装, 支持 NVIDIA/AMD/Intel |
| CUDA | NVIDIA 驱动(含 NVRTC) | 跑 kernel 不需要 CUDA Toolkit;但 `cuda_libraries`(gemm、fft 等)需要 —— 它绑定的 cuBLAS/cuFFT 等 DLL 随 Toolkit 安装 |
| HIP | AMD HIP SDK | 编译走 SDK 自带的 clang; 头文件不在默认路径时用 `PYGPGPU_HIP_INCLUDES` 指定 |
| Metal | 真实 Apple GPU 上的 macOS | 走框架自带的运行期编译器; Mac 虚拟机没有 Metal 设备 |
| FPGA (fpga) | 安装 Vitis（source `settings64.sh`/`.bat` 或设置 `XILINX_VITIS`） | 需显式选择，不参与自动探测：`k["fpga"]` / `k["fpga:<platform>"]`；经 `v++ --compile --mode hls` 综合 HLS C++；烧写/运行需要连接 FPGA 板卡。C 综合本身不需要 license；可综合的器件取决于已安装的 Vivado license 档位（Versal 器件需付费档，7 系列/Zynq-7000 属免费 BASIC 档）设备包括板卡器件已安装（`<Vitis>/data/installed.devices`）的平台，以及已安装的器件本身（part 级目标，如 `fpga:xc7a200t`、`fpga:xc7z020`） |
| Python | 无 | 用 `k["python"]` 显式选择, 不参与自动探测 |

`@kernel` 未指定后端时, 按 **cuda -> hip -> metal -> opencl** 顺序探测, 取第一个枚举到设备的后端 —— **macOS 上例外**: Metal 排在最前 (`metal -> cuda -> hip -> opencl`)。Apple 机器没有 CUDA/HIP 运行时, macOS 自带的 OpenCL 又已废弃, 所以原生后端才是 Mac 应该最先找到的。

### Zynq-7020 板上的 FPGA

fpga 后端编译出来的 `@kernel` 是 HLS C++：两个 AXI-Lite bundle（`control`：`ap_start`/`ap_done` + 标量；`control_r`：`m_axi` 指针的基址寄存器）和每个数组一个 `m_axi` 端口。在 **Zynq-7020** 板上，kernel 跑在 PL 里，板上的 ARM（PS）跑 Linux，所以主机通过**以太网**与它通信。

**把设备连到板子一次**（地址 + 部署设置；此时板上还不需要有 agent 在跑）：

```python
from pygpgpu import get_device

device = get_device("fpga:xc7z020")
device.connect("root@192.168.1.50:9000",
               board_part="digilentinc.com:zybo-z7-20:part0:1.1",
               ddr_base=0x10000000, ddr_size=0x01000000)   # Linux 不用的 DDR 区域
```

`kind` 名名连接方式（`pygpgpu.fpga.Kind`，例如默认的 `Kind.LINUX_AGENT`），`build_tcl` 是把 kernel 打包成 bitstream 的 Vivado 脚本（默认用 Zynq-7020 模板）。两者都不包含板子型号：`board_part`、DDR 区间与地址是 `connect()` 的参数。

**然后直接调用 kernel** —— 第一次调用做完余下的一切（与 kernel 相关的部分）：

```python
k["fpga:xc7z020"](a, b, out)
```

调用会先综合出 `.xo`（Vitis HLS）；发现板上 agent 不在或不是当前版本，就经 SSH 拷贝纯标准库的 agent 文件（会检查 `python3 -V`）；在 Vivado 里跑 `pygpgpu/fpga/zynq/build_bitstream.tcl`（PS + HLS IP + `m_axi` -> `S_AXI_HP0`，kernel 直接读写 DDR）；用 `xsdb` 经 JTAG 烧 `.bit`；把该 kernel 的寄存器映射拷到板子；用新的 AXI-Lite 基址重启 agent；然后 launch：数组和标量走 TCP，写出数组读回。需要 `vivado`/`xsdb`（在 Vitis 根目录旁或在 PATH 里，也可传 `vivado=`/`xsdb=`）、`ssh`/`scp`，以及一块已跑 Zynq Linux 镜像的板子（SD 卡启动）。

**检测是否已部署**：`device.deploy_status()` 探测已连地址（agent 的 `hello`，短超时），返回 `DeployStatus`：`reachable`、`agent_current`（agent 的摘要 `agent_version` 等于本 checkout 的 `agent_fingerprint()`）、`kernels`（板上服务的 kernel 列表）、`address`，以及 `deployed`（可达且 agent 为当前版本）。同一摘要也决定是否拷贝：agent 已是当前版本就不重复推；同一 `.xo` 与器件此前构建过 bitstream（`.bit` 旁有标记）就复用，只需重新烧写，无需再跑 Vivado。`device.deploy(address, ...)` 等价于 `connect(...)` 并立即推 agent（`force=True` 强制重推）。

已经手动跑着 bitstream 和 agent？只 `device.connect("192.168.1.50:9000")`（不带设置）即可；`device.disconnect()` 断开连接。未连接的设备（且没有 XRT 卡）在编译成功后抛 `NoFpgaDeviceError`。

板端 agent 是 `python3 -m pygpgpu.fpga.zynq.agent_main --control <base> --control-r <base> --ddr <scratch base> --ddr-size <size> --map-dir <dir> --port 9000`（第一次 kernel 调用经 SSH 启动的就是它）。JTAG 只负责加载 bitstream；数据与参数经 TCP 发给 agent，由 agent 负责 AXI-Lite 寄存器与 DDR scratch。`build_bitstream.tcl` 是模板：引脚/速率等约束来自你自己板子的 board files。

## 导入 pygpgpu 会改变什么

`import pygpgpu` 有两个刻意的、进程级的效果。它们都是这个包的设计所必需的；也都值得在使用前了解。

**`from pygpgpu import *` 会遮蔽名字。** 星号导入 pygpgpu 会遮蔽 5 个 Python 内建（`all`、`any`、`max`、`min`、`pow` —— 每个 kernel body 都会调用的双侧函数）和 34 个 numpy 名字（`dot`、`exp`、`sqrt`……同样的拼写，经设备翻译）。显式形式不受影响：`import pygpgpu`、`from pygpgpu import dot` 和 `pygpgpu.dot(...)` 不会遮蔽包外的任何名字。同时星号导入 pygpgpu 和 numpy 的脚本应当通过 `np.` 调用 numpy 的名字 —— 这也正是 kernel body 必须做的（translator 匹配的是 `np.exp(x)`，而不是裸的 `exp(x)`）。

**`import pygpgpu` 会安装一个 `numpy.array` 补丁**（经 pygf，它的向量库）。它让收到向量*实例*的构造调用（`np.array([v1, v2])`）保留向量而不是压平成普通 ndarray —— 这是 numpy 没有任何钩子的唯一位置。补丁只在这个形状上可见：标量、数字列表和其他一切照旧走 numpy 自己的 `array`。如果你的应用依赖 `np.array` 对对象序列返回普通 ndarray，请显式传 `dtype=object`。

## 基本用法

**一种装饰器, 装饰所有函数。** `@kernel` 可以装饰普通函数、实例方法和静态方法; 函数体读取的 `self.xxx` 属性会自动成为 kernel 参数:

```python
class Layer:
    def __init__(self, weights, bias):
        self.weights = weights          # 数组与标量都可以
        self.bias = bias

    @kernel
    def apply(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)          # 在宿主侧创建, 位于循环之外
        for i in range(out.shape[0]):   # 循环上界就是 work size
            out[i] = x[i] * self.weights[i] + self.bias
        return out

    @kernel
    @staticmethod
    def double(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        for i in range(out.shape[0]):
            out[i] = x[i] * 2.0
        return out

    @kernel
    @classmethod
    def scaled(cls, x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        for i in range(out.shape[0]):   # cls 成员可以直接做循环上界
            out[i] = x[i] * cls.factor
        return out

x = np.ones(4, dtype=np.float32)
layer = Layer(np.arange(4, dtype=np.float32), 0.5)

layer.apply(x)           # -> array([0.5, 1.5, 2.5, 3.5])
layer.apply["cuda"](x)   # 方法上同样可以用中括号
Layer.double(x)          # -> array([2., 2., 2., 2.])
Layer.factor = 3.0
Layer.scaled(x)          # cls 就是接收者: 类成员就是 kernel 参数
```

类型注解是可选的(它们服务于编辑器与类型检查器, 不参与翻译): 设备类型来自调用时的实参, kernel 按类型签名分别特化。

**classmethod kernel 以类为接收者。** `@kernel` 也可以装饰 `@classmethod`, 两种顺序都行——`cls` 就是接收者, `cls.<attr>` 读取(标量、数组, 甚至循环上界)与 `cls.<helper>(...)` 的设备调用, 和实例方法上的 `self.<attr>` 完全一致。`@kernel @classmethod` 与 `@classmethod @kernel` 绑定方式相同, 但推荐把 `@kernel` 写在描述符**之上**(`@kernel @classmethod`、`@kernel @staticmethod`): 这样 kernel 始终是最外层的对象, 中括号可直接落在它上面(`Layer.scaled["cuda"](x)`); 而 `@classmethod` 写在外层时, python 的 `MethodType` 会先包一层, 中括号就得经 `__func__` 才能到达 kernel。调用写 `Layer.scaled(x)`, `cls.version = 9` 重绑类属性并在启动后回到调用方(持有该类的别名能看到), `launch()` 也以同样方式落地。

**输出数组用返回值表示。** kernel 用 numpy 创建结果并 `return` 它——形状与 dtype 由 numpy 自己决定, 调用方拿到的是普通 ndarray; 不需要预先分配 `out` 参数。魔法循环之外创建的对象在宿主上创建一次、由所有工作项共享; 循环之内创建的是每个工作项私有的设备端对象。两者都可以返回, 每条 `return` 语句可以有各自的形状, 第一个 return 的工作项获胜。

**kernel 参数接受普通 Python 对象。** 对象的成员会成为 kernel 参数——标量、数组、甚至嵌套对象(每一层都在调用时读取):

```python
class Params:
    def __init__(self, a, b):
        self.a = a
        self.b = b

@kernel
def scale(p, x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    for i in range(out.shape[0]):
        out[i] = x[i] * p.a + p.b
    return out

scale(Params(2.0, 10.0), x)      # -> x * 2.0 + 10.0
```

**kernel 可以调用方法与辅助函数。** 辅助函数就是普通 Python——不需要装饰器、不需要注解: 它被翻译成设备函数, 并在调用点按实参类型单态化, 子函数再调子函数也递归支持。除了用裸名字调用的模块级函数, kernel 还可以调用同一个类的另一个方法(`self.other_method`)、任意类的静态方法、参数对象的方法, 以及经由模块取到的函数:

```python
def clamp01(v):                     # 模块级辅助函数
    return min(max(v, 0.0), 1.0)

class Scene:
    def hit(self, v):               # 参数对象的方法
        return v * v

@kernel
def shade(x: np.ndarray, scene: Scene) -> np.ndarray:
    out = np.zeros_like(x)
    for i in range(out.shape[0]):
        out[i] = clamp01(scene.hit(x[i]))
    return out
```

**kernel 需要一个迭代域**来推导 work size, 而迭代域由**位置**决定: **顶层的 `for` 就是工作项分发**。循环遍历什么, 就决定了发射的几何形状——`range(...)`(一到三个参数: `range(count)`、`range(start, stop)`、`range(start, stop, step)`; 其中可以是任何由调用提供的值构成的表达式, 包括 kernel 参数、模块级全局变量、闭包变量, 或者 `self.width` 这样的接收者成员)、`enumerate(array)`、二维/三维的 `np.ndindex(arr.shape)` / `np.ndenumerate`, 或者 `for x in <array>`(每个元素一个工作项)。`range(...)` 迭代域的 extent 是 `len(range(...))`, 在 host 上按本次调用的值计算, 所以 `range(n - 1)`、`range(0, n, 2)`、`range(5, 0, -1)` 访问的正是 python 会遍历的那些值。如果某个循环就是想**串行走若干步**, 就把它写在工作项内部, 或者写进辅助函数: 嵌套的 `for` 永远是 walk, 因为它在单个工作项里运行。反过来, 自己计算工作项编号的函数体(`lane = get_global_id(0)`、`i = blockIdx.x * blockDim.x + threadIdx.x`)是 **gid 风格**, 它没有分发循环——它的循环归它自己, 迭代域用 `@kernel(domain="x")` 或方括号声明。一个都没有时调用会直接报错, 而不是猜测。

**统一的中括号语法**指定后端、设备与 work size——所有后端一致, 顺序不限:

```python
k(args)                          # 全自动
k["cuda"](args)                  # 后端 (opencl/cuda/hip/metal/python; 别名 ocl/cu/rocm/amd/mtl/py)
k["opencl:gfx1036"](args)        # 后端:设备
k[4, 256](args)                  # work size: (blocks per grid, threads per block)
k["cuda"][4, 256](args)          # 组合; None 为自动
```

元组中括号不必再套一层小括号: `k[4, 256]` 就是 `k[(4, 256)]`——两种写法下 python 交给下标的是同一个元组——不加小括号是推荐写法。多维发射同理: `k[(2, 3), (8, 4)]`。

work size 在所有后端上都是 CUDA 的 `(blocks_per_grid, threads_per_block)`——OpenCL 和 Metal 也一样。block 数不需要能被什么整除: 总量本就是 blocks * threads。

**同一进程内各后端并存。** 每个 "后端 + 设备" 组合单独特化并缓存, 所以在它们之间切换只是一次字典查找, 而不是重新编译——一个进程可以混用各厂商的设备, 且 `k["python"]` 永远可用作解释器回退。

**进程级设置**都在同一个对象 `pygpgpu.config` 上——没有需要另查的 `set_...()`:

```python
import pygpgpu

pygpgpu.config.print_info = False                    # 进度日志
pygpgpu.config.type_map = {float: np.float64}        # python float 使用的宽度
pygpgpu.config.default_device = ["cuda:0", "hip:0"]  # 不带中括号的 k(...) 依次尝试
```

常用名字都能从顶层直接导入——`kernel`、`funcs`、向量类型(`float4` 等)、设备内建(`get_global_id`、`atomic_add`、`barrier` 等)、`list_devices`/`get_device`、`config`、`kernel_import`、`inline`——编辑器补全 `pygpgpu.` 就能看到。

## 在调用处直接写 kernel

**kernel 块**就是写在调用处、没有 `def` 的 `@kernel` 函数体。它还是同一个函数体——同一条 magic loop、同样的三段 host region、同样的拷贝策略、同样的生成文件和缓存——所以"函数体是什么意思"没有任何新东西要学。变的只是它**写在哪里**、数据**从哪里来**:

```python
from pygpgpu import inline, kernel

a = np.arange(1024, dtype=np.float32)
b = np.arange(1024, dtype=np.float32) * 2.0
out = np.zeros(1024, dtype=np.float32)

with inline, kernel(device="cuda"):
    for i in range(out.shape[0]):
        out[i] = a[i] * 2.0 + b[i]

# `out` 里已是结果; 这个栈帧里一行块代码都没执行过
```

**数据来自作用域, 不是来自调用。** `@kernel` 函数体从参数、闭包单元或模块全局取值。块没有参数表, 所以它从外层函数读到的名字就是送到设备的值——按函数体首次读取的顺序——而模块全局根本不需要捕获, 因为重建后的函数体共享模块自己的全局字典。调用者不写参数表, 这正是重点: 块是一次性的, 在它所在的位置发射。

```python
factor = 2.5
with inline, kernel:
    for i in range(out.shape[0]):
        out[i] = a[i] * factor          # `factor` 和 `a` 被捕获; 不用写参数

class Layer:
    def __init__(self, bias):
        self.bias = bias

    def apply(self, x, out):
        with inline, kernel:
            for i in range(out.shape[0]):
                out[i] = x[i] + self.bias   # `self` 作为接收者结构体传输
```

**只有需要选项时才写头部。** 不需要任何选项时直接写成 `with inline, kernel:`; 空调用 `with inline, kernel():` 与它完全等价。带选项时, `device=`、`int=`、`float=` 的含义与 `@kernel` 上完全相同; `blocks_per_grid=` / `threads_per_block=` 从头部直接给出 work size, 用的就是中括号那套 `(blocks, threads)` 拼写:

```python
with inline, kernel(blocks_per_grid=8, threads_per_block=128):
    for i in range(out.shape[0]):
        out[i] = a[i]
```

**函数体自己声明迭代域, 用 magic loop。** 这是块刻意比 `@kernel` 窄的唯一一处: 它不接受 `domain=`, 而 gid 风格的函数体(`get_global_id`)会被按名字拒绝。原因是块就写在发射处, 提供 work size 的那个数组本来就在作用域里——`for i in range(out.shape[0])` 已经在函数体里说明了迭代域, `domain=` 没有东西可补充。`@kernel(domain="x")` 之所以存在, 是因为装饰过的函数体写在它要跑的数组之外。

```python
# 块的迭代域: 循环上界就是 work size
with inline, kernel:
    for i in range(out.shape[0]):
        out[i] = a[i] * 2.0
```

**块里的 `return` 会被拒绝。** 块在 `with` 语句退出时作为设备发射运行, 而 CPython 没有任何办法让 `with` 使外层函数 return——按普通 python 阅读同一段代码, 这条 `return` 会从外层函数返回, 所以一条语句会读出两种意思。答案通过函数体写出的东西到达你的帧:

```python
with inline, kernel:
    for i in range(out.shape[0]):
        out[i] = a[i] * 2.0
    answer[0] = a[0]          # 数组元素、捕获对象的成员, 或模块 `global`

print(answer[0])              # 函数体写出的值
```

要得到一个带返回值的发射, 写成 `@kernel` 函数调用——`with inline as result` 也一并被拒绝, 因为它绑定的 slot 正是原来承载 return 答案的地方。

**`inline` 必须写在前面。** 压制函数体的方式是从头部抛出内部信号、由 `inline.__exit__` 捕获; 所以 `with kernel, inline:`(或 `with kernel(...), inline:`)会在捕获者存在之前就进入头部——这种顺序会被拒绝并说明原因。只有 `with inline:` 也会被拒绝, 因为没有东西可发射。

**一个块在一个位置只编译一个 kernel。** 在循环里执行同一个块, 只翻译一次, 之后每次发射同一个 `PyKernel`, 与装饰过的 kernel 完全一样。

**这套拼写表达不了的东西在翻译之前就被拒绝。** gid 风格的函数体(`get_global_id`)或完全没有 magic loop 的函数体、`domain=` 选项、`return`(`with` 无法让外层函数 return, 一条语句会读出两种意思)、`nonlocal`(块作为 kernel 函数体翻译, 没有外层作用域可写——改用单元素数组捕获)、顶层的 `break`/`continue`(它们会指向调用者的循环, 而块根本不在那里运行)、单行函数体、`await`/`yield`, 都会抛出 `SyntaxError` 并指出改法。函数体内部报出的错误则指向块自己所在的文件和行号, 并显示真实的源码文本与插入符位置。

## 随机数

kernel 函数体像在主机上一样取随机数——`random.random()`、`random.uniform(0.0, 1.0)`、`np.random.normal(0.0, 1.0)`——而**种子与 work item 由发射方掌握**, 所以函数体两者都不用传。这与 `taichi.random` 的约定一致, 也正是模型函数需要的: 取随机数的辅助函数既不传 `tid` 也不传 `seed`。

```python
import random
from pygpgpu import kernel

def jitter() -> float:                  # 辅助函数取随机数, 不需要种子, 也不需要 work item
    return random.uniform(-0.1, 0.1)

@kernel
def sample(out: np.ndarray):
    for i in range(out.shape[0]):
        out[i] = random.random() + jitter()
```

**每个 work item 有自己的序列。** 序列由发射种子和该 work item 自己的位置共同播种, 所以两个 work item 不会共用一条序列; 某个 work item 的第 k 次取值, 与各 work item 的实际执行顺序无关。取随机数用的是 PCG32, 也就是 `taichi.random` 所用的生成器。

**两个库的所有标量分布都可以使用。** `random.expovariate`、`random.betavariate`、`random.gammavariate`、`random.lognormvariate`、`random.triangular`、`random.vonmisesvariate`、`random.paretovariate`、`random.weibullvariate`，以及 numpy 的 `exponential`、`beta`、`gamma`、`chisquare`、`f`、`standard_t`、`laplace`、`logistic`、`gumbel`、`rayleigh`、`poisson`、`binomial`、`negative_binomial`、`hypergeometric`、`geometric`、`logseries`、`zipf`，参数顺序都与主机调用一致。返回数组的接口（`choice`、`permutation`、`multinomial`、`dirichlet` 等）会被拒绝：一次抽取只得到一个数字，而不是数组。

**种子来自主机生成器。** 没有 `config.random` 设置：进程中第一次 kernel 抽取时，若函数体使用 `random.*`，PyGPGPU 就提取 `random.getstate()`；若使用 `np.random.*`，则提取 `np.random.get_state()`，并在本进程中保留该基准。在第一次抽取之前给主机生成器设置种子，即可复现设备上的序列：

```python
import random
random.seed(1234)               # 在第一个抽取的 kernel 之前
```

**解释器后端按原样运行函数体**, 所以那里的取随机数就是 python 自己的 `random`/`numpy.random` 调用——分布相同, 但序列是 python 的而非设备的。这是解释器没有 work item 的必然结果(magic loop 的函数体只运行一次, 代表整个发射)。

**kernel 做不到的事情会按名字被拒绝。** 一次取值只给一个数, 所以 `np.random.random(3)` 和 `size=` 参数在函数体里无法表达; `np.random.seed(0)` 是发射方的职责, 不是某个 work item 的; 关键字参数(`np.random.uniform(0.0, high=1.0)`)也会被拒绝, 因为设备调用只接受位置参数。

## 常驻设备的数组（`pygpgpu.numpy`，别名 `gnp`）

`pygpgpu.numpy` 子类化 numpy 数组，让字节在多次 launch 之间留在设备上。用 gnp 的拼写构造（`gnp.zeros`、`gnp.ones`、`gnp.arange`……），像其他数组一样传给 kernel；在宿主代码真正读一个值之前，什么都不会跨过 PCIe 总线：

```python
import pygpgpu.numpy as gnp

a = gnp.arange(n, dtype=np.float32)
out = gnp.zeros(n, dtype=np.float32)

saxpy(a, b, out, 1.0)
saxpy(a, b, out, 2.0)        # 两次 launch 之间字节从未离开设备
print(float(out[0]))         # 只有这次读把数据带回来
```

**读写分析决定拷贝。** body 只读的参数不会被写回；从不读取的不会被上传。gnp 数组串成的 kernel 链就是设备上的流水线：只有最终读才付一次传输。gnp 数组还能**跨后端**搬运（`out.to_device(other, wait=True)`），双 GPU 机器可以把最新结果向后一级推进。普通 numpy 数组不受影响 —— `np.zeros` 仍是无数组驻留的普通数组。([05](examples/05_gnp_zero_copy_and_atomics.py), [19](examples/19_device_resident_arrays.py))

**常驻数组也承载梯度。** gnp 数组上的 `x.requires_grad = True` 就是 `pygpgpu.ad` 微分的输入 —— 顶层的 `Tape`、`grad`、`vjp`、`jvp` 见 autodiff 文档。

## 宿主库

各 GPU 运行时自带的线性代数和 FFT 库，通过与 kernel 相同的机制绑定 —— 不需要第二个分配器，也不引入新的设备对象。有一个依赖要知道:**`cuda_libraries` 绑定的 DLL 随 NVIDIA CUDA Toolkit 安装,而不是随显示驱动**,所以一台不带 Toolkit 也能跑 kernel 的机器,要跑这些调用就需要它(加载器的 `FileNotFoundError` 会指名 DLL 并说明这一点)。`hip_libraries` 的 DLL 同样来自 AMD HIP SDK:

```python
from pygpgpu import cuda_libraries          # AMD 机器上用 pygpgpu.hip_libraries

a = np.random.rand(256, 256).astype(np.float32)
b = np.random.rand(256, 256).astype(np.float32)
out = np.zeros((256, 256), dtype=np.float32)
cuda_libraries.gemm(a, b, out)              # 行主序进，行主序出；状态码已代为检查
```

调用在每个后端上都吃 numpy 的**行主序**布局并返回行主序：hipBLAS 读列主序，wrapper 的下标换算把它翻译掉，调用者看不见。每个入口的状态码都由绑定层检查（`LibraryError` 带上运行时给出的代码和消息），设备缓冲走 `hipMalloc`/`hipMemcpy`/`cuMemAlloc` —— 与后端自己的 kernel 读的是同一批缓冲 —— wrapper 还接受 `out=` 目的地，它同时充当 GEMM 的 `beta` 操作数。每对后端一个命名空间：`cuda_libraries` 和 `hip_libraries` 以相同调用名覆盖 cuBLAS/hipBLAS（gemm、axpy、scal、dot）、cuBLASLt/hipBLASLt（lt_gemm）和 cuFFT/hipFFT（rfft、irfft）；稀疏和求解器库经同一机制绑定，作为 `pygpgpu.cuda.libraries.cusparse` / `cusolver`（及 hip 侧同名模块）可达 —— 顶层代理只承载两个运行时真正一致的调用。

## 导入手写 kernel

`kernel_import` 是把已有 kernel 文件变成 Python 模块的导入钩子: kernel 与 struct 类型成为模块属性, 源码旁自动生成 `.pyi` 供 IDE 补全。写一个 `vecadd.cl`:

```c
__kernel void vecadd(__global const float* a, __global const float* b,
                     __global float* out, const int n)
{
    int i = get_global_id(0);
    if (i >= n) return;         // 启动规模可能被向上取整, 所以要自己守卫
    out[i] = a[i] + b[i];
}
```

```python
from pygpgpu import kernel_import

kernel_import.install()
import vecadd                      # 一个 .cl 文件 = 一个模块

out = np.empty_like(a)
vecadd.vecadd(a, a, out, np.int32(len(a)))                    # 自动推断 work size
vecadd.vecadd["opencl"][3907, 256](a, a, out, np.int32(len(a)))     # 后端 + work size
```

源码里的 struct `typedef` 会变成 ctypes 类型(上面的 `Pt` 既可以按值传递, 也可以作为结构体数组)。同一个包里同名的 `.cl`/`.cu`/`.hip` 文件合并为一个模块: 参数表相同的是同一个 kernel 的多个后端实现(中括号选择), 参数表不同则成为按实参类型选择的重载, 中括号指到没有实现的后端时在括号处抛 `KeyError`。([06](examples/06_handwritten_kernels.py) 导入单个文件; [15](examples/15_kernel_import.py) 合并三个。)

## 特性

- **`@kernel` 装饰一切** —— 普通函数、实例方法、静态方法、类方法都能直接装饰; 函数体读取的 `self.xxx`/`cls.xxx` 属性自动成为 kernel 参数, classmethod 以类为接收者。([01](examples/01_basic_kernel.py)、[03](examples/03_nd_loop_and_class_method.py))
- **返回值** —— 结果数组在函数体内用 numpy 创建并 `return`, 调用方直接拿到 ndarray; 标量、向量、结构体、数组都可返回, 每条 `return` 可以有不同形状, 第一个 return 的工作项获胜。([11_returns_and_scope.py](examples/11_returns_and_scope.py))
- **Python 对象作为参数** —— 普通对象直接传入, 其成员(标量、数组、嵌套对象)自动成为 kernel 参数, 全部在调用时读取。([14](examples/14_heterogeneous_data.py))
- **内核内部访问 Python 对象** —— 嵌套成员照常读, 参数对象的方法照常调(`scene.hit(x)`); 加上 `self.method(...)`、任意类的静态方法、模块级函数, 调用写法与普通 Python 完全一致。([03](examples/03_nd_loop_and_class_method.py)、[14](examples/14_heterogeneous_data.py))
- **内核内部创建对象** —— `np.zeros`/`np.zeros_like` 等写在魔法循环之外, 宿主上创建一次、由所有工作项共享; 写在循环之内, 则是每个工作项私有的设备端对象; 两者都可以 `return`。([14](examples/14_heterogeneous_data.py))
- **子函数** —— kernel 里调用的子函数不需要装饰器、不需要注解, 在调用点按实参类型单态化, 子函数再调子函数递归支持。([03](examples/03_nd_loop_and_class_method.py))
- **设备函数的递归** —— 一个子函数或方法自调用本身, 在每个后端都被自动编译成循环: 尾调用、调用者消费的结果(`r = f(...)` 之后接语句, 或 `return g(f(...))` 且递归调用位于任意参数位置), 以及每层被替换的结构体参数(光线追踪的弹射光线)。循环无法排序的形状——包裹表达式读取逐层不同的值、或一个表达式里两次自调用——会被拒绝并给出原因; CUDA 与 HIP 通过原生递归承接这些形状。([光线追踪](examples/ray_tarcing_in_one_weekend/render.py))
- **访问外层作用域变量** —— 函数体读取的外层变量成为 kernel 参数, 改变后下一次调用立即生效; 用 `nonlocal`/`global` 声明的标量在调用后写回原作用域。([11_returns_and_scope.py](examples/11_returns_and_scope.py))
- **异步启动** —— `k.launch(...)` 在每个后端上都返回同一个 future(`pygpgpu.futures.Future`), 既能用 `.result()` 阻塞等待, 也能在事件循环里 `await k.launch(...)`; 中括号同样适用。([10](examples/10_async_launch.py))
- **宿主库，一套拼写** — cuBLAS/hipBLAS、cuBLASLt/hipBLASLt 和 cuFFT/hipFFT 每对后端绑定一次，在两侧都以同样的行主序 numpy 布局调用（`pygpgpu.cuda_libraries.gemm(a, b, out)`、`pygpgpu.hip_libraries.gemm(a, b, out)`）；状态码代为检查，设备内存走后端 kernel 已在用的那条路。
- **随机数** —— kernel 函数体用熟悉的拼写取随机数（`random.random()`、`random.expovariate(...)`、`np.random.gamma(...)` 等）；种子与 work item 由发射方掌握，辅助函数取随机数既不传 `tid` 也不传 `seed`。每个 work item 一条自己的序列，基准种子从主机生成器的状态提取。([21](examples/21_random_numbers.py))

## 与其他库的用法对比

同一段计算, 用本库和另外三个 "从 Python 调用 GPU" 的项目([Taichi](https://www.taichi-lang.org/)、[Numba](https://numba.pydata.org/)、[NVIDIA Warp](https://github.com/NVIDIA/warp))分别怎么写。API 差距最明显的地方在各种写法上: 子函数就是普通 Python, 参数可以直接是 Python 对象, 实例/静态方法可直接装饰, 输出数组用返回值表示。

**PyGPGPU** —— 数组直接进、数组返回; 不用管启动规模, 不用管缓冲, 子函数也不需要任何装饰器:

```python
from pygpgpu import kernel

def clamp01(v):                         # 普通 Python: 不需要装饰器、不需要注解
    return min(max(v, 0.0), 1.0)

def weight(v):                          # 子函数里还能继续调子函数
    return clamp01(v * v) * 0.5 + 0.25

@kernel
def apply_all(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)              # 输出数组用返回值表示
    for i in range(out.shape[0]):       # 循环上界 = work size
        out[i] = weight(x[i])
    return out

out = apply_all(x)                      # numpy 数组直接传
out = apply_all["hip"](x)               # 同一个函数, 换个后端
```

**Taichi** —— 先声明 field, 再手动把数据拷进拷出; 子函数要 `@ti.func`, 且参数必须标注类型:

```python
import taichi as ti
ti.init(arch=ti.gpu)

x = ti.field(ti.f32, n)
y = ti.field(ti.f32, n)
out = ti.field(ti.f32, n)
x.from_numpy(nx)
y.from_numpy(ny)

@ti.func                                  # 子函数要自己的装饰器
def weight(v: ti.f32) -> ti.f32:
    return ti.max(0.0, ti.min(1.0, v * v)) * 0.5 + 0.25

@ti.kernel
def saxpy(a: ti.f32):
    for i in range(n):
        out[i] = x[i] * a + y[i] + weight(x[i])

saxpy(2.0)
res = out.to_numpy()
```

**Numba** —— block/thread 数自己算, 边界守卫自己写, 设备内存自己管; 子函数要 `@cuda.jit(device=True)`:

```python
from numba import cuda

@cuda.jit(device=True)                    # 子函数要 device=True
def weight(v):
    return min(1.0, max(0.0, v * v)) * 0.5 + 0.25

@cuda.jit
def saxpy(x, y, out, a):
    i = cuda.grid(1)
    if i < out.size:                      # 边界守卫要自己写
        out[i] = x[i] * a + y[i] + weight(x[i])

d_x = cuda.to_device(nx)
d_y = cuda.to_device(ny)
d_out = cuda.device_array_like(nx)
threads = 256
saxpy[(n + threads - 1) // threads, threads](d_x, d_y, d_out, 2.0)
res = d_out.copy_to_host()
```

**Warp** —— 参数要标类型, 启动规模显式传, 子函数要 `@wp.func`:

```python
import warp as wp
wp.init()

@wp.func                                  # 子函数要自己的装饰器
def weight(v: float) -> float:
    return wp.min(1.0, wp.max(0.0, v * v)) * 0.5 + 0.25

@wp.kernel
def saxpy(x: wp.array(dtype=float), y: wp.array(dtype=float),
          out: wp.array(dtype=float), a: float):
    i = wp.tid()
    out[i] = x[i] * a + y[i] + weight(x[i])

wp.launch(saxpy, dim=n, inputs=[x, y, out, 2.0])
```

| | PyGPGPU | Taichi | Numba | Warp |
|---|---|---|---|---|
| 输入数据 | numpy 数组直接用 | 包进 `ti.field`, 手动拷贝 | 手动 `cuda.to_device` + `copy_to_host` | 包进 `wp.array` |
| 结果 | **kernel 直接返回 ndarray** | 手动 `out.to_numpy()` | 手动 `copy_to_host()` | 写进自己管理的 `wp.array` |
| 子函数 | **普通 Python——不需要装饰器, 注解可选** | `@ti.func` + 标注参数 | `@cuda.jit(device=True)` | `@wp.func` + 标注参数 |
| Python 对象作为参数 | **支持——成员自动成为 kernel 参数** | 不支持(数组需包成 `ti.field`) | 不支持(仅标量与设备数组) | 不支持(需 `wp.array`) |
| 内核内部访问 Python 对象 | **支持——读嵌套成员、调用其方法** | 不支持 | 不支持 | 不支持 |
| 装饰实例方法 | **支持——`self.xxx` 自动成为参数** | `@ti.data_oriented` 类内的实例方法 | 不支持 | 不支持 |
| 装饰静态方法 | **支持** | 不支持(仅上述实例方法) | 不支持 | 不支持 |
| 同进程多后端 | **全部, 中括号自由混用** | 只有一个, 由 `ti.init` 固定 | 仅 CUDA | 仅 CUDA |
| 后端 | OpenCL, CUDA, HIP, Metal | CPU, CUDA, Vulkan 等 | CPU, CUDA | CPU, CUDA |
| 拷贝优化 | **按参数跳过上传/回读** | 不支持 | 不支持 | 不支持 |

这几个项目更强的地方, 选型前值得了解: 自动微分(Taichi、Warp)、稀疏数据结构(Taichi)、面向吞吐的 CPU 执行——本库的 `python` 后端是串行的, 定位是测试。此表依据各项目文档整理, 它们的 API 迭代很快, 依赖某一格之前请核对当前文档。

## 更多文档

[examples/](examples/) 里的编号脚本是各自独立、端到端的演示; [examples/README.md](examples/README.md) 列出全部示例及其依赖:

| 主题 | 示例 |
|---|---|
| `@kernel` 基础、中括号、设备选择 | [01](examples/01_basic_kernel.py)、[02](examples/02_backend_device_selection.py) |
| 二维/三维魔法循环、类方法、按名字调用的子函数 | [03](examples/03_nd_loop_and_class_method.py) |
| kernel 携带的每一种值: 参数、函数体内创建的对象、返回值 | [14](examples/14_heterogeneous_data.py) |
| 向量类型与双面 `funcs` | [04](examples/04_vector_types.py) |
| 常驻设备的 `gnp` 数组、零拷贝、原子操作 | [05](examples/05_gnp_zero_copy_and_atomics.py)、[19](examples/19_device_resident_arrays.py) |
| 手写 kernel: 单文件; 多后端模块 | [06](examples/06_handwritten_kernels.py)、[15](examples/15_kernel_import.py) |
| 底层 OOP API | [07](examples/07_low_level_oop.py) |
| 同一台机器上对比后端 | [08](examples/08_compare_backends.py) |
| 原子操作与共享内存归约 | [09](examples/09_reduction.py) |
| 异步启动; 纯 Python 后端; 返回值与作用域 | [10](examples/10_async_launch.py)、[11](examples/11_python_backend.py)、[11_returns_and_scope.py](examples/11_returns_and_scope.py) |
| kernel 里 `print()`; 图像 | [12](examples/12_print_in_kernel.py)、[13](examples/13_image.py) |
| 科学计算函数与 `device_function` | [16](examples/16_scientific_math.py) |
| Metal 后端 | [17](examples/17_metal_backend.py)、[18](examples/18_metal_device_check.py) |

## 第三方组件

本包原样携带两类第三方材料，各自遵循其原有许可；[NOTICE](NOTICE) 列出了全部明细：

- **内置的 C 预处理器**（[pygpgpu/cparser/pcpp/](pygpgpu/cparser/pcpp/)）——Niall Douglas 与 David Beazley 的 pcpp，其 BSD 风格许可证随目录一同发布；
- **厂商运行时头文件**（`pygpgpu/cuda/driver/include/`、`pygpgpu/opencl/driver/include/`）——NVIDIA CUDA 与 Khronos OpenCL 的 SDK 头文件，原样复制以便在未安装 SDK 的机器上构建 ctypes 层。

## 许可证

MIT
