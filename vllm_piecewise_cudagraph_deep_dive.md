# vLLM Piecewise CUDA Graph 技术深度解析

## 目录
- [概述](#概述)
- [核心问题](#核心问题)
- [整体架构](#整体架构)
- [关键机制详解](#关键机制详解)
  - [1. Splitting Ops（分割操作）](#1-splitting-ops分割操作)
  - [2. Graph Splitting（图分割）](#2-graph-splitting图分割)
  - [3. Piecewise Compilation（分段编译）](#3-piecewise-compilation分段编译)
  - [4. CUDA Graph 封装与调度](#4-cuda-graph-封装与调度)
- [完整执行流程](#完整执行流程)
- [split_module 深度解析](#split_module-深度解析)
- [学习路径与关键代码位置](#学习路径与关键代码位置)

---

## 概述

vLLM的Piecewise CUDA Graph技术是一种创新的图优化策略，它将完整的计算图分割成多个片段，只对满足CUDA Graph要求的片段进行捕获和重放，而将复杂的操作（如Attention）排除在外。这种设计在保证性能的同时，也维护了计算图的灵活性。

### 为什么需要Piecewise CUDA Graph？

**CUDA Graph的限制**：
- 要求所有张量的内存地址固定且不可变
- 操作必须是确定性的，不能有动态控制流
- 无法处理可变长度序列和复杂的注意力计算模式

**Attention操作的复杂性**：
- 需要与KV cache交互，形状复杂且动态变化
- 涉及复杂的索引和内存访问模式
- 不同batch的attention pattern可能完全不同

**解决方案**：
- 将Attention操作排除在CUDA Graph之外（eager执行）
- 对Attention之间的操作（layernorm、linear、activation等）使用CUDA Graph
- 通过混合执行模式获得最佳性能

---

## 核心问题

### 问题1：如何识别需要排除的操作？

**答案**：通过`Splitting Ops`机制。vLLM定义了`_attention_ops`列表，包含所有需要排除的attention相关操作。

### 问题2：如何在不破坏图结构的情况下分割计算图？

**答案**：使用PyTorch FX的`split_module`函数，根据splitting ops将图分割成多个子图，每个子图保持完整的计算语义。

### 问题3：如何确保分割后的子图可以独立编译和执行？

**答案**：通过`PiecewiseCompileInterpreter`遍历分割后的图，对每个非splitting子图进行独立编译，并使用`CUDAGraphWrapper`进行封装。

### 问题4：如何在运行时选择正确的执行路径？

**答案**：通过`CudagraphDispatcher`根据batch descriptor和运行模式，动态决定是使用CUDA Graph重放还是eager执行。

---

## 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Model Forward Pass                        │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              torch.compile (Dynamo Tracing)                 │
│  - Captures computation graph                               │
│  - Attention ops registered as opaque custom ops            │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  Graph Splitting                            │
│  - split_graph() identifies splitting ops                   │
│  - Creates multiple subgraphs                                │
│  - Marks splitting graphs (attention) vs non-splitting       │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              Piecewise Compilation                          │
│  - PiecewiseCompileInterpreter processes each subgraph      │
│  - Compiles only non-splitting subgraphs                    │
│  - Skips compilation for splitting graphs                   │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              CUDA Graph Wrapping                            │
│  - CUDAGraphWrapper wraps compiled subgraphs                │
│  - No wrapper for splitting graphs (attention)              │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              Runtime Execution                              │
│  - CudagraphDispatcher decides execution mode              │
│  - CUDA Graph replay for wrapped subgraphs                  │
│  - Eager execution for attention operations                │
└─────────────────────────────────────────────────────────────┘
```

---

## 关键机制详解

### 1. Splitting Ops（分割操作）

#### 1.1 定义和配置

在`vllm/config/compilation.py`中定义了所有需要作为分割点的操作：

```python
class CompilationConfig:
    # Attention ops; used for piecewise cudagraphs
    _attention_ops: ClassVar[list[str]] = [
        "vllm.unified_attention",
        "vllm.unified_attention_with_output",
        "vllm.mamba_mixer2",
        "vllm.mamba_mixer",
        "vllm.short_conv",
        "vllm.linear_attention",
        "vllm.plamo2_mamba_mixer",
        "vllm.gdn_attention",
        "vllm.sparse_attn_indexer",
    ]
```

#### 1.2 初始化流程

当使用piecewise compilation时，`set_splitting_ops_for_v1()`方法会被调用：

```python
def set_splitting_ops_for_v1(self):
    assert self.level == CompilationLevel.PIECEWISE
    
    if self.splitting_ops is None:
        # 默认使用attention ops作为splitting ops
        self.splitting_ops = list(self._attention_ops)
```

#### 1.3 Attention Custom Op注册

Attention操作通过`direct_register_custom_op`注册为不透明的custom op：

```python
# vllm/attention/layer.py
direct_register_custom_op(
    op_name="unified_attention",
    op_func=unified_attention,
    fake_impl=unified_attention_fake,
    tags=tag_cudagraph_unsafe,  # 关键：标记为cudagraph unsafe
)
```

**关键点**：
- Custom op使得Dynamo将attention视为黑盒，不会深入查看其内部实现
- `tag_cudagraph_unsafe`明确标记该操作不兼容CUDA Graph
- 在FX Graph中，attention表现为一个单一的`call_function`节点

---

### 2. Graph Splitting（图分割）

#### 2.1 SplitItem数据结构

```python
@dataclasses.dataclass
class SplitItem:
    submod_name: str          # 子模块名称，如"submod_0"
    graph_id: int             # 子图ID，用于排序
    is_splitting_graph: bool  # 是否为splitting graph（attention）
    graph: fx.GraphModule     # 子图本身
```

#### 2.2 split_graph实现

核心实现在`vllm/compilation/backends.py`：

```python
def split_graph(graph: fx.GraphModule,
                ops: list[str]) -> tuple[fx.GraphModule, list[SplitItem]]:
    """
    将完整的FX Graph分割成多个子图。
    
    算法：
    1. 遍历所有节点，为每个节点分配subgraph_id
    2. 遇到splitting op时，将该节点分配到一个新的子图（is_splitting_graph=True）
    3. 其他节点分配到当前的子图（is_splitting_graph=False）
    4. 使用torch.fx.passes.split_module实际执行分割
    """
    subgraph_id = 0
    node_to_subgraph_id = {}
    split_op_graphs = []  # 记录哪些subgraph_id是splitting graph
    
    for node in graph.graph.nodes:
        if node.op in ("output", "placeholder"):
            continue
        
        if node.op == 'call_function' and str(node.target) in ops:
            # 遇到splitting op（如attention）
            subgraph_id += 1
            node_to_subgraph_id[node] = subgraph_id
            split_op_graphs.append(subgraph_id)  # 标记为splitting graph
            subgraph_id += 1  # 下一个子图用于splitting op之后的操作
        else:
            # 普通操作，分配到当前子图
            node_to_subgraph_id[node] = subgraph_id
    
    # 使用PyTorch FX的split_module执行实际分割
    split_gm = torch.fx.passes.split_module.split_module(
        graph,
        None,
        lambda node: node_to_subgraph_id[node],
        keep_original_order=True  # 关键：保持节点顺序，确保语义正确
    )
    
    # 构建SplitItem列表
    outputs = []
    for name, module in split_gm.named_modules():
        if "." in name or name == "":
            continue
        
        graph_id = int(name.replace("submod_", ""))
        outputs.append(
            SplitItem(
                name, 
                graph_id, 
                (graph_id in split_op_graphs),  # 判断是否为splitting graph
                module
            )
        )
    
    outputs.sort(key=lambda x: x.graph_id)
    return split_gm, outputs
```

#### 2.3 分割结果示例

假设有一个包含3层Transformer的模型，分割后可能得到：

```
submod_0: [embedding, layernorm, linear]  # is_splitting_graph=False
submod_1: [attention]                      # is_splitting_graph=True
submod_2: [layernorm, linear, activation] # is_splitting_graph=False
submod_3: [attention]                      # is_splitting_graph=True
submod_4: [layernorm, linear, activation] # is_splitting_graph=False
submod_5: [attention]                      # is_splitting_graph=True
submod_6: [layernorm, linear]              # is_splitting_graph=False
```

**关键特性**：
- Splitting graph（attention）不会被编译和cudagraph包装
- 非splitting graph会被编译，并可以被cudagraph捕获

---

### 3. Piecewise Compilation（分段编译）

#### 3.1 PiecewiseCompileInterpreter

`PiecewiseCompileInterpreter`继承自`torch.fx.Interpreter`，负责遍历分割后的图并编译每个子图：

```python
class PiecewiseCompileInterpreter(torch.fx.Interpreter):
    """
    遍历分割后的FX Graph，对非splitting子图进行编译。
    """
    
    def __init__(self, module: torch.fx.GraphModule,
                 compile_submod_names: list[str], 
                 vllm_config: VllmConfig,
                 vllm_backend: "VllmBackend"):
        super().__init__(module)
        self.compile_submod_names = compile_submod_names  # 只包含非splitting子图
        
    def call_module(self, target: str, args, kwargs):
        """当遇到需要编译的子图时，进行编译和包装"""
        output = super().call_module(target, args, kwargs)
        
        if target in self.compile_submod_names:
            # 只有非splitting子图会进入这里
            index = self.compile_submod_names.index(target)
            submod = self.fetch_attr(target)
            
            # 编译子图（使用Inductor或其他backend）
            compiled_graph = self.vllm_backend.compiler_manager.compile(
                submod, args, 
                self.compilation_config.inductor_compile_config,
                self.compilation_config,
                graph_index=index,
                num_graphs=len(self.compile_submod_names),
                runtime_shape=None
            )
            
            # 创建PiecewiseBackend包装编译后的图
            piecewise_backend = PiecewiseBackend(
                submod, self.vllm_config, index,
                len(self.compile_submod_names), 
                sym_shape_indices,
                compiled_graph, self.vllm_backend
            )
            
            # 如果需要piecewise cudagraph，进行包装
            if (self.compilation_config.cudagraph_mode.has_piecewise_cudagraphs() and
                not self.compilation_config.use_inductor_graph_partition):
                self.module.__dict__[target] = static_graph_wrapper_class(
                    runnable=piecewise_backend,
                    vllm_config=self.vllm_config,
                    runtime_mode=CUDAGraphMode.PIECEWISE,
                    cudagraph_options=CUDAGraphOptions(...)
                )
            else:
                self.module.__dict__[target] = piecewise_backend
        
        return output
```

#### 3.2 编译子图列表的构建

在`VllmBackend.compile`中：

```python
# 从piecewise_graphs中筛选出非splitting子图
submod_names_to_compile = [
    item.submod_name for item in self.piecewise_graphs
    if not item.is_splitting_graph  # 排除splitting graph
]

# 传递给Interpreter
PiecewiseCompileInterpreter(
    self.split_gm, 
    submod_names_to_compile,  # 只编译这些子图
    self.vllm_config,
    self
).run(*example_inputs)
```

#### 3.3 PiecewiseBackend

`PiecewiseBackend`负责管理每个子图的编译和执行：

```python
class PiecewiseBackend:
    """
    管理单个子图的编译和执行。
    支持为不同形状（batch size）编译多个版本。
    """
    
    def __init__(self, graph, vllm_config, ...):
        self.graph = graph
        self.compiled_graph_for_general_shape = compiled_graph_for_general_shape
        self.concrete_size_entries = {}  # 存储不同形状的编译结果
        
    def __call__(self, *args):
        """运行时执行：根据实际形状选择编译后的图"""
        runtime_shape = args[self.sym_shape_indices[0]]
        
        if runtime_shape in self.concrete_size_entries:
            entry = self.concrete_size_entries[runtime_shape]
            if not entry.compiled:
                # 首次遇到该形状，进行编译
                entry.runnable = self.vllm_backend.compiler_manager.compile(
                    self.graph, args, ..., runtime_shape=runtime_shape
                )
                entry.compiled = True
            return entry.runnable(*args)
        else:
            # 使用通用形状的编译结果
            return self.compiled_graph_for_general_shape(*args)
```

---

### 4. CUDA Graph 封装与调度

#### 4.1 CUDAGraphWrapper设计

`CUDAGraphWrapper`是一个通用的CUDA Graph包装器，它可以封装任何可调用对象：

```python
class CUDAGraphWrapper:
    """
    为runnable添加CUDA Graph捕获和重放能力。
    
    工作流程：
    1. 初始化时分配runtime_mode（FULL或PIECEWISE）
    2. 运行时从forward context获取runtime_mode和batch_descriptor
    3. 如果mode不匹配，直接调用runnable（eager模式）
    4. 如果mode匹配，进行cudagraph capture或replay
    """
    
    def __init__(self, runnable, vllm_config, runtime_mode, cudagraph_options):
        self.runnable = runnable
        self.runtime_mode = runtime_mode
        self.concrete_cudagraph_entries = {}  # 存储不同batch_descriptor的cudagraph
        
    def __call__(self, *args, **kwargs):
        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode
        
        # 如果mode不匹配，直接eager执行
        if (cudagraph_runtime_mode == CUDAGraphMode.NONE or 
            cudagraph_runtime_mode != self.runtime_mode):
            return self.runnable(*args, **kwargs)
        
        # 查找或创建cudagraph entry
        if batch_descriptor not in self.concrete_cudagraph_entries:
            self.concrete_cudagraph_entries[batch_descriptor] = CUDAGraphEntry(
                batch_descriptor=batch_descriptor
            )
        
        entry = self.concrete_cudagraph_entries[batch_descriptor]
        
        if entry.cudagraph is None:
            # 首次遇到该batch_descriptor，进行capture
            cudagraph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cudagraph, pool=self.graph_pool):
                output = self.runnable(*args, **kwargs)
            
            entry.cudagraph = cudagraph
            entry.output = weak_ref_tensors(output)  # 使用弱引用节省内存
            
            return output
        else:
            # 使用已有的cudagraph进行replay
            entry.cudagraph.replay()
            return entry.output
```

#### 4.2 CudagraphDispatcher

`CudagraphDispatcher`负责在运行时决定使用哪种执行模式：

```python
class CudagraphDispatcher:
    """
    运行时CUDA Graph调度器。
    根据batch_descriptor和attention backend支持情况，决定执行模式。
    """
    
    def __init__(self, vllm_config):
        self.cudagraph_keys = {
            CUDAGraphMode.PIECEWISE: set(),
            CUDAGraphMode.FULL: set(),
        }
        
    def initialize_cudagraph_keys(self, cudagraph_mode, uniform_decode_query_len):
        """初始化所有可能的cudagraph keys"""
        if cudagraph_mode.mixed_mode() != CUDAGraphMode.NONE:
            for bs in self.compilation_config.cudagraph_capture_sizes:
                self.add_cudagraph_key(
                    cudagraph_mode.mixed_mode(),
                    BatchDescriptor(num_tokens=bs, uniform_decode=False)
                )
        
        if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
            # 为decode批次添加FULL模式keys
            ...
    
    def dispatch(self, batch_descriptor, use_cascade_attn=False):
        """
        根据条件返回(runtime_mode, batch_descriptor)
        
        优先级：
        1. 如果batch_descriptor在FULL keys中，返回FULL模式
        2. 如果non_uniform_key在FULL keys中，返回FULL模式
        3. 如果non_uniform_key在PIECEWISE keys中，返回PIECEWISE模式
        4. 否则返回NONE（eager执行）
        """
        if not use_cascade_attn:
            if batch_descriptor in self.cudagraph_keys[CUDAGraphMode.FULL]:
                return CUDAGraphMode.FULL, batch_descriptor
        
        non_uniform_key = batch_descriptor.non_uniform
        if non_uniform_key in self.cudagraph_keys[CUDAGraphMode.PIECEWISE]:
            return CUDAGraphMode.PIECEWISE, non_uniform_key
        
        return CUDAGraphMode.NONE, None
```

#### 4.3 Forward Context传递

运行时信息通过`ForwardContext`传递：

```python
# 在model runner中设置forward context
with set_forward_context(
    batch_descriptor=batch_descriptor,
    cudagraph_runtime_mode=cudagraph_runtime_mode,  # 由dispatcher决定
    ...
):
    output = model(*args)

# 在CUDAGraphWrapper中获取
forward_context = get_forward_context()
batch_descriptor = forward_context.batch_descriptor
cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode
```

---

## 完整执行流程

### 编译时流程

```
1. Model Forward被torch.compile装饰
   ↓
2. Dynamo追踪forward函数，生成FX Graph
   - Attention ops表现为opaque custom op节点
   ↓
3. VllmBackend.compile被调用
   ↓
4. split_graph()根据splitting_ops分割图
   - 创建SplitItem列表
   - splitting graph标记为is_splitting_graph=True
   ↓
5. PiecewiseCompileInterpreter遍历分割后的图
   - 只编译非splitting子图（compile_submod_names）
   - 跳过splitting子图（attention）
   ↓
6. 为每个非splitting子图创建PiecewiseBackend
   - 编译通用形状版本
   - 预留特定形状的编译槽位
   ↓
7. 如果需要piecewise cudagraph，用CUDAGraphWrapper包装
   - runtime_mode=CUDAGraphMode.PIECEWISE
   - splitting子图不被包装
   ↓
8. 返回编译后的模型
```

### 运行时流程

```
1. Model Runner调用model forward
   ↓
2. CudagraphDispatcher.dispatch()决定执行模式
   - 根据batch_descriptor查找匹配的cudagraph key
   - 返回(runtime_mode, batch_descriptor)
   ↓
3. 设置ForwardContext
   - batch_descriptor
   - cudagraph_runtime_mode
   ↓
4. 执行各个子图：
   
   a) 非splitting子图（如layernorm、linear）：
      - 进入CUDAGraphWrapper.__call__
      - 检查runtime_mode是否匹配
      - 如果匹配：capture或replay cudagraph
      - 如果不匹配：eager执行
   
   b) Splitting子图（attention）：
      - 没有CUDAGraphWrapper包装
      - 直接eager执行
      - 不受cudagraph限制
   ↓
5. 返回最终输出
```

### 具体示例

假设有一个forward pass包含：
```
embedding → layernorm → attention → linear → activation → attention → output
```

**编译时**：
- `submod_0`: embedding + layernorm → 编译 → CUDAGraphWrapper包装
- `submod_1`: attention → **不编译，不包装**
- `submod_2`: linear + activation → 编译 → CUDAGraphWrapper包装
- `submod_3`: attention → **不编译，不包装**

**运行时**（batch_size=8，已capture cudagraph）：
- `submod_0`: CUDAGraphWrapper检测到匹配的key → replay cudagraph
- `submod_1`: 直接调用attention实现 → eager执行
- `submod_2`: CUDAGraphWrapper检测到匹配的key → replay cudagraph
- `submod_3`: 直接调用attention实现 → eager执行

---

## split_module 深度解析

### PyTorch FX split_module工作原理

`torch.fx.passes.split_module.split_module`是PyTorch FX提供的图分割工具：

```python
def split_module(
    m: GraphModule,
    root_m: Module,
    split_callback: Callable[[Node], int],
    keep_original_order: bool = False
) -> GraphModule:
    """
    参数：
    - m: 要分割的GraphModule
    - root_m: 根模块（通常为None）
    - split_callback: 函数，为每个节点返回subgraph_id
    - keep_original_order: 是否保持节点顺序
    
    返回：
    - 新的GraphModule，包含多个子模块
    """
```

### 分割算法

1. **第一阶段：节点分组**
   ```python
   for node in m.graph.nodes:
       subgraph_id = split_callback(node)
       # 将node分配到对应的subgraph_id
   ```

2. **第二阶段：创建子模块**
   - 为每个subgraph_id创建一个新的GraphModule
   - 复制该subgraph_id的所有节点到新模块
   - 处理placeholder（输入）和output（输出）

3. **第三阶段：连接子模块**
   - 在主图中用`call_module`节点替换原始节点
   - 保持数据流关系

### 分割后的图结构

```
原始图：
[placeholder] → [op1] → [attention] → [op2] → [output]

分割后：
主图：
[placeholder] → [call_module(submod_0)] → [call_module(submod_1)] → 
  [call_module(submod_2)] → [output]

submod_0:
[placeholder] → [op1] → [output]

submod_1:
[placeholder] → [attention] → [output]

submod_2:
[placeholder] → [op2] → [output]
```

### keep_original_order的重要性

```python
keep_original_order=True  # vLLM使用True
```

**为什么重要**：
- 当图中有mutations（如in-place操作）时，节点顺序影响语义
- Attention操作可能修改KV cache（mutations）
- 保持顺序确保分割后的图与原始图语义一致

### 内存管理考虑

分割后的子图之间通过tensor传递数据：
- 前一个子图的output是后一个子图的input
- 对于piecewise cudagraph，需要确保tensor的内存地址在capture和replay时一致
- 这就是为什么attention的output tensor需要作为input传入（`unified_attention_with_output`）

---

## 学习路径与关键代码位置

### 入门学习路径

1. **理解CUDA Graph基础**
   - PyTorch CUDA Graph文档
   - CUDA Graph的限制和适用场景

2. **理解PyTorch FX**
   - FX Graph是什么
   - `torch.fx`模块的使用
   - `split_module`函数的作用

3. **理解vLLM的编译系统**
   - `vllm/config/compilation.py`: 配置定义
   - `vllm/compilation/backends.py`: 编译后端
   - `vllm/compilation/wrapper.py`: 编译包装器

4. **深入Piecewise机制**
   - `vllm/compilation/backends.py::split_graph`: 图分割
   - `vllm/compilation/backends.py::PiecewiseCompileInterpreter`: 分段编译
   - `vllm/compilation/piecewise_backend.py`: 分段后端

5. **理解CUDA Graph封装**
   - `vllm/compilation/cuda_graph.py::CUDAGraphWrapper`: Graph包装器
   - `vllm/v1/cudagraph_dispatcher.py`: 运行时调度

### 关键代码位置

#### 配置和初始化
- **`vllm/config/compilation.py`**
  - `CompilationConfig._attention_ops`: Attention操作列表
  - `CompilationConfig.set_splitting_ops_for_v1()`: 初始化splitting ops
  - `CUDAGraphMode`: CUDA Graph模式枚举

#### 图分割
- **`vllm/compilation/backends.py`**
  - `SplitItem`: 分割项数据结构（行227-232）
  - `split_graph()`: 图分割核心函数（行235-280）

#### 分段编译
- **`vllm/compilation/backends.py`**
  - `PiecewiseCompileInterpreter`: 分段编译解释器（行286-379）
  - `VllmBackend.compile()`: 编译入口（行550-590）

- **`vllm/compilation/piecewise_backend.py`**
  - `PiecewiseBackend`: 分段后端实现（整个文件）

#### CUDA Graph封装
- **`vllm/compilation/cuda_graph.py`**
  - `CUDAGraphWrapper`: CUDA Graph包装器（行43-199）
  - `CUDAGraphEntry`: Graph条目数据结构（行25-33）

#### 运行时调度
- **`vllm/v1/cudagraph_dispatcher.py`**
  - `CudagraphDispatcher`: 运行时调度器（整个文件）

#### Attention Custom Op
- **`vllm/attention/layer.py`**
  - `unified_attention()`: Attention操作实现（行596-614）
  - `direct_register_custom_op()`: Custom op注册（行626-631）

#### Forward Context
- **`vllm/forward_context.py`**
  - `ForwardContext`: 前向传播上下文
  - `set_forward_context()`: 上下文管理器

### 调试技巧

1. **启用调试日志**
   ```python
   VLLM_LOGGING_LEVEL=DEBUG
   ```

2. **查看编译后的图**
   - 编译后的图保存在：`~/.cache/vllm/torch_compile_cache/.../computation_graph.py`
   - 可以查看分割后的子图结构

3. **查看CUDA Graph捕获日志**
   - 当`cudagraph_options.debug_log_enable=True`时，会打印capture日志

4. **检查splitting ops**
   ```python
   print(compilation_config.splitting_ops)
   print(compilation_config.splitting_ops_contain_attention())
   ```

5. **检查CUDA Graph keys**
   ```python
   print(cudagraph_dispatcher.cudagraph_keys)
   ```

### 常见问题排查

1. **为什么某个操作没有被排除？**
   - 检查该操作是否在`_attention_ops`列表中
   - 检查custom op注册是否正确

2. **为什么cudagraph没有capture？**
   - 检查`cudagraph_mode`是否正确设置
   - 检查`batch_descriptor`是否在`cudagraph_keys`中
   - 检查是否有mutation操作破坏了cudagraph条件

3. **为什么性能没有提升？**
   - 检查是否大部分时间在attention操作上（attention不在cudagraph中）
   - 检查cudagraph replay是否真的被调用
   - 检查batch size是否匹配captured的sizes

---

## 总结

vLLM的Piecewise CUDA Graph技术通过巧妙的图分割策略，实现了：
- **性能优化**：对简单的token-wise操作使用CUDA Graph加速
- **灵活性保持**：复杂的attention操作不受CUDA Graph限制
- **内存效率**：精细的内存管理，output buffer复用
- **可扩展性**：支持多种attention backend和cudagraph模式

这种设计展现了在性能优化和系统灵活性之间取得平衡的优秀工程实践。
