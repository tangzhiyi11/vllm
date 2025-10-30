# vLLM Graph模式下如何排除Attention的机制详解

## 概述

vLLM在graph模式下使用**piecewise cudagraph**机制，将attention操作排除在cudagraph之外，而其他操作（如layernorm、linear、activation等）都被包含在cudagraph中。这种设计的核心思想是：
- Attention操作通常比较复杂，难以满足cudagraph的严格限制（如固定内存地址、不可变操作等）
- 其他操作通常是token-wise的，比较容易满足cudagraph的要求
- 通过混合模式，既获得了cudagraph的性能优势，又保持了attention操作的灵活性

## 核心机制

### 1. Attention注册为Custom Op

在 `vllm/attention/layer.py` 中，attention操作被注册为PyTorch的custom op：

```python
direct_register_custom_op(
    op_name="unified_attention",
    op_func=unified_attention,
    fake_impl=unified_attention_fake,
    tags=tag_cudagraph_unsafe,  # 标记为cudagraph unsafe
)
```

**关键点**：
- 使用 `direct_register_custom_op` 将attention包装成一个**不透明的custom op**
- 标记 `tag_cudagraph_unsafe`，明确表示该操作不兼容cudagraph
- 当`torch.compile`/Dynamo进行graph捕获时，会将attention视为一个**黑盒操作**，不会深入查看其内部实现

### 2. Splitting Ops配置

在 `vllm/config/compilation.py` 中定义了attention操作列表：

```python
_attention_ops: ClassVar[list[str]] = [
    "vllm.unified_attention",
    "vllm.unified_attention_with_output",
    "vllm.mamba_mixer2",
    "vllm.mamba_mixer",
    # ... 其他attention相关操作
]
```

当使用piecewise compilation时，`set_splitting_ops_for_v1()` 方法会将这些attention ops设置为 `splitting_ops`：

```python
def set_splitting_ops_for_v1(self):
    if self.splitting_ops is None:
        # 默认使用attention ops作为splitting ops
        self.splitting_ops = list(self._attention_ops)
```

### 3. Graph分割 (Graph Splitting)

在 `vllm/compilation/backends.py` 的 `split_graph` 函数中，根据 `splitting_ops` 将整个计算图分割成多个子图：

```python
def split_graph(graph: fx.GraphModule, ops: list[str]) -> tuple[fx.GraphModule, list[SplitItem]]:
    # 遍历所有节点，标记哪些节点属于哪个子图
    for node in graph.graph.nodes:
        if node.op == 'call_function' and str(node.target) in ops:
            # 遇到splitting op（如attention），创建新的子图
            subgraph_id += 1
            node_to_subgraph_id[node] = subgraph_id
            split_op_graphs.append(subgraph_id)  # 标记为splitting graph
            subgraph_id += 1
        else:
            # 其他节点属于当前子图
            node_to_subgraph_id[node] = subgraph_id
    
    # 使用torch.fx.passes.split_module分割图
    split_gm = torch.fx.passes.split_module.split_module(
        graph, None, lambda node: node_to_subgraph_id[node], keep_original_order=True)
```

**分割结果**：
- 每个attention操作成为一个独立的子图（`is_splitting_graph=True`）
- attention操作之间的部分（如layernorm、linear、activation等）成为其他子图（`is_splitting_graph=False`）

### 4. Piecewise编译和CUDAGraph包装

在 `PiecewiseCompileInterpreter` 中，只对**非splitting的子图**进行编译和cudagraph包装：

```python
submod_names_to_compile = [
    item.submod_name for item in self.piecewise_graphs
    if not item.is_splitting_graph  # 排除splitting graph（attention）
]

# 对非splitting子图进行编译
PiecewiseCompileInterpreter(self.split_gm, submod_names_to_compile, ...).run(*example_inputs)
```

然后，只有非splitting的子图会被包装在 `CUDAGraphWrapper` 中：

```python
if (self.compilation_config.cudagraph_mode.has_piecewise_cudagraphs() and
    not self.compilation_config.use_inductor_graph_partition):
    # 只对非splitting子图进行cudagraph包装
    if target in self.compile_submod_names:  # compile_submod_names中不包含splitting graph
        self.module.__dict__[target] = static_graph_wrapper_class(
            runnable=piecewise_backend,
            runtime_mode=CUDAGraphMode.PIECEWISE,
            ...)
```

**关键点**：
- Splitting graph（attention）**不会被编译**，也不会被cudagraph包装
- 非splitting graph会被编译，并被`CUDAGraphWrapper`包装，可以在运行时进行cudagraph capture/replay

### 5. 运行时执行

在运行时，`CudagraphDispatcher` 决定是否使用cudagraph：

```python
def dispatch(self, batch_descriptor: BatchDescriptor, use_cascade_attn: bool = False):
    # 检查是否有匹配的cudagraph key
    if batch_descriptor in self.cudagraph_keys[CUDAGraphMode.PIECEWISE]:
        return CUDAGraphMode.PIECEWISE, batch_descriptor
    # 否则返回NONE，直接运行eager模式
    return CUDAGraphMode.NONE, None
```

**执行流程**：
1. 对于非splitting子图：如果在cudagraph中，则replay；否则eager执行
2. 对于splitting子图（attention）：**始终eager执行**，不在cudagraph中

## 内存管理细节

一个重要的设计细节是attention操作的**输出缓冲区复用**：

```python
# attention操作在V1中，output tensor作为input传入
torch.ops.vllm.unified_attention_with_output(
    query, key, value, output, layer_name, ...
)
```

这种方式允许：
- CUDAGraph管理非attention部分的内存分配
- Attention操作复用传入的output buffer，无需在cudagraph中分配新内存
- 整个计算流程的内存管理更加精细和可控

## 总结

vLLM通过以下机制实现graph模式下排除attention：

1. **Custom Op注册**：将attention注册为不透明的custom op，Dynamo不会深入查看
2. **Splitting Ops配置**：将attention ops配置为splitting ops
3. **Graph分割**：根据splitting ops将计算图分割成多个子图
4. **选择性编译和包装**：只对非splitting子图进行编译和cudagraph包装
5. **运行时调度**：attention始终eager执行，其他操作根据情况使用cudagraph

这种设计既保证了性能（通过cudagraph加速大部分操作），又保持了灵活性（attention操作不受cudagraph限制）。
