"""Move large constant matrix operands into one mmap-friendly signed resource."""
from collections import Counter

import onnx
from onnx import TensorProto, helper, external_data_helper

PAGE = 16384  # arm64 macOS VM page and Metal buffer alignment
TYPE = {TensorProto.FLOAT: (4, 'Project32'), TensorProto.FLOAT16: (2, 'Project16')}


def pixai_attention(model, half):
    """Use ORT's fused attention. Split global queries, never keys or values."""
    if not any(imp.domain == 'com.microsoft' for imp in model.opset_import):
        model.opset_import.add(domain='com.microsoft', version=1)
    graph = model.graph
    nodes = list(graph.node)
    result = []
    heads = 16
    for key, dims in [('flatten', [0, 0, -1]), ('unflatten', [0, 0, heads, 64])]:
        graph.initializer.append(helper.make_tensor('frametag.'+key, TensorProto.INT64, [len(dims)], dims))
    # Both pinned PixAI exports have 32 transformer layers and one pooling head.
    # Q and K are already pre-scaled. Softmax uses FP32 on both CPU graphs.
    layer = 0
    for i, node in enumerate(nodes):
        if node.op_type != 'Softmax':
            result.append(node)
            continue
        layer += 1
        qk = result.pop()
        product = nodes[i+1]
        if (qk.op_type != 'MatMul' or product.op_type != 'MatMul' or
                qk.output[0] != node.input[0] or node.output[0] != product.input[0] or
                any(a.i != -1 for a in node.attribute if a.name == 'axis')):
            raise ValueError(f'Unexpected PixAI attention pattern at layer {layer}')
        out = product.output[0]

        def op(kind, inputs, **attributes):
            dest = f'{out}/frametag{len(result)}'
            result.append(helper.make_node(kind, inputs, [dest], **attributes))
            return dest

        q = op('Transpose', [qk.input[0]], perm=[0, 2, 1, 3])
        q = op('Reshape', [q, 'frametag.flatten'])
        k = op('Transpose', [qk.input[1]], perm=[0, 1, 3, 2])
        v = product.input[1]
        if half:
            q, k, v = (op('Cast', [x], to=TensorProto.FLOAT) for x in (q, k, v))

        def attend(query):
            return op('MultiHeadAttention', [query, k, v], domain='com.microsoft', num_heads=heads, scale=1.)

        if layer % 8 == 0:
            # 9 x 576 queries, each still attends to all 5,184 positions.
            chunks = [f'{out}/part{j}' for j in range(9)]
            result.append(helper.make_node('Split', [q], chunks, axis=1, num_outputs=len(chunks)))
            value = op('Concat', [attend(chunk) for chunk in chunks], axis=1)
        else:
            value = attend(q)
        if half:
            value = op('Cast', [value], to=TensorProto.FLOAT16)
        value = op('Reshape', [value, 'frametag.unflatten'])
        product.CopyFrom(helper.make_node('Transpose', [value], [out], perm=[0, 2, 1, 3]))
    if layer != 33:
        raise ValueError(f'Unexpected PixAI attention count {layer}')
    del graph.node[:]
    graph.node.extend(result)


def prepare(source, graph_path, weights_path, name, half):
    model = onnx.load(source, load_external_data=False)
    graph = model.graph
    tensors = {t.name: t for t in graph.initializer}
    uses = Counter(x for node in graph.node for x in node.input)
    moved = set()
    model.opset_import.add(domain='frametag', version=1)
    # Only the fixed, unbiased linear layers. Preserve all original dtypes,
    # scales, normalization, attention, residuals and classifier activations.
    with weights_path.open('wb') as weights:
        for node in graph.node:
            if node.op_type != 'MatMul' or node.input[1] not in tensors:
                continue
            tensor = tensors[node.input[1]]
            if uses[tensor.name] != 1 or len(tensor.dims) != 2 or tensor.dims[1] % 2:
                continue
            width, op = TYPE[tensor.data_type]
            rows, columns = tensor.dims
            if external_data_helper.uses_external_data(tensor):
                external_data_helper.load_external_data_for_tensor(tensor, str(source.parent))
            raw = tensor.raw_data
            if len(raw) != width * rows * columns:
                raise ValueError(f'Invalid projection data for {tensor.name}')
            offset = weights.tell()
            weights.write(raw)
            weights.write(bytes(-len(raw) % PAGE))
            moved.add(tensor.name)
            tensor.ClearField('raw_data')
            node.CopyFrom(helper.make_node(op, [node.input[0]], node.output, name=node.name,
                domain='frametag', offset=offset, rows=rows, columns=columns))
    if not moved:
        raise ValueError(f'No linear projections found in {source}')
    remaining = [x for x in graph.initializer if x.name not in moved]
    del graph.initializer[:]
    graph.initializer.extend(remaining)
    external_data_helper.load_external_data_for_model(model, str(source.parent))
    if name == 'pixai':
        # Let ONNX Runtime infer intermediate shapes for the rewritten graph.
        # The exported input and output stay fixed at a single image.
        graph.ClearField('value_info')
        pixai_attention(model, half)
    onnx.checker.check_model(model)
    onnx.save(model, graph_path)
    print(f'{graph_path.stem} • {len(moved)} mapped projections', flush=True)
