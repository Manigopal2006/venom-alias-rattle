"""PyTorch differentiation for floating point Venom kernels."""


def _evaluate(torch, expression, inputs):
    op, *args = expression
    if op == "arg":
        return inputs[args[0]]
    if op == "number":
        return torch.full_like(inputs[0], args[0])
    if op == "neg":
        return -_evaluate(torch, args[0], inputs)
    if op == "relu":
        return torch.relu(_evaluate(torch, args[0], inputs))
    if op == "matmul":
        return torch.matmul(inputs[args[0]], inputs[args[1]])
    if op == "sum":
        return inputs[args[0]].sum()
    if op == "dot":
        return (inputs[args[0]] * inputs[args[1]]).sum()
    a = _evaluate(torch, args[0], inputs)
    b = _evaluate(torch, args[1], inputs)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b
    raise ValueError(f"Unsupported gradient operation {op}")


def make_function(torch, expression, native):
    class VenomFunction(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *inputs):
            ctx.save_for_backward(*inputs)
            return native(*inputs)

        @staticmethod
        def backward(ctx, grad_output):
            create_graph = torch.is_grad_enabled()
            with torch.enable_grad():
                # Separate views keep repeated arguments distinct in the graph.
                inputs = tuple(x.view_as(x) if need else x
                               for x, need in zip(ctx.saved_tensors, ctx.needs_input_grad))
                active = [x for x, need in zip(inputs, ctx.needs_input_grad) if need]
                result = _evaluate(torch, expression, inputs)
                if active and result.requires_grad:
                    grads = iter(torch.autograd.grad(result, active, grad_output,
                                                     allow_unused=True, create_graph=create_graph))
                else:
                    grads = iter([None] * len(active))
                return tuple(next(grads) if need else None for need in ctx.needs_input_grad)

    return VenomFunction
