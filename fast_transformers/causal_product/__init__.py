#
# Copyright (c) 2020 Idiap Research Institute, http://www.idiap.ch/
# Written by Angelos Katharopoulos <angelos.katharopoulos@idiap.ch>,
# Apoorv Vyas <avyas@idiap.ch>
#

import torch

from .causal_product_cpu import causal_dot_product as causal_dot_product_cpu, \
    causal_dot_backward as causal_dot_backward_cpu

try:
    from .causal_product_cuda import \
        causal_dot_product as causal_dot_product_cuda, \
        causal_dot_backward as causal_dot_backward_cuda
except ImportError:
    causal_dot_product_cuda = causal_dot_backward_cuda = None


class CausalDotProduct(torch.autograd.Function):
    """Compute the weighted sum of values but attending only to previous
    values."""
    dot = {
        "cpu": causal_dot_product_cpu,
        "cuda": causal_dot_product_cuda
    }
    dot_backward = {
        "cpu": causal_dot_backward_cpu,
        "cuda": causal_dot_backward_cuda
    }

    @staticmethod
    def forward(ctx, Q, K, V):
        # Save the inputs for the gradient computation
        ctx.save_for_backward(Q, K, V)

        # Create the output tensor
        device = Q.device
        N, H, L, _ = Q.shape
        _, _, _, M = V.shape
        product = torch.zeros((N, H, L, M), device=device)

        # 处理 MPS 设备的特殊情况：将张量转移到 CPU 进行计算
        if device.type == "mps":
            # 保存原始设备信息
            ctx.original_device = device
            # 将张量转移到 CPU
            Q_cpu = Q.data.cpu()
            K_cpu = K.data.cpu()
            V_cpu = V.data.cpu()
            product_cpu = torch.zeros((N, H, L, M), device="cpu")
            # 在 CPU 上执行计算
            CausalDotProduct.dot["cpu"](
                Q_cpu,
                K_cpu,
                V_cpu,
                product_cpu
            )
            # 将结果转回 MPS 设备
            product.data.copy_(product_cpu)
        else:
            # 对于 CPU 和 CUDA 设备，直接使用对应的实现
            CausalDotProduct.dot[device.type](
                Q.data,
                K.data,
                V.data,
                product
            )

        return product

    @staticmethod
    def backward(ctx, grad_out):
        # Extract the saved tensors
        Q, K, V = ctx.saved_tensors
        device = Q.device

        # Allocate memory for the gradients
        grad_Q = torch.zeros_like(Q)
        grad_K = torch.zeros_like(K)
        grad_V = torch.zeros_like(V)

        # 处理 MPS 设备的特殊情况：将张量转移到 CPU 进行梯度计算
        if device.type == "mps":
            # 将张量和梯度输出转移到 CPU
            Q_cpu = Q.data.cpu()
            K_cpu = K.data.cpu()
            V_cpu = V.data.cpu()
            grad_out_cpu = grad_out.cpu()
            grad_Q_cpu = torch.zeros_like(Q_cpu)
            grad_K_cpu = torch.zeros_like(K_cpu)
            grad_V_cpu = torch.zeros_like(V_cpu)
            # 在 CPU 上执行梯度计算
            CausalDotProduct.dot_backward["cpu"](
                Q_cpu,
                K_cpu,
                V_cpu,
                grad_out_cpu,
                grad_Q_cpu,
                grad_K_cpu,
                grad_V_cpu
            )
            # 将梯度结果转回 MPS 设备
            grad_Q.data.copy_(grad_Q_cpu)
            grad_K.data.copy_(grad_K_cpu)
            grad_V.data.copy_(grad_V_cpu)
        else:
            # 对于 CPU 和 CUDA 设备，直接使用对应的实现
            CausalDotProduct.dot_backward[device.type](
                Q.data,
                K.data,
                V.data,
                grad_out,
                grad_Q,
                grad_K,
                grad_V
            )

        return grad_Q, grad_K, grad_V


# Alias the autograd functions to python style snake case naming
causal_dot_product = CausalDotProduct.apply
