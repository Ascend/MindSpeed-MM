# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Normalized distribution matching and velocity regression for MiniMax-H3 DMD2."""

import torch
import torch.nn.functional as F


def shifted_sigma(position, shift):
    return shift * position / (1 + (shift - 1) * position)


def add_noise(clean, noise, sigma):
    return (1 - sigma) * clean + sigma * noise


def clean_from_velocity(noisy, velocity, sigma):
    return noisy - sigma * velocity


def project_student_direction(direction, residual):
    """PDMD endpoint-residual projection, over one complete modality sample.

    Projection coefficients and diagnostics are stop-gradient FP32 values.
    Audio channels belong to the same sample, rather than separate batches.
    """
    with torch.no_grad():
        update = direction.detach().float().reshape(-1)
        axis = residual.detach().float().reshape(-1)
        energy = axis.square().sum()
        coefficient = (update * axis).sum() / energy.clamp_min(1e-12)
        filtered = update - coefficient * axis
        original_norm = torch.linalg.vector_norm(update)
        retained = torch.linalg.vector_norm(filtered) / original_norm.clamp_min(1e-12)
        retained = torch.where(original_norm > 0, retained, torch.ones_like(retained))
        return filtered.reshape(direction.shape), retained


def student_distribution_loss(generated, teacher_clean, critic_clean, epsilon=1e-06, *, pdmd=False, details=False):
    with torch.no_grad():
        if pdmd:
            # Normalize video per batch and audio per channel, then project over the whole modality.
            axes = tuple(range(1, generated.ndim))
            gap = (generated.float() - teacher_clean.float()).abs().mean(dim=axes, keepdim=True)
            weight = (gap + epsilon).reciprocal()
            direction = (critic_clean.float() - teacher_clean.float()) * weight
            residual = critic_clean.float() - generated.detach().float()
            direction, retained = project_student_direction(direction, residual)
        else:
            # DMD2 treats the stereo channels as one sample.
            scale = (generated.detach().float() - teacher_clean.float()).abs().mean().clamp_min(epsilon)
            direction = (critic_clean.float() - teacher_clean.float()) / scale
            retained = None
    # Form the target in FP32 so BF16 subtraction does not erase small updates.
    target = generated.detach().float() - direction
    loss = 0.5 * F.mse_loss(generated.float(), target)
    return (loss, retained) if details else loss


def critic_regression_loss(prediction, noisy, generated, noise, sigma, space, *, endpoint_weighted=False):
    target = generated.detach()
    if endpoint_weighted and space == "velocity":
        endpoint = clean_from_velocity(noisy.float(), prediction.float(), sigma)
        return F.mse_loss(endpoint, target.float()) / float(sigma) ** 2
    if space == "x0":
        return F.mse_loss(clean_from_velocity(noisy.float(), prediction.float(), sigma), target.float())
    if space == "velocity":
        return F.mse_loss(prediction.float(), noise.float() - target.float())
    raise ValueError(f"Unsupported critic loss space: {space}")
