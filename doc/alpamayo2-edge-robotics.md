# Alpamayo 2 Edge for Robotics

**Status: planned, not supported yet.** There is no ApxInf loader, policy, or
published performance result for this checkpoint. This page describes the scope
of the first native port, not a deployment guide.

## Initial scope

The target is NVIDIA's [Alpamayo 2 Edge for Robotics](https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics)
checkpoint, `indoor` waypoint prediction, on Jetson AGX Thor with BF16 weights,
batch size 1, and one fixed input profile. The NVIDIA policy takes a natural
language instruction and a history of front RGB frames in episode order. This
mode uses no odometry. It returns eight future waypoints in the current body
frame as `[forward_m, left_m, yaw_rad]`. These are navigation steps, not
fixed-time samples or actuator commands.

The first port excludes the separate driving checkpoint, the Robotics `offroad`
and visual question answering modes, controller integration, and changes to
precision or the ten-step reference flow schedule. NVIDIA's source is
Apache-2.0; the checkpoint weights are restricted to non-commercial academic
research under the license linked on the model card. ApxInf does not distribute
the weights.

## Execution and acceptance

The native path targets the existing Python policy and `VlaRuntime` interfaces.
The vision and language backbone prepares per-layer prefix K/V once. The action
expert attends to the prefix and current waypoint tokens at each of ten flow
steps; there is no autoregressive text generation in the waypoint path.

Acceptance follows the [porting workflow](porting-workflow.md) and the
[accelerator contract](model-execution-wiring.md#accelerator-port-acceptance):

- Compare the processor outputs, representative intermediate tensors, and final
  waypoints against the [NVIDIA reference](https://github.com/NVlabs/alpamayo2-edge-robotics)
  using identical initial noise. Check at least two different observations in
  the fixed profile. Compare XY and wrapped yaw in their physical units.
- Keep intermediates on the GPU after input upload and until output download.
  Verify eager and CUDA Graph parity, repeated replay, and changed-input replay
  through the public policy. Running the Python reference alone does not satisfy
  these gates.
- Record latency and peak memory for the accepted profile. Report correctness
  and performance separately; offline parity is not a navigation-quality result.
