# cone_perception (C++ port) , Phase 2

Two packages: `cone_perception_msgs` (messages) and `cone_perception` (core library + lifecycle node).
Target: Jetson AGX Xavier, L4T R35 / JetPack 5.1.x, ZED SDK 4.1.4, TensorRT 8.5, CUDA 11.4, ROS 2 Foxy (native on Ubuntu 20.04; Humble also works).

## Layers

| Layer | Files | Depends on |
|---|---|---|
| capture | `capture/zed_capture.*` | ZED SDK |
| inference | `inference/trt_detector.*`, `cuda_kernels.cu`, `postprocess.hpp` | TensorRT, CUDA |
| spatial | `spatial/spatial_projector.hpp` (interface), `zed_object_projector.*` (Option A) | ZED SDK |
| pipeline | `pipeline.*` (capture -> detect -> project) | the three above |
| ros | `ros/cone_perception_node.*` | rclcpp, pipeline |

Option B = a new `ISpatialProjector` implementation (XYZ measure + CUDA kernel); the node and pipeline don't change.

## 1. Build the engine (on the Xavier, not elsewhere)

```bash
# anywhere with ultralytics:
yolo export model=1280.pt format=onnx imgsz=1280 opset=12 simplify=True dynamic=False
#   faster alternative, matches Ultralytics' own rect-inference padding for 1280x720 input
#   and processes ~42% fewer pixels:  imgsz=736,1280

# on the Xavier (inside the container):
sudo nvpmodel -m 0 && sudo jetson_clocks
/usr/src/tensorrt/bin/trtexec --onnx=1280.onnx --saveEngine=/models/1280.engine --fp16
```
Keep I/O as FP32 (the default). The detector reads H, W and class count from the engine.

## 2. Build and run

```bash
colcon build --packages-up-to cone_perception --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 launch cone_perception cone_perception.launch.py
# or manual lifecycle: set autostart: false, then
ros2 lifecycle set /cone_perception configure && ros2 lifecycle set /cone_perception activate
```
Requires CMake >= 3.18 (Ubuntu 20.04 ships 3.16; the Phase 3 Dockerfile installs a newer one).

## 3. Output topics

- `camera_cones` (`std_msgs/Float32MultiArray`), flat `[x, z, color] * N`, same as the Python node (no header).
- `cones` (`cone_perception_msgs/ConeArray`), header stamped with ZED capture time, full 3D position, confidence, raw label.

## Behavioural differences from the Python node

1. Camera grab runs on its own thread (not in a timer callback); rate is set by the camera, not a 20 Hz timer.
2. Grab failures publish nothing (Python published an empty array). After `max_consecutive_failures` the node deactivates itself.
3. Invalid `zed_fps` / resolution is an error at configure time (Python silently fell back).
4. Zero-area boxes after clamping are not sent to the ZED SDK.
5. Resolution is an explicit parameter, default HD720 (what the Python code actually ran, because `1000` was not a valid key).
6. `qos_reliability` defaults to `reliable` for parity, so existing subscribers keep connecting. `best_effort` is lower latency but will NOT connect to a reliable subscriber.
7. The debug `print(obj.raw_label)` is gone.

## Verify on the target (things I could not check without the hardware)

- **Confidence scale.** Python compares `obj.confidence < 0.65` and so does this code. The ZED docs describe `ObjectData::confidence` as 0-100 for its built-in models; I don't know whether custom boxes are rescaled. Run with `--ros-args --log-level cone_perception:=debug` and look at the logged max confidence. If it is 0-100, the old filter was a no-op and `min_confidence` should become e.g. 65.0.
- **`blue_class_id`.** Code says `raw_label == 2`, the comment says "label 0".
- **Host-sync assumption** after `retrieveImage(..., MEM::GPU)` (see comment in `zed_capture.cpp`).
- The ZED/TensorRT/ROS layers were syntax-checked against stub headers only. Compile once on the Jetson and expect to fix small API mismatches. `postprocess.hpp` has real unit tests (`test/test_postprocess.cpp`, passing).
