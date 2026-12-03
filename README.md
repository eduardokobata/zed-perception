# Introduction

This project implements a camera-based cone detection pipeline for Unicamp E-Racing formula student driverless. It uses a ZED 2i stereo camera and a YOLO model to detect and classify cones, then estimates their 3D positions using the camera's depth information. The resulting detections are published through ROS 2 and used by other parts of the autonomous system.

The pipeline runs on a Jetson AGX Xavier inside Docker, using TensorRT to accelerate inference.

The node reads the ZED 2i camera, detects cones in the left image with a YOLO model running on TensorRT, uses the ZED depth to get the 3D position of each cone, and publishes the cones on ROS 2 for SLAM and path planning.


Setup:

- Jetson AGX Xavier, JetPack 5.1.x (L4T R35, Ubuntu 20.04)
- ZED 2i with ZED SDK 4.1.x
- TensorRT 8.5 and CUDA 11.4 (included in JetPack)
- ROS 2 Foxy
- YOLO detection model (Ultralytics)


<p align="center">
  <img src="images/perception.jpg" width="75%">
</p>

## Folders

```
docker/        Dockerfile and the scripts to build and run the container
docker/zed/    the ZED SDK installer goes here
models/        YOLO models (.engine)
src/           ROS2 packages
```

## How it works

```
grab image  ->  YOLO inference  ->  depth estimation  ->  publish coordinates
 capture/        inference/           spatial/              ros/
```

Every frame goes through these four steps, one after the other.

1. Grab image (`capture/`). The ZED takes a stereo image and computes the depth map. The left image stays in GPU memory.
2. YOLO inference (`inference/`). A CUDA kernel resizes the image to the model size, the same way Ultralytics does in Python. TensorRT runs the model. A second CUDA kernel removes weak predictions, then the CPU runs NMS. The result is a list of 2D boxes with a class.
3. Depth estimation (`spatial/`). The boxes are given to the ZED SDK, which uses the depth map to get the 3D position of each cone. Cones with NaN position or low confidence are dropped.
4. Publish coordinates (`ros/`). The cones are sent on `/camera_cones` and `/cones`, with the time the image was taken.

`pipeline.cpp` connects steps 1 to 3.

Only `ros/` depends on ROS. The rest is plain C++ and CUDA.

The node is a ROS 2 lifecycle node. Opening the camera and loading the model happen at startup, before the node becomes active, so the first frame is not slow. The frames are processed in their own thread, as fast as the camera sends them. If the camera stops working, the node deactivates itself after `max_consecutive_failures`.

## Installation

On the Jetson, in the project folder:

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks
cat /etc/nv_tegra_release
```

The second command prints something like `R35 (release), REVISION: 6.0`. That means L4T 35.6, so `L4T_MINOR=6` and `L4T_REVISION=6.0`.

Then:

1. Put the ZED SDK installer in `docker/zed/`.
2. Put the ZED calibration file in the `zed-settings` volume.
3. Put `1280.onnx` in `models/`, your model must be named '1280.pt' or '1280.onnx' or '1280.engine'
4. Run:

```bash
L4T_MINOR=6 L4T_REVISION=6.0 ./docker/build_and_run.sh
```

The first build takes a long time. Each step is explained below.

## ZED SDK

The container does not use the ZED SDK installed on the Jetson. It installs its own copy when the image is built.

Download the ZED SDK 4.1 installer for Jetson from https://www.stereolabs.com/developers/release/. It must match your L4T version, or the install fails. Put it in `docker/zed/`. Only one `.run` file can be in that folder.

```bash
cp ~/Downloads/ZED_SDK_Tegra_L4T35.6_v4.1.*.zstd.run docker/zed/
```

When building, give the same L4T version:

```bash
L4T_MINOR=6 L4T_REVISION=6.0 ./docker/build_and_run.sh
```

## ZED calibration

Each ZED camera has its own calibration file with the lens intrinsics and the distance between the two lenses. The depth, and so the cone positions, depend on it. The SDK looks for it in:

```
/usr/local/zed/settings/SN<serial>.conf
```

If the file is not there, the SDK tries to download it when the camera opens. On the car there is usually no internet, so the camera will not open. Add the file before going to the track.

In the container this folder is a Docker volume called `zed-settings`. You only need to fill it once.

If the camera has already been used on the Jetson itself, copy the file from there:

```bash
docker volume create zed-settings
docker run --rm -v zed-settings:/dst -v /usr/local/zed/settings:/src:ro ubuntu:20.04 cp -a /src/. /dst/
```

Otherwise download it using the serial number on the camera, then copy it in:

```bash
wget -O SN12345678.conf "https://calib.stereolabs.com/?SN=12345678"
docker run --rm -v zed-settings:/dst -v "$PWD":/src:ro ubuntu:20.04 cp /src/SN12345678.conf /dst/
```

To see what is in the volume:

```bash
docker run --rm -v zed-settings:/s ubuntu:20.04 ls -l /s
```

## YOLO models

Models go in `models/`. This folder is mounted at `/models` in the container. The node loads the file set in `engine_path` (default `/models/1280.engine`).

- `.pt` is the trained model.
- `.onnx` is the exported model.
- `.engine` is the TensorRT model the node runs. It only works on the Jetson that built it.

Export the ONNX on any computer with Ultralytics:

```bash
pip install ultralytics
yolo export model=1280.pt format=onnx imgsz=1280 opset=12 simplify=True dynamic=False
```

The model must have fixed input size and the normal Ultralytics output (no NMS inside the model). The node reads the input size and the number of classes from the engine.

Build the engine on the Jetson. `build_and_run.sh` does it for you if `models/1280.engine` is missing and `models/1280.onnx` exists. To do it by hand, for example for a model with another name:

```bash
./docker/run.sh /usr/src/tensorrt/bin/trtexec \
  --onnx=/models/my_model.onnx --saveEngine=/models/my_model.engine --fp16
```

It takes a few minutes. Then set `engine_path: "/models/my_model.engine"` in your parameter file.

The current model uses these classes:

| id | cone |
|---|---|
| 0 | blue |
| 1 | yellow |
| 2 | large orange |
| 3 | small orange |

If you train a model with a different order, change `blue_class_id`.

## Running

```bash
./docker/build_and_run.sh               # build and run
./docker/build_and_run.sh --no-build    # run without building
./docker/build_and_run.sh --detach      # run in the background, starts again after reboot
./docker/build_and_run.sh --logs        # show the logs of the background container
```

If `~/cone.yaml` exists, it is used as the parameter file. This lets you change parameters without rebuilding the image:

```bash
cp src/cone_perception/config/cone_perception.yaml ~/cone.yaml
```

Other useful commands:

```bash
./docker/run.sh bash                    # shell inside the container
docker rm -f cone_perception            # remove the container
```

Only one program can use the ZED at a time. Close ZED Explorer or any other node that uses the camera first.

When the node is working, it prints `Configured`, `Activated`, and every 100 frames the time spent in each step.

To check the output from another terminal:

```bash
docker exec -it cone_perception /ros_entrypoint.sh ros2 topic echo /camera_cones --once
```

Other computers and nodes must use the same `ROS_DOMAIN_ID`. The container uses Cyclone DDS, so it is best to use it on the other side too:

```bash
sudo apt install ros-foxy-rmw-cyclonedds-cpp
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

The node publishes with best effort QoS. A subscriber using reliable QoS will receive nothing. Use `rclcpp::SensorDataQoS()` in the subscriber, or set `qos_reliability: "reliable"`.

## Topics

There is no publishing rate parameter. The node publishes once for every frame it processes, so the rate comes from the camera. It is set by `zed_fps`, unless processing a frame takes longer than one camera frame. In that case the rate is as fast as the Jetson can go. You may check it with `ros2 topic hz /camera_cones`.

`/camera_cones` (`std_msgs/Float32MultiArray`)

Three numbers per cone: `[x, z, color, x, z, color, ...]`. `x` is metres to the right of the camera, `z` is metres forward, `color` is 0 for blue and 1 for any other cone. When no cone is seen, an empty array is sent.

`/cones` (`cone_perception_msgs/ConeArray`)

A header with the time the image was taken, and for each cone its 3D position, `color`, `raw_label` (the class id from the table above) and `confidence` (0 to 100). Use this one if you need the time for sensor fusion, or need to tell yellow and orange cones apart.

`/camera_cones_test` (`std_msgs/Float32MultiArray`)

Sends `[1, 2, 0]` ten times a second without using the camera. If a subscriber gets this topic but not `/camera_cones`, the network is fine and the problem is in the camera or detection. Turn it off for track runs with `publish_test_topic: false`.

## Parameters

You may change the parameters in `src/cone_perception/config/cone_perception.yaml`.

| Parameter | Meaning |
|---|---|
| `autostart` | Automatically starts the node |
| `engine_path` | Path to the TensorRT model |
| `conf_threshold` | Minimum YOLO detection confidence |
| `iou_threshold` | IoU threshold used for Non-Maximum Suppression (NMS) |
| `zed_resolution` | Camera resolution (`VGA`, `HD720`, `HD1080` or `HD2K`) |
| `zed_fps` | Camera frame rate (15, 30, 60 or 100 FPS, depending on resolution) |
| `zed_depth_mode` | Depth estimation mode (`PERFORMANCE`, `QUALITY`, `ULTRA` or `NEURAL`) |
| `coordinate_system` | Coordinate convention: `image` (x right, y down, z forward) or `ros` (x forward, y left, z up). `/camera_cones` requires `image` |
| `box_expand_per_side` | Expands each bounding box by this fraction on each side before depth estimation |
| `blue_class_id` | YOLO class ID assigned to blue cones |
| `min_confidence` | Minimum ZED depth confidence required to keep a cone |
| `publish_legacy` | Enables publishing on `/camera_cones` |
| `publish_cones` | Enables publishing on `/cones` |
| `publish_test_topic` | Enables publishing on `/camera_cones_test` |
| `qos_reliability` | ROS 2 QoS reliability policy (`best_effort` or `reliable`) |
| `max_consecutive_failures` | Maximum number of consecutive failed frames before the node deactivates |


## Optimizations

In a Formula Student's context, latency is very important. For every 10 ms of delay, for instance, the car moves 15 cm making it a difference for the algorithms

What the code already does to be fast:

- The image goes from the camera to the model without leaving the GPU. There is no OpenCV and no copy to the CPU.
- All preprocessing is one CUDA kernel.
- Weak predictions are removed on the GPU, so very little data goes back to the CPU.
- All memory is allocated once at startup, never per frame.
- The model runs in FP16 and the engine is built on the Xavier itself.
- The model runs a few times at startup so the first real frame is not slow.
- Best effort QoS, so old messages are never resent.

Always measure with `sudo nvpmodel -m 0 && sudo jetson_clocks`, otherwise the Jetson runs slower and the times change between runs.

Ideas to make it faster, not done yet:

- Export with `imgsz=736,1280` instead of 1280. A 1280x720 image fits with almost no padding and the model has about 42 % fewer pixels to process. No code change is needed.
- Use `PERFORMANCE` or `QUALITY` depth mode. `ULTRA` uses a lot of the GPU that YOLO also needs. Check that far cones are still placed correctly.
- Use CUDA graphs to cut the cost of launching kernels on the CPU.
- Copy only the boxes found, not the whole buffer.
- Pin the worker thread to one CPU core.
- To move to JetPack 6, change `enqueueV2` to `enqueueV3` (TensorRT 10 removed it).

## Building without Docker

You need JetPack 5.1, the ZED SDK installed in `/usr/local/zed`, ROS 2 Foxy and CMake 3.18 or newer (`pip3 install "cmake>=3.22,<4"`).

```bash
mkdir -p ~/cone_ws && cd ~/cone_ws
cp -r /path/to/cone_perception_cpp/src .
source /opt/ros/foxy/setup.bash
colcon build --packages-up-to cone_perception \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=72
source install/setup.bash
ros2 launch cone_perception cone_perception.launch.py params_file:=$HOME/cone.yaml
```

Without Docker, `engine_path` must be the real path to the engine, and the calibration file goes in `/usr/local/zed/settings/`.

## Problems

| Problem | Fix |
|---|---|
| `Detected Tegra_L4T35.x, required exact ...` when building | the ZED installer does not match `L4T_MINOR` |
| `CAMERA NOT DETECTED` | another program is using the ZED, or it is in a USB 2 port |
| camera does not open without internet | the calibration file is missing |
| `Failed to deserialize engine` | the engine was built somewhere else. Build it again on this Jetson |
| node does not start | read the log. Usually `engine_path` is wrong |
| subscriber gets nothing | QoS, `ROS_DOMAIN_ID` or DDS is different. Check `/camera_cones_test` first |
| log says `no cones` but YOLO detections > 0 | the ZED dropped them. Lower `min_confidence` or check the depth |
| container name already in use | `docker rm -f cone_perception` |
| build runs out of memory | add swap |
