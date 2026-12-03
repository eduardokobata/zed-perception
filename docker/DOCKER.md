# Phase 3: Docker build and run (Jetson AGX Xavier, L4T R35)

Layout expected: `ws/src/` (the two ROS packages), `ws/docker/` (this folder). Run every command from `ws/`.

## 0. Host prerequisites (once)

```bash
cat /etc/nv_tegra_release          # e.g. "R35 (release), REVISION: 3.1" -> L4T_MINOR=3, L4T_REVISION=3.1
sudo nvpmodel -m 0 && sudo jetson_clocks
docker info | grep -i runtimes     # must list "nvidia"
```
JetPack 5 ships its own NVIDIA container runtime. `nvidia-docker2` / `--gpus all` are the dGPU packaging; on Jetson you use `--runtime nvidia`. To make it the default (optional), set in `/etc/docker/daemon.json`:
```json
{ "default-runtime": "nvidia", "runtimes": { "nvidia": { "path": "nvidia-container-runtime", "runtimeArgs": [] } } }
```
then `sudo systemctl restart docker`.

## 1. Build (on the Xavier)

```bash
docker build -f docker/Dockerfile -t cone_perception:xavier \
  --build-arg L4T_MINOR=3 --build-arg L4T_REVISION=3.1 .
```
- Set `L4T_MINOR` / `L4T_REVISION` to **your host's** values (step 0). The ZED installer aborts on an L4T mismatch.
- **ZED download URL:** the default URL follows Stereolabs' scheme from memory and I could not verify it. If the build fails at the download, get the Jetson L4T35 `.run` for 4.1.4 from <https://www.stereolabs.com/developers/release/>, put it in `docker/zed/`, and rebuild. It is picked up automatically, no network needed.
- Base image: `nvcr.io/nvidia/l4t-jetpack:r35.3.1` (CUDA, cuDNN, TensorRT included) plus ROS 2 Foxy from apt. A base tag older than the host's L4T minor is fine. Override with `--build-arg BASE_IMAGE=...` (use the tag matching your host if it exists).
- A failed **PREFLIGHT** message means CUDA, TensorRT headers or the ZED SDK is missing from the image. The log names the file.
- Expect a long first build and keep `--parallel-workers 2` (shared RAM). Final image has no compilers or sources.

## 2. Create the TensorRT engine (on the Xavier, inside the container)

Put your `1280.onnx` (export in `src/README.md`) in `./models/`, then:
```bash
./docker/run.sh /usr/src/tensorrt/bin/trtexec \
  --onnx=/models/1280.onnx --saveEngine=/models/1280.engine --fp16
```
If `trtexec` is not at that path inside the image: `./docker/run.sh bash -c 'find / -name trtexec 2>/dev/null'`.
The engine is tied to this device and TensorRT version, so keep it in `./models/`, not in the image.

## 3. Run

```bash
./docker/run.sh                          # starts the node (autostart: configure + activate)
```
Check from a second terminal (same host, `--network host`):
```bash
docker exec -it $(docker ps -q --filter ancestor=cone_perception:xavier) /ros_entrypoint.sh \
  bash -c 'ros2 lifecycle get /cone_perception && ros2 topic hz /cones && ros2 topic echo /camera_cones --once'
```
Override parameters with a mounted YAML:
```bash
docker run ... -v $PWD/my.yaml:/params.yaml cone_perception:xavier \
  ros2 launch cone_perception cone_perception.launch.py params_file:=/params.yaml
```
(Easier: add `-v $PWD/my.yaml:/params.yaml` to `run.sh` and pass the launch command as arguments.)

## 4. What `run.sh` passes and why

| Flag | Purpose |
|---|---|
| `--runtime nvidia` | GPU, TensorRT and CUDA libs from the host JetPack |
| `--privileged -v /dev:/dev` | ZED 2i is USB3 UVC + HID/IMU. Device nodes change on hot-plug, so fine-grained `--device` flags break. For a tighter setup use `--device /dev/bus/usb --device-cgroup-rule 'c 81:* rmw' --device-cgroup-rule 'c 189:* rmw'` plus the `hidraw` major from `ls -l /dev/hidraw*`, and test unplug/replug |
| `--network host --ipc host` | DDS discovery with the rest of the car; Fast DDS shared memory between containers |
| `-v zed-settings`, `-v zed-resources` | Named volumes. They hold the camera's factory calibration (downloaded from Stereolabs on first run, so the first start needs internet, or copy `/usr/local/zed/settings/SN*.conf` in) and the SDK's optimised-model cache |
| `-v ./models:/models` | TensorRT engine and ONNX |

## 5. GUI (X11)

```bash
GUI=1 ./docker/run.sh rviz2
```
This runs `xhost +local:root` and mounts `/tmp/X11-unix` with `DISPLAY`. Over SSH use `ssh -X` and make sure `$DISPLAY` is set on the Jetson. Run `xhost -local:root` when done. `rviz2` is not in the image; add `ros-foxy-rviz2` to the apt list in the Dockerfile's ROS step if you want it.

## 6. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `Detected Tegra_L4T35.x, required exact ...` at build | `L4T_MINOR` does not match the `.run` you supplied/downloaded |
| `CAMERA NOT DETECTED` | USB 3 port/cable, or `/dev` not mounted; try `lsusb` inside the container |
| `Failed to deserialize engine` | Engine built on another device/TensorRT version; rebuild with `trtexec` in this image |
| Node stays unconfigured | `ros2 lifecycle` log shows why; usually wrong `engine_path` or ZED fps/resolution pair |
| First start very slow | ZED downloads calibration and optimises models once; cached in the named volumes |
| Out-of-memory during build | Lower `--parallel-workers` to 1, add swap |
