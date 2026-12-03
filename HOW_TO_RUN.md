# Running cone_perception in Docker on the Jetson AGX Xavier

Everything below is done **on the Jetson** (Ubuntu 20.04, JetPack 5.x / L4T R35, ZED SDK 4.1.4).
Replace `<x>` / `<x.y>` with your L4T values from step 1.

## How Docker and the camera fit together

- The container does **not** see the ZED SDK installed on the host. The SDK is installed again **inside the image**, once, at build time. You do not need the host copy for the container (keep it if you like; do not run both at the same time).
- The container **can** use the camera plugged into the Jetson. `run.sh` gives it `/dev` (the ZED's video and IMU devices) and the NVIDIA runtime (GPU). Only one program can open the camera at a time: stop any host process using it (your old Python node, ZED Explorer, ...) before starting the container.
- ROS topics reach the host and other machines because the container uses the host network (`--network host`). Use the same `ROS_DOMAIN_ID` and Foxy on both sides.

## 1. Check the host (once)

```bash
cat /etc/nv_tegra_release          # e.g. "R35 (release), REVISION: 3.1"  ->  <x>=3, <x.y>=3.1
docker info | grep -i runtimes     # must contain "nvidia"
sudo nvpmodel -m 0 && sudo jetson_clocks
```
If `nvidia` is missing from the runtimes, install `nvidia-container-toolkit` / re-flash with the JetPack components, then `sudo systemctl restart docker`. Optional: make it the default runtime in `/etc/docker/daemon.json`.

## 2. Unpack the project and add the ZED installer

```bash
mkdir -p ~/cone_ws && unzip cone_perception_cpp.zip -d ~/cone_ws && cd ~/cone_ws
cp /path/to/ZED_SDK_Tegra_L4T35.*_v4.1.4.zstd.run docker/zed/
```
Use the Jetson installer you originally used for the host SDK (for the same L4T). If you no longer have it, download "ZED SDK 4.1.4 for Jetson, L4T 35.x" from <https://www.stereolabs.com/developers/release/>. If `docker/zed/` is empty the build tries a download URL that I could not verify and may fail.

## 3. Build the image (long the first time)

```bash
docker build -f docker/Dockerfile -t cone_perception:xavier \
  --build-arg L4T_MINOR=<x> --build-arg L4T_REVISION=<x.y> .
```
A message starting with `PREFLIGHT FAILED` names the missing CUDA/TensorRT/ZED file.

## 4. Create the TensorRT engine (once per device)

Export the ONNX from your `1280.pt` on any machine with ultralytics (`pip install ultralytics`):
```bash
yolo export model=1280.pt format=onnx imgsz=1280 opset=12 simplify=True dynamic=False
```
Copy `1280.onnx` into `~/cone_ws/models/`, then build the engine **with the container**:
```bash
cd ~/cone_ws
./docker/run.sh /usr/src/tensorrt/bin/trtexec \
  --onnx=/models/1280.onnx --saveEngine=/models/1280.engine --fp16
```
Takes several minutes. You should now have `~/cone_ws/models/1280.engine`. If `trtexec` is not at that path: `./docker/run.sh bash -c 'find / -name trtexec 2>/dev/null'`.

## 5. (Recommended) Give the container the camera calibration

The ZED downloads its factory calibration from Stereolabs on first use. Skip that, and the internet requirement, by copying the host's calibration into the container's volume:
```bash
docker volume create zed-settings
docker run --rm -v zed-settings:/dst -v /usr/local/zed/settings:/src:ro ubuntu:20.04 cp -a /src/. /dst/
```
(If the host never ran the camera, skip this step and let the first start download it.)

## 6. First run (foreground, to see the logs)

```bash
cd ~/cone_ws
./docker/run.sh
```
The default config expects `/models/1280.engine`, which is the file from step 4. You should see `Configured`, `Activated` and every 100 frames a line with grab / detect / project timings. Stop with Ctrl+C.

To change a parameter (engine name, thresholds, `blue_class_id`, QoS, ...):
```bash
cp src/cone_perception/config/cone_perception.yaml ~/cone.yaml     # edit it
PARAMS=$HOME/cone.yaml ./docker/run.sh
```

## 7. Check that it works (second terminal)

```bash
docker exec -it cone_perception /ros_entrypoint.sh ros2 lifecycle get /cone_perception   # active [3]
docker exec -it cone_perception /ros_entrypoint.sh ros2 topic hz /cones                  # ~ camera fps
docker exec -it cone_perception /ros_entrypoint.sh ros2 topic echo /camera_cones --once  # [x, z, color, ...]
```
Your other ROS 2 Foxy nodes on the Jetson (or the network) can subscribe to `/camera_cones` (same message as before) or `/cones` (new, with header and confidence) directly.

## 8. Normal operation

```bash
DETACH=1 ./docker/run.sh            # start in background; comes back after reboot (--restart unless-stopped)
docker logs -f cone_perception      # logs
docker stop cone_perception         # stop
docker rm cone_perception           # remove (needed before starting it again with the same name)
```
After changing code: re-run step 3 (cached layers make it faster), then `docker rm -f cone_perception` and start again.

## 9. If something goes wrong

| Symptom | Fix |
|---|---|
| `CAMERA NOT DETECTED` / cannot open | Another process holds the ZED; use a USB 3 port; `lsusb` inside `./docker/run.sh bash` should list "Stereolabs" |
| `Detected Tegra_L4T..., required exact ...` during build | `L4T_MINOR` does not match the installer you put in `docker/zed/` |
| `Failed to deserialize engine` | Engine built elsewhere or with another TensorRT; redo step 4 with this image |
| Node does not become active | `docker logs cone_perception` shows the reason (wrong engine path, bad fps/resolution pair) |
| Container name already in use | `docker rm -f cone_perception` |
| First start very slow | ZED optimises models once; stored in the `zed-resources` volume, so later starts are fast |
| Build out of memory | `--parallel-workers 1` in the Dockerfile's colcon line, or add swap |

## 10. Two things to verify with real data

1. **Confidence scale.** The old and new code drop detections with `confidence < 0.65`. The ZED may report 0-100 for custom boxes. Run with debug logs (`ros2 launch ... --ros-args --log-level cone_perception:=debug` inside the container) and compare. If it is 0-100, set `min_confidence` to 65.0.
2. **Blue class id.** Code uses `raw_label == 2` (kept as `blue_class_id: 2`), the old comment says label 0. Confirm with your model's class list.

Nothing here has been compiled against Foxy, the ZED SDK or TensorRT yet. If the build prints an error, send it to me.
