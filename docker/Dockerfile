# syntax=docker/dockerfile:1.4

ARG BASE_IMAGE=nvcr.io/nvidia/l4t-jetpack:r35.3.1
ARG ROS_DISTRO=foxy

FROM ubuntu:20.04 AS zed-installer
ARG L4T_MAJOR=35
ARG L4T_MINOR=3
ARG ZED_SDK_SERIES=4.1
ARG ZED_URL=https://download.stereolabs.com/zedsdk/${ZED_SDK_SERIES}/l4t${L4T_MAJOR}.${L4T_MINOR}/jetsons

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY docker/zed/ /zed-local/
RUN mkdir -p /zed \
    && if ls /zed-local/*.run >/dev/null 2>&1; then \
         cp /zed-local/*.run /zed/zed_installer.run; \
       else \
         curl -fL --retry 3 -o /zed/zed_installer.run "${ZED_URL}"; \
       fi \
    && chmod +x /zed/zed_installer.run

FROM ${BASE_IMAGE} AS zed-base
ARG ROS_DISTRO
ARG L4T_MAJOR=35
ARG L4T_REVISION=3.1
ENV DEBIAN_FRONTEND=noninteractive ROS_DISTRO=${ROS_DISTRO}

RUN apt-get update && apt-get install -y --no-install-recommends curl gnupg2 ca-certificates \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
         -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=arm64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu focal main" \
         > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
         ros-${ROS_DISTRO}-ros-base ros-${ROS_DISTRO}-rclcpp-lifecycle \
         ros-${ROS_DISTRO}-rclcpp-components ros-${ROS_DISTRO}-lifecycle-msgs \
         ros-${ROS_DISTRO}-launch-ros \
	ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
        zstd curl ca-certificates lsb-release udev libusb-1.0-0 libgomp1 libpng-dev \
        libturbojpeg python3-pip \
    && rm -rf /var/lib/apt/lists/*

COPY --from=zed-installer /zed/zed_installer.run /tmp/zed_installer.run
RUN echo "# R${L4T_MAJOR} (release), REVISION: ${L4T_REVISION}, GCID: 0, BOARD: t186ref, EABI: aarch64, DATE: Thu Jan  1 00:00:00 UTC 2024" > /etc/nv_tegra_release \
    && /tmp/zed_installer.run -- silent skip_tools skip_cuda \
    && rm -f /etc/nv_tegra_release /tmp/zed_installer.run

FROM zed-base AS build
RUN pip3 install --no-cache-dir "cmake>=3.22,<4" \
    && apt-get update && apt-get install -y --no-install-recommends python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

RUN set -e; \
    for f in /usr/local/cuda/bin/nvcc /usr/include/aarch64-linux-gnu/NvInfer.h /usr/local/zed/zed-config.cmake; do \
        test -e "$f" || { echo "PREFLIGHT FAILED: missing $f"; exit 1; }; \
    done; \
    cmake --version | head -1

WORKDIR /opt/cone_ws
COPY src/ src/

SHELL ["/bin/bash", "-c"]
RUN source "/opt/ros/${ROS_DISTRO}/setup.bash" \
    && colcon build \
        --install-base /opt/cone_ws/install \
        --build-base /tmp/cone_build \
        --parallel-workers 2 \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=72 -DBUILD_TESTING=OFF \
    && rm -rf /tmp/cone_build

FROM ${BASE_IMAGE} AS runtime
ARG ROS_DISTRO
ARG L4T_MAJOR=35
ARG L4T_REVISION=3.1
ENV DEBIAN_FRONTEND=noninteractive ROS_DISTRO=${ROS_DISTRO}

RUN apt-get update && apt-get install -y --no-install-recommends curl gnupg2 ca-certificates \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
         -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=arm64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu focal main" \
         > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
         ros-${ROS_DISTRO}-ros-base ros-${ROS_DISTRO}-rclcpp-lifecycle \
         ros-${ROS_DISTRO}-rclcpp-components ros-${ROS_DISTRO}-lifecycle-msgs \
         ros-${ROS_DISTRO}-launch-ros \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
        zstd curl ca-certificates lsb-release udev libusb-1.0-0 libgomp1 libpng-dev libturbojpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=zed-installer /zed/zed_installer.run /tmp/zed_installer.run
RUN echo "# R${L4T_MAJOR} (release), REVISION: ${L4T_REVISION}, GCID: 0, BOARD: t186ref, EABI: aarch64, DATE: Thu Jan  1 00:00:00 UTC 2024" > /etc/nv_tegra_release \
    && /tmp/zed_installer.run -- silent runtime_only skip_tools skip_cuda \
    && rm -f /etc/nv_tegra_release /tmp/zed_installer.run

COPY --from=build /opt/cone_ws/install /opt/cone_ws/install
COPY docker/ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh

RUN apt-get update && apt-get install -y --no-install-recommends ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

VOLUME ["/models"]
VOLUME ["/usr/local/zed/settings", "/usr/local/zed/resources"]

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["ros2", "launch", "cone_perception", "cone_perception.launch.py"]
