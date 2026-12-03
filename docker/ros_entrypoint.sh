#!/bin/bash
set -e
source "/opt/ros/${ROS_DISTRO:-foxy}/setup.bash"
source /opt/cone_ws/install/setup.bash
exec "$@"
