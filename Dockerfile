FROM ros:humble-ros-base-jammy
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3-numpy python3-pip python3-colcon-common-extensions \
    ros-humble-rmw-cyclonedds-cpp ros-humble-geometry-msgs ros-humble-rosgraph-msgs \
    ros-humble-rosidl-default-generators && \
    rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir "numpy>=1.23,<2" "onnxruntime==1.18.1"

COPY interfaces/ /opt/go1_interfaces/src/
RUN source /opt/ros/humble/setup.bash && cd /opt/go1_interfaces && \
    colcon build --packages-select unitree_go --cmake-args -DCMAKE_BUILD_TYPE=Release && \
    rm -rf /opt/go1_interfaces/build /opt/go1_interfaces/log

RUN groupadd --gid 10001 participant && \
    useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp \
    --shell /bin/bash participant
COPY --chmod=755 entrypoint.sh /entrypoint.sh
COPY --chown=participant:participant app/ /opt/go1/app/
COPY --chown=participant:participant policy/ /opt/go1/policy/
ENV ROS_DISTRO=humble RMW_IMPLEMENTATION=rmw_cyclonedds_cpp PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/go1
USER participant:participant
WORKDIR /opt/go1
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ping"]
