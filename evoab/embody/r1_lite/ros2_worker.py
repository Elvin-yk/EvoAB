"""Python 3.10 worker for the Galaxea Ubuntu 22.04 / ROS 2 Humble SDK."""

import argparse
import base64
from functools import partial
import json
import math
import sys
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, JointState

ARMS = ("left", "right")
JOINT_TARGET = "/motion_target/target_joint_state_arm_{}"
GRIPPER_TARGET = "/motion_target/target_position_gripper_{}"
MOCA_GET_PARAMETERS = "/moca_adapter/get_parameters"
EE_ENABLE = "end_effector_control.enable"
EE_LEFT = "end_effector_control.enable_left_ee"
EE_RIGHT = "end_effector_control.enable_right_ee"
MAX_JOINT_VEL_RAD_S = 1.5


class SDK:
    def __init__(self, args):
        self.args = args
        self.cameras_only = bool(args.cameras_only)
        node_name = "evoab_r1_lite_cameras" if self.cameras_only else "evoab_r1_lite"
        self.node = rclpy.create_node(node_name)
        self.samples = {}
        self._samples_lock = threading.Lock()
        self._sample_ready = threading.Condition(self._samples_lock)
        self._stop = threading.Event()
        self._spin_thread = None
        self.last_dispatch_ns = 0
        self.joint_publishers = {}
        self.gripper_publishers = {}
        self.param_client = None
        inputs = {("camera", name): (topic, CompressedImage) for name, topic in args.camera_topics.items()}
        if not self.cameras_only:
            inputs.update({
                **{("pose", side): (f"/motion_control/pose_ee_arm_{side}", PoseStamped) for side in ARMS},
                **{("joints", side): (f"/hdas/feedback_arm_{side}", JointState) for side in ARMS},
                **{("gripper", side): (f"/hdas/feedback_gripper_{side}", JointState) for side in ARMS},
            })
            self.param_client = self.node.create_client(GetParameters, MOCA_GET_PARAMETERS)
        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                                durability=DurabilityPolicy.VOLATILE)
        for key, (topic, kind) in inputs.items():
            self.node.create_subscription(kind, topic, partial(self.receive, key), sensor_qos)
        if args.motion and not self.cameras_only:
            for side in ARMS:
                self.joint_publishers[side] = self.node.create_publisher(JointState, JOINT_TARGET.format(side), 1)
                self.gripper_publishers[side] = self.node.create_publisher(JointState, GRIPPER_TARGET.format(side), 1)
        if self.cameras_only:
            self._spin_thread = threading.Thread(target=self._spin_loop, name="r1-lite-camera-spin", daemon=True)
            self._spin_thread.start()

    def query_control_mode(self):
        if self.param_client is None:
            raise RuntimeError("Controller mode query is unavailable on the camera-only worker")
        if not self.param_client.wait_for_service(timeout_sec=2.0):
            raise RuntimeError(f"Service {MOCA_GET_PARAMETERS} is unavailable")
        req = GetParameters.Request()
        req.names = [EE_ENABLE, EE_LEFT, EE_RIGHT]
        future = self.param_client.call_async(req)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=2.0)
        if not future.done() or future.result() is None:
            raise RuntimeError(f"Unconfirmed {MOCA_GET_PARAMETERS} reply")
        values = future.result().values
        if len(values) != 3 or any(v.type != ParameterType.PARAMETER_BOOL for v in values):
            raise RuntimeError("Could not read boolean end_effector_control parameters from moca_adapter")
        return {name: v.bool_value for name, v in zip(req.names, values)}

    def _spin_loop(self):
        while not self._stop.is_set() and rclpy.ok():
            rclpy.spin_once(self.node, timeout_sec=0.02)

    def close(self):
        self._stop.set()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=2.0)

    def receive(self, key, msg):
        stamp = msg.header.stamp
        sample = (stamp.sec * 1_000_000_000 + stamp.nanosec, msg)
        with self._sample_ready:
            self.samples[key] = sample
            self._sample_ready.notify_all()

    def read_cameras(self, cameras):
        keys = [("camera", name) for name in cameras]
        deadline = time.monotonic() + self.args.timeout
        while rclpy.ok() and not self._stop.is_set():
            now = self.node.get_clock().now().nanoseconds
            oldest = now - int(self.args.max_age * 1e9)
            newest = now + 50_000_000
            with self._sample_ready:
                missing = [key for key in keys if not oldest < self.samples.get(key, (0,))[0] <= newest]
                if not missing:
                    stamps = [self.samples[key][0] for key in keys]
                    if max(stamps) - min(stamps) <= 100_000_000:
                        return {
                            "captured_at": min(stamps) / 1e9,
                            "images": {
                                name: base64.b64encode(bytes(self.samples["camera", name][1].data)).decode("ascii")
                                for name in cameras
                            },
                        }
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if missing:
                        sources = ", ".join(name for _, name in missing)
                        raise RuntimeError(f"Missing fresh camera feedback: {sources}")
                    raise RuntimeError("Camera feedback timestamps differ by more than 100 ms")
                if self._spin_thread is not None:
                    self._sample_ready.wait(timeout=min(remaining, 0.05))
                    continue
            rclpy.spin_once(self.node, timeout_sec=min(remaining, 0.05))
        raise RuntimeError("ROS context closed")

    def read(self, cameras=(), *, after=0):
        keys = [(field, side) for side in ARMS for field in ("pose", "joints", "gripper")]
        keys.extend(("camera", name) for name in cameras)
        deadline = time.monotonic() + self.args.timeout
        while rclpy.ok():
            now = self.node.get_clock().now().nanoseconds
            oldest = max(after, self.last_dispatch_ns, now - int(self.args.max_age * 1e9))
            newest = now + 50_000_000
            missing = [key for key in keys if not oldest < self.samples.get(key, (0,))[0] <= newest]
            if not missing:
                stamps = [self.samples[key][0] for key in keys]
                if max(stamps) - min(stamps) <= 100_000_000:
                    return self.feedback(cameras)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if missing:
                    sources = ", ".join(f"{side}/{field}" if side else field for field, side in missing)
                    raise RuntimeError(f"Missing fresh SDK feedback: {sources}")
                raise RuntimeError("SDK feedback timestamps differ by more than 100 ms")
            rclpy.spin_once(self.node, timeout_sec=min(remaining, 0.05))
        raise RuntimeError("ROS context closed")

    def feedback(self, cameras):
        arms = {}
        for side in ARMS:
            _, measured = self.samples["pose", side]
            _, joints = self.samples["joints", side]
            _, grip = self.samples["gripper", side]
            p, q = measured.pose.position, measured.pose.orientation
            arm_payload = {
                "pose": {"position": [p.x, p.y, p.z], "quaternion": [q.w, q.x, q.y, q.z]},
                "frame_id": measured.header.frame_id,
                "joints": list(joints.position[:6]),
                "gripper_mm": grip.position[0],
            }
            if len(joints.velocity) >= 6:
                arm_payload["joint_velocities"] = list(joints.velocity[:6])
            arms[side] = arm_payload
        stamp = min(self.samples[field, side][0]
                    for side in ARMS for field in ("pose", "joints", "gripper"))
        data = {"arms": arms, "captured_at": stamp / 1e9}
        if cameras:
            data["captured_at"] = min(self.samples["camera", name][0] for name in cameras) / 1e9
            data["images"] = {name: base64.b64encode(bytes(self.samples["camera", name][1].data)).decode("ascii")
                              for name in cameras}
        return data

    def prepare(self, targets, stamp, max_joint_vel=None):
        if not self.args.motion:
            raise RuntimeError("ROS worker is running in observation mode")
        vel = float(self.args.max_joint_vel if max_joint_vel is None else max_joint_vel)
        if not math.isfinite(vel) or not 0 < vel <= MAX_JOINT_VEL_RAD_S:
            raise ValueError(f"max_joint_vel_rad_s must be in (0, {MAX_JOINT_VEL_RAD_S}]")
        messages = []
        for side, target in targets.items():
            joint_pub, grip_pub = self.joint_publishers[side], self.gripper_publishers[side]
            for pub, topic in ((joint_pub, JOINT_TARGET.format(side)), (grip_pub, GRIPPER_TARGET.format(side))):
                if pub.get_subscription_count() == 0 or self.node.count_publishers(topic) != 1:
                    raise RuntimeError(f"Expected a controller subscriber and one publisher on {topic}")
            positions = target["joints"]
            if len(positions) != 6 or any(not math.isfinite(float(v)) for v in positions):
                raise ValueError(f"{side} target must specify six finite joint positions")
            command = JointState()
            command.header.stamp = stamp.to_msg()
            command.position = [float(v) for v in positions]
            command.velocity = [vel] * 6
            messages.append((joint_pub, command))
            if target["send_gripper"]:
                opening = JointState()
                opening.header.stamp = command.header.stamp
                opening.position = [100.0 * float(target["gripper"])]
                messages.append((grip_pub, opening))
        return messages

    def exchange(self, request):
        dispatched = False
        try:
            op = request["operation"]
            if op == "read":
                min_wait_s = max(0.0, float(request.get("min_wait_s") or 0.0))
                if request.get("fresh") or min_wait_s > 0.0:
                    after = self.node.get_clock().now().nanoseconds + int(min_wait_s * 1e9)
                else:
                    after = 0
                data = self.read(request["cameras"], after=after)
            elif op == "read_cameras":
                data = self.read_cameras(request["cameras"])
            elif op == "control_mode":
                modes = self.query_control_mode()
                data = {
                    "end_effector_control": modes,
                    "joint_control_ready": not (modes[EE_ENABLE] and (modes[EE_LEFT] or modes[EE_RIGHT])),
                }
            elif op == "step":
                stamp = self.node.get_clock().now()
                messages = self.prepare(request["targets"], stamp, request.get("max_joint_vel_rad_s"))
                dispatched = True
                for pub, message in messages:
                    pub.publish(message)
                self.last_dispatch_ns = self.node.get_clock().now().nanoseconds
                after = self.last_dispatch_ns + int(self.args.period * 1e9)
                data = self.read(after=after)
            else:
                raise ValueError("Unknown SDK worker operation")
            return json.dumps({"data": data}, allow_nan=False)
        except Exception as error:
            return json.dumps({"error": str(error), "dispatched": dispatched})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-topics", type=json.loads, required=True)
    parser.add_argument("--period", type=float, required=True)
    parser.add_argument("--timeout", type=float, required=True)
    parser.add_argument("--max-age", type=float, required=True)
    parser.add_argument("--max-joint-vel", type=float, default=0.5)
    parser.add_argument("--motion", action="store_true")
    parser.add_argument("--cameras-only", action="store_true")
    args = parser.parse_args()
    rclpy.init(args=[])
    sdk = SDK(args)
    try:
        for line in sys.stdin:
            print(sdk.exchange(json.loads(line)), flush=True)
    finally:
        sdk.close()
        sdk.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
