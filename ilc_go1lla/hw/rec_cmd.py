# records /joint_cmd_r (relay output -> Pi) and /joint_states for N s: rows [t, kind(0 cmd / 1 js), 12 q]
import sys, time, numpy as np, rclpy
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import JointState
out, secs = sys.argv[1], float(sys.argv[2]); R = []
rclpy.init(); n = rclpy.create_node('rec_cmd')
n.create_subscription(Float64MultiArray, '/joint_cmd_r', lambda m: R.append([time.monotonic(), 0] + list(m.data[:12])), qos_profile_sensor_data)
n.create_subscription(JointState, '/joint_states', lambda m: R.append([time.monotonic(), 1] + list(m.position[:12])) if len(R) % 25 == 0 else None, qos_profile_sensor_data)
t0 = time.monotonic()
while time.monotonic() - t0 < secs: rclpy.spin_once(n, timeout_sec=0.01)
np.save(out, np.array(R))
