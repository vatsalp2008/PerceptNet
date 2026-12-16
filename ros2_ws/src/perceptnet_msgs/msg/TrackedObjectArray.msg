# The tracks perceptnet_node publishes for one LiDAR scan (/perception/tracked_objects).

std_msgs/Header header          # the scan's stamp and frame
bool ego_motion_compensated     # true: odometry removed the vehicle's own motion (velocities over ground)
float32 scan_period             # s between processed scans, which turns per-scan velocity into m/s
TrackedObject[] objects
