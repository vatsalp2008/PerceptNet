# One tracked object, in the frame of the enclosing TrackedObjectArray's header (the LiDAR's).

uint64 id                       # unique among the node's tracks for as long as it runs
string class_id                 # Car, Pedestrian or Cyclist
float32 score                   # the score the publishing rule judged (the track's mean so far)

geometry_msgs/Pose pose         # box centre; orientation is the heading, a rotation about +z
geometry_msgs/Vector3 size      # length (x), width (y), height (z) in m

# Velocity in m/s, from the tracker's constant-velocity Kalman filter. Over the ground when the
# array's ego_motion_compensated is true, otherwise relative to the sensor.
geometry_msgs/Vector3 velocity
float32 speed                   # over the ground plane: hypot(velocity.x, velocity.y), m/s

# Row-major 6x6 covariance of (x, y, z, vx, vy, vz), in m and m/s.
float64[36] covariance

uint32 age                      # scans since the track started
uint32 hits                     # detections associated with it so far
uint32 scans_since_detection    # 0: detected in this scan; more: its box is the filter's prediction
