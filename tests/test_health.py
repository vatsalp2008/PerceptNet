"""perceptnet.ros2.health: the node's statuses and working mode from what arrives, without ROS."""

import pytest

from perceptnet.ros2.health import ERROR, OK, WARN, ChangeLog, HealthMonitor, Status


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def by_name(mon):
    return {s.name.split(": ")[1]: s for s in mon.statuses()}


def feed(mon, clock, seconds, lidar=True, camera=True, odom=False, ms=8.0, paired=True, skipped=0):
    """Messages at 10 Hz for ``seconds``; each scan processed in ``ms``."""
    for _ in range(int(seconds * 10)):
        clock.t += 0.1
        if camera:
            mon.message("camera")
        if odom:
            mon.message("odometry")
        if lidar:
            mon.message("lidar")
            mon.scan(ms, skipped, paired if camera else False, tracks=5, resets=0)


def test_all_inputs_fresh_is_fusion_and_ok():
    clock = Clock()
    mon = HealthMonitor("fusion", odometry=True, clock=clock)
    feed(mon, clock, 2.0, odom=True)
    s = by_name(mon)
    assert {k: v.level for k, v in s.items()} == {"lidar": OK, "camera": OK, "odometry": OK, "processing": OK,
                                                  "mode": OK}
    assert mon.mode() == "fusion" and s["mode"].values["scans_with_image"] == "1.00"
    assert s["processing"].values["median_ms"] == "8.0"


def test_a_stale_camera_means_lidar_only_and_a_warning():
    clock = Clock()
    mon = HealthMonitor("fusion", clock=clock)
    feed(mon, clock, 1.0)
    feed(mon, clock, 2.0, camera=False)
    s = by_name(mon)
    assert s["camera"].level == WARN and "LiDAR alone" in s["camera"].message   # stale, not needed: WARN
    assert mon.mode() == "lidar_only" and s["mode"].level == WARN and "configured: fusion" in s["mode"].message
    assert s["lidar"].level == OK


def test_a_silent_lidar_hands_detection_to_the_camera():
    clock = Clock()
    mon = HealthMonitor("fusion", clock=clock)
    feed(mon, clock, 1.0)
    assert not mon.lidar_stale()
    feed(mon, clock, 0.2, lidar=False)
    assert not mon.lidar_stale() and mon.mode() == "fusion"      # 0.2 s: still waiting
    feed(mon, clock, 0.2, lidar=False)
    assert mon.lidar_stale() and mon.mode() == "camera_only"     # stale and handed over at once: never "none"
    feed(mon, clock, 2.0, lidar=False)
    s = by_name(mon)
    assert mon.lidar_stale() and mon.mode() == "camera_only"
    assert s["lidar"].level == WARN and "camera alone" in s["lidar"].message    # covered by the fallback
    assert s["mode"].level == WARN and "monocular" in s["mode"].message


def test_no_input_at_all_is_an_error():
    clock = Clock()
    mon = HealthMonitor("fusion", clock=clock)
    feed(mon, clock, 1.0)
    clock.t += 3.0
    s = by_name(mon)
    assert mon.mode() == "none" and s["mode"].level == ERROR
    assert s["lidar"].level == ERROR and s["camera"].level == WARN
    fresh = HealthMonitor("lidar_only", clock=clock, startup_s=5.0)
    assert by_name(fresh)["lidar"].level == WARN                 # just started: waiting
    clock.t += 6.0
    assert by_name(fresh)["lidar"].level == ERROR and "no lidar messages yet" in by_name(fresh)["lidar"].message


def test_processing_time_and_skipped_scans_against_the_budget():
    clock = Clock()
    mon = HealthMonitor("lidar_only", budget_ms=100.0, clock=clock)
    feed(mon, clock, 5.0, camera=False, ms=85.0)
    assert by_name(mon)["processing"].level == WARN               # p99 85 > 80% of 100
    feed(mon, clock, 12.0, camera=False, ms=120.0)
    p = by_name(mon)["processing"]
    assert p.level == ERROR and "over the 100 ms budget" in p.message
    mon2 = HealthMonitor("lidar_only", clock=clock)
    for k in range(100):                                          # one scan skipped before every 10th
        clock.t += 0.1
        mon2.message("lidar")
        mon2.scan(8.0, k // 10, None, tracks=0, resets=0)
    p = by_name(mon2)["processing"]
    assert p.level == WARN and float(p.values["skipped_share"]) == pytest.approx(9 / 109, abs=1e-3)
    assert "camera" not in by_name(mon2)                          # lidar_only expects no camera


def test_stale_odometry_and_full_gpu_memory_warn():
    clock = Clock()
    mon = HealthMonitor("lidar_only", odometry=True, clock=clock)
    feed(mon, clock, 1.0, camera=False, odom=True)
    feed(mon, clock, 2.0, camera=False, odom=False)
    s = by_name(mon)
    assert s["odometry"].level == WARN and "not ego-motion compensated" in s["odometry"].message
    mon.gpu(int(7.5 * 2**30), 8 * 2**30)
    assert by_name(mon)["gpu memory"].level == WARN
    mon.gpu(2 * 2**30, 8 * 2**30)
    assert by_name(mon)["gpu memory"].level == OK


def test_camera_only_mode_watches_the_camera():
    clock = Clock()
    mon = HealthMonitor("camera_only", clock=clock)
    feed(mon, clock, 1.0, lidar=False)
    s = by_name(mon)
    assert "lidar" not in s and s["camera"].level == OK and mon.mode() == "camera_only" and s["mode"].level == OK


def test_without_the_camera_fallback_a_silent_lidar_means_no_detections():
    clock = Clock()
    mon = HealthMonitor("fusion", camera_fallback=False, clock=clock)
    feed(mon, clock, 1.0)
    feed(mon, clock, 2.0, lidar=False)
    assert not mon.lidar_stale() and mon.mode() == "none" and by_name(mon)["lidar"].level == ERROR


def test_change_log_waits_for_a_level_to_hold():
    log = ChangeLog(hold=2)
    st = lambda level: [Status("perceptnet: odometry", level, "")]  # noqa: E731
    assert log.changes(st(OK)) == []                             # OK is where it starts
    assert log.changes(st(WARN)) == []                           # one check: maybe a flicker
    assert log.changes(st(OK)) == []                             # it was
    assert log.changes(st(WARN)) == [] and [s.level for s in log.changes(st(WARN))] == [WARN]
    assert log.changes(st(WARN)) == []                           # logged once
    assert log.changes(st(ERROR)) == [] and [s.level for s in log.changes(st(ERROR))] == [ERROR]
