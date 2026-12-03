import math
import unittest

from omnivla_training.gps_course import course_at, course_heading_deg, first_stop, odom_heading_at

LAT, LON = 4.6, -74.07
STEP = 0.0001  # about 11 m


def _gap(a, b):
    return abs((a - b + 180) % 360 - 180)


class GpsCourseTests(unittest.TestCase):
    def test_compass_directions(self):
        self.assertLess(_gap(course_heading_deg([LON, LAT], [LON, LAT + STEP]), 0.0), 2)
        self.assertLess(_gap(course_heading_deg([LON, LAT], [LON + STEP, LAT]), 90.0), 2)
        self.assertLess(_gap(course_heading_deg([LON, LAT], [LON, LAT - STEP]), 180.0), 2)
        self.assertLess(_gap(course_heading_deg([LON, LAT], [LON - STEP, LAT]), 270.0), 2)

    def test_none_when_barely_moved_or_fix_missing(self):
        self.assertIsNone(course_heading_deg([LON, LAT], [LON, LAT + 1e-6]))
        self.assertIsNone(course_heading_deg([float("nan"), LAT], [LON, LAT + STEP]))
        self.assertIsNone(course_heading_deg([], [LON, LAT]))


    def test_course_at_reads_the_fix_back_frames_earlier(self):
        rows = [{"observation.state.waypoints": [LON, LAT + i * 0.00001]} for i in range(40)]
        self.assertLess(_gap(course_at(rows, 30, 15), 0), 2)
        self.assertIsNone(course_at(rows, 0, 15))
        self.assertIsNone(course_at([{}, {}], 1, 1))

    def test_odom_heading_becomes_a_compass_bearing(self):
        rows = [{"observation.state.heading": [y]} for y in (0.0, math.pi / 2, math.pi, -math.pi / 2)]
        for idx, bearing in enumerate((90, 0, 270, 180)):
            self.assertLess(_gap(odom_heading_at(rows, idx), bearing), 1e-6)
        self.assertIsNone(odom_heading_at([{"observation.state.heading": [float("nan")]}], 0))
        self.assertIsNone(odom_heading_at([{}], 0))

    def test_first_stop_finds_where_the_robot_halts(self):
        lats = [LAT + min(i, 20) * 0.00001 for i in range(60)]
        rows = [{"observation.state.waypoints": [LON, lat]} for lat in lats]
        self.assertEqual(first_stop(rows, 16, 59, 15), 35)
        self.assertIsNone(first_stop(rows, 16, 25, 15))
        rows[40] = {"observation.state.waypoints": [float("nan"), LAT]}
        self.assertEqual(first_stop(rows, 40, 59, 15), 41)


if __name__ == "__main__":
    unittest.main()
