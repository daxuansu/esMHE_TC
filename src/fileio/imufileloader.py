import os
import sys
import numpy as np
cur_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(cur_dir, '..')
sys.path.append(src_dir)

from common.types import IMU

class ImuFileLoader:
    def __init__(self, filename:str, columns:int, rate:int):
        self.dt_ = 1.0 / float(rate)
        with open(filename, "r", encoding="utf-8-sig", errors="ignore") as f:
            first_line = f.readline()
        self.is_urban_nav_csv_ = "," in first_line and "GPS TOW" in first_line
        if self.is_urban_nav_csv_:
            self.data_ = np.genfromtxt(filename, delimiter=",", skip_header=1)
        else:
            self.data_ = np.genfromtxt(filename, delimiter=None)
        if self.data_.ndim == 1:
            self.data_ = self.data_.reshape(1, -1)
        self.index = 0
        self.pre_time = self._row_time(self.data_[0, :])

    def _row_time(self, data):
        if self.is_urban_nav_csv_:
            return float(data[2])
        return float(data[0])

    def next(self):
        if self.index >= self.data_.shape[0]:
            return None
        data_ = self.data_[self.index, :]
        pre_time = self.pre_time
        imu_ = IMU()
        imu_.time = self._row_time(data_)
        dt = float(imu_.time - pre_time)
        if dt < 0.1:
            imu_.dt = dt
        else:
            imu_.dt = self.dt_

        if self.is_urban_nav_csv_:
            acc = np.array(data_[3:6], dtype=float)
            gyro = np.array(data_[6:9], dtype=float)
            # UrbanNav raw axes are mapped to this mechanization's body frame
            # by consistency checks against gravity closure and short INS runs:
            # body_x = raw_y, body_y = raw_x, body_z = -raw_z.
            axis_map = np.array([[0.0, 1.0, 0.0],
                                 [1.0, 0.0, 0.0],
                                 [0.0, 0.0, -1.0]])
            imu_.dtheta = axis_map @ gyro * imu_.dt
            imu_.dvel = axis_map @ acc * imu_.dt
        else:
            imu_.dtheta = np.array(data_[1:4])
            imu_.dvel = np.array(data_[4:7])

        self.index += 1
        self.pre_time = imu_.time

        return imu_

    def starttime(self):
        return self._row_time(self.data_[0, :])

    def endtime(self):
        return self._row_time(self.data_[-1, :])
    
    def isEof(self):
        return self.index >= self.data_.shape[0]
