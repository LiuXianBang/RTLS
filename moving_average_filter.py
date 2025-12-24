"""
RTLS 移动平均滤波模块
对位置数据进行平滑处理
"""

import numpy as np
from typing import List, Tuple
from collections import deque


class MovingAverageFilter:
    """
    移动平均滤波器
    对最近N个数据点取平均值
    """

    def __init__(self, window_size: int = 10):
        """
        初始化移动平均滤波器

        Args:
            window_size: 滤波窗口大小
        """
        self.window_size = window_size
        self.data = deque(maxlen=window_size)

    def update(self, value: float) -> float:
        """
        添加新数据并返回滤波后的值

        Args:
            value: 新的数据值

        Returns:
            滤波后的平均值
        """
        self.data.append(value)
        return np.mean(self.data)

    def is_ready(self) -> bool:
        """检查滤波器是否已收集足够数据"""
        return len(self.data) >= self.window_size

    def reset(self):
        """重置滤波器"""
        self.data.clear()


class MovingAverageExcludeFilter:
    """
    移动平均滤波器（排除最大最小值）
    对最近N个数据点排除最大最小值后取平均
    """

    def __init__(self, window_size: int = 10):
        """
        初始化滤波器

        Args:
            window_size: 滤波窗口大小（至少为3）
        """
        if window_size < 3:
            raise ValueError("窗口大小至少为3")

        self.window_size = window_size
        self.data = deque(maxlen=window_size)

    def update(self, value: float) -> float:
        """
        添加新数据并返回滤波后的值

        Args:
            value: 新的数据值

        Returns:
            排除极值后的平均值
        """
        self.data.append(value)

        if len(self.data) < 3:
            # 数据不足，直接返回平均值
            return np.mean(self.data)

        # 排除最大值和最小值
        data_array = np.array(self.data)
        max_val = np.max(data_array)
        min_val = np.min(data_array)

        sum_val = np.sum(data_array) - max_val - min_val
        count = len(self.data) - 2

        return sum_val / count

    def is_ready(self) -> bool:
        """检查滤波器是否已收集足够数据"""
        return len(self.data) >= self.window_size

    def reset(self):
        """重置滤波器"""
        self.data.clear()


class Position3DFilter:
    """
    三维位置滤波器
    对X、Y、Z三个坐标分别进行滤波
    """

    def __init__(self, filter_type: str = "ma", window_size: int = 10):
        """
        初始化位置滤波器

        Args:
            filter_type: 滤波器类型 ("ma"=移动平均, "me"=排除极值的移动平均)
            window_size: 滤波窗口大小
        """
        self.filter_type = filter_type
        self.window_size = window_size

        if filter_type == "ma":
            self.x_filter = MovingAverageFilter(window_size)
            self.y_filter = MovingAverageFilter(window_size)
            self.z_filter = MovingAverageFilter(window_size)
        elif filter_type == "me":
            self.x_filter = MovingAverageExcludeFilter(window_size)
            self.y_filter = MovingAverageExcludeFilter(window_size)
            self.z_filter = MovingAverageExcludeFilter(window_size)
        else:
            raise ValueError(f"未知的滤波器类型: {filter_type}")

    def update(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        """
        更新位置并返回滤波后的坐标

        Args:
            x, y, z: 新的位置坐标

        Returns:
            (滤波后的x, y, z)
        """
        fx = self.x_filter.update(x)
        fy = self.y_filter.update(y)
        fz = self.z_filter.update(z)

        return fx, fy, fz

    def is_ready(self) -> bool:
        """检查滤波器是否已收集足够数据"""
        return (self.x_filter.is_ready() and
                self.y_filter.is_ready() and
                self.z_filter.is_ready())

    def reset(self):
        """重置所有滤波器"""
        self.x_filter.reset()
        self.y_filter.reset()
        self.z_filter.reset()


if __name__ == "__main__":
    # 测试代码
    print("=== 移动平均滤波器测试 ===\n")

    # 测试普通移动平均
    print("1. 移动平均滤波器 (窗口=5)")
    ma_filter = MovingAverageFilter(window_size=5)

    test_data = [10, 12, 11, 13, 10, 14, 11, 12, 13, 11]
    print("输入 -> 输出")
    for val in test_data:
        filtered = ma_filter.update(val)
        ready = "✓" if ma_filter.is_ready() else " "
        print(f"{val:4.1f} -> {filtered:5.2f} {ready}")

    # 测试排除极值的移动平均
    print("\n2. 排除极值的移动平均滤波器 (窗口=5)")
    me_filter = MovingAverageExcludeFilter(window_size=5)

    test_data_noisy = [10, 12, 25, 11, 13, 2, 14, 11, 12, 13]
    print("输入 -> 输出 (注意异常值25和2)")
    for val in test_data_noisy:
        filtered = me_filter.update(val)
        ready = "✓" if me_filter.is_ready() else " "
        print(f"{val:4.1f} -> {filtered:5.2f} {ready}")

    # 测试三维位置滤波
    print("\n3. 三维位置滤波器测试")
    pos_filter = Position3DFilter(filter_type="me", window_size=5)

    print("位置 (x, y, z) -> 滤波后")
    for i in range(10):
        x = 2.0 + np.random.normal(0, 0.1)
        y = 3.0 + np.random.normal(0, 0.1)
        z = 0.5 + np.random.normal(0, 0.05)

        fx, fy, fz = pos_filter.update(x, y, z)
        ready = "✓" if pos_filter.is_ready() else " "
        print(f"({x:5.2f}, {y:5.2f}, {z:5.2f}) -> ({fx:5.2f}, {fy:5.2f}, {fz:5.2f}) {ready}")
