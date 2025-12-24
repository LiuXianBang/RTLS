"""
RTLS 卡尔曼滤波算法模块
用于对测距数据进行滤波，减少测量噪声
"""

import numpy as np
from typing import Dict, Tuple


class KalmanFilter:
    """
    一维卡尔曼滤波器
    用于对UWB测距数据进行实时滤波
    """

    def __init__(self, process_noise: float = 0.018, measurement_noise: float = 0.542):
        """
        初始化卡尔曼滤波器

        Args:
            process_noise: 过程噪声协方差 Q (默认 0.018)
            measurement_noise: 测量噪声协方差 R (默认 0.542)
        """
        self.Q = process_noise          # 过程噪声协方差
        self.R = measurement_noise      # 测量噪声协方差

        # 状态变量
        self.x_last = 0.0              # 上一次的最优估计值
        self.p_last = 1.0              # 上一次的估计协方差

        self.x_mid = 0.0               # 预测值
        self.p_mid = 0.0               # 预测协方差

        self.kg = 0.0                  # 卡尔曼增益
        self.x_now = 0.0               # 当前最优估计值
        self.p_now = 0.0               # 当前估计协方差

        self.initialized = False

    def update(self, measurement: float) -> float:
        """
        更新滤波器并返回滤波后的值

        Args:
            measurement: 测量值

        Returns:
            滤波后的估计值
        """
        # 首次测量，直接使用测量值初始化
        if not self.initialized:
            self.x_last = measurement
            self.initialized = True
            return measurement

        # 1. 预测步骤
        self.x_mid = self.x_last
        self.p_mid = self.p_last + self.Q

        # 2. 计算卡尔曼增益
        self.kg = self.p_mid / (self.p_mid + self.R)

        # 3. 更新估计值
        self.x_now = self.x_mid + self.kg * (measurement - self.x_mid)

        # 4. 更新协方差
        self.p_now = (1 - self.kg) * self.p_mid

        # 5. 保存当前状态供下次使用
        self.p_last = self.p_now
        self.x_last = self.x_now

        return self.x_now

    def reset(self):
        """重置滤波器状态"""
        self.x_last = 0.0
        self.p_last = 1.0
        self.initialized = False


class MultiKalmanFilter:
    """
    多通道卡尔曼滤波器
    为多个标签和多个锚点维护独立的滤波器
    """

    def __init__(self, max_tags: int = 64, max_anchors: int = 4,
                 process_noise: float = 0.018, measurement_noise: float = 0.542):
        """
        初始化多通道卡尔曼滤波器

        Args:
            max_tags: 最大标签数量
            max_anchors: 最大锚点数量
            process_noise: 过程噪声协方差
            measurement_noise: 测量噪声协方差
        """
        self.max_tags = max_tags
        self.max_anchors = max_anchors
        self.Q = process_noise
        self.R = measurement_noise

        # 为每个标签的每个锚点创建独立的滤波器
        # filters[tag_id][anchor_id] = KalmanFilter
        self.filters: Dict[int, Dict[int, KalmanFilter]] = {}

    def get_filter(self, tag_id: int, anchor_id: int) -> KalmanFilter:
        """
        获取指定标签和锚点的滤波器，如果不存在则创建

        Args:
            tag_id: 标签ID
            anchor_id: 锚点ID

        Returns:
            对应的卡尔曼滤波器
        """
        if tag_id not in self.filters:
            self.filters[tag_id] = {}

        if anchor_id not in self.filters[tag_id]:
            self.filters[tag_id][anchor_id] = KalmanFilter(self.Q, self.R)

        return self.filters[tag_id][anchor_id]

    def filter_range(self, tag_id: int, anchor_id: int, measurement: float) -> float:
        """
        对测距值进行滤波

        Args:
            tag_id: 标签ID
            anchor_id: 锚点ID
            measurement: 测量的距离值 (mm)

        Returns:
            滤波后的距离值 (mm)
        """
        kf = self.get_filter(tag_id, anchor_id)
        return kf.update(measurement)

    def filter_ranges(self, tag_id: int, ranges: Dict[int, float]) -> Dict[int, float]:
        """
        对多个测距值进行滤波

        Args:
            tag_id: 标签ID
            ranges: 字典 {锚点ID: 测距值}

        Returns:
            滤波后的字典 {锚点ID: 滤波后的测距值}
        """
        filtered = {}
        for anchor_id, measurement in ranges.items():
            filtered[anchor_id] = self.filter_range(tag_id, anchor_id, measurement)

        return filtered

    def reset_tag(self, tag_id: int):
        """重置指定标签的所有滤波器"""
        if tag_id in self.filters:
            for kf in self.filters[tag_id].values():
                kf.reset()

    def reset_all(self):
        """重置所有滤波器"""
        for tag_filters in self.filters.values():
            for kf in tag_filters.values():
                kf.reset()


if __name__ == "__main__":
    # 测试代码
    print("=== 卡尔曼滤波器测试 ===\n")

    # 测试单通道滤波器
    print("1. 单通道卡尔曼滤波器测试")
    kf = KalmanFilter()

    # 模拟带噪声的测距数据 (真实值约为 1000mm)
    measurements = [1000, 1020, 980, 1010, 990, 1005, 995, 1015, 985, 1000]

    print("测量值 -> 滤波值")
    for m in measurements:
        filtered = kf.update(m)
        print(f"{m:6.1f} -> {filtered:6.2f}")

    print("\n2. 多通道卡尔曼滤波器测试")
    mkf = MultiKalmanFilter()

    # 模拟标签0到4个锚点的测距
    tag_id = 0
    test_ranges = {
        0: 1000.0,
        1: 1500.0,
        2: 2000.0,
        3: 2500.0
    }

    print(f"\n标签 {tag_id} 的测距数据:")
    for i in range(3):
        # 添加随机噪声
        noisy_ranges = {aid: r + np.random.normal(0, 20) for aid, r in test_ranges.items()}
        filtered_ranges = mkf.filter_ranges(tag_id, noisy_ranges)

        print(f"\n第 {i+1} 次测量:")
        for aid in range(4):
            print(f"  锚点{aid}: {noisy_ranges[aid]:7.2f} mm -> {filtered_ranges[aid]:7.2f} mm")
