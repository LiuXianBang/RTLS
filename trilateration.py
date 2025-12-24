"""
RTLS 三边定位算法模块
使用球面交点算法计算标签位置
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass


@dataclass
class Point3D:
    """三维坐标点"""
    x: float
    y: float
    z: float

    def to_array(self) -> np.ndarray:
        """转换为numpy数组"""
        return np.array([self.x, self.y, self.z])

    def distance_to(self, other: 'Point3D') -> float:
        """计算到另一点的距离"""
        return np.sqrt((self.x - other.x)**2 +
                      (self.y - other.y)**2 +
                      (self.z - other.z)**2)


@dataclass
class Anchor:
    """锚点信息"""
    id: int
    position: Point3D
    range_correction: Dict[int, float] = None  # 标签测距校正值 (cm)

    def __post_init__(self):
        if self.range_correction is None:
            self.range_correction = {}


class TrilaterationResult:
    """定位结果"""
    SUCCESS = 0
    TRIL_3SPHERES = 1
    TRIL_4SPHERES = 2
    ERROR = -1


class Trilateration:
    """三边定位算法"""

    def __init__(self):
        self.anchors: Dict[int, Anchor] = {}

    def add_anchor(self, anchor_id: int, x: float, y: float, z: float = 0.0):
        """
        添加锚点

        Args:
            anchor_id: 锚点ID
            x, y, z: 锚点坐标
        """
        self.anchors[anchor_id] = Anchor(
            id=anchor_id,
            position=Point3D(x, y, z)
        )

    def set_anchor_correction(self, anchor_id: int, tag_id: int, correction_cm: float):
        """
        设置锚点对特定标签的测距校正值

        Args:
            anchor_id: 锚点ID
            tag_id: 标签ID
            correction_cm: 校正值 (cm)
        """
        if anchor_id in self.anchors:
            self.anchors[anchor_id].range_correction[tag_id] = correction_cm

    def calculate_position(self, ranges: Dict[int, float],
                          tag_id: int = 0) -> Tuple[Optional[Point3D], int]:
        """
        计算标签位置

        Args:
            ranges: 字典 {锚点ID: 测距值(mm)}
            tag_id: 标签ID (用于应用校正值)

        Returns:
            (位置, 状态码)
        """
        # 应用测距校正
        corrected_ranges = {}
        for anchor_id, range_mm in ranges.items():
            if anchor_id in self.anchors:
                correction = self.anchors[anchor_id].range_correction.get(tag_id, 0.0)
                corrected_ranges[anchor_id] = range_mm + (correction * 10)  # cm转mm

        # 至少需要3个锚点
        if len(corrected_ranges) < 3:
            return None, TrilaterationResult.ERROR

        # 准备锚点坐标和距离
        anchor_positions = []
        distances = []

        for anchor_id in sorted(corrected_ranges.keys())[:4]:  # 最多使用4个锚点
            if anchor_id in self.anchors:
                anchor_positions.append(self.anchors[anchor_id].position.to_array())
                distances.append(corrected_ranges[anchor_id] / 1000.0)  # mm转m

        # 调用定位算法
        if len(anchor_positions) == 3:
            position = self._trilaterate_3d(anchor_positions, distances)
            result_code = TrilaterationResult.TRIL_3SPHERES if position is not None else TrilaterationResult.ERROR
        elif len(anchor_positions) >= 4:
            position = self._trilaterate_4d(anchor_positions, distances)
            result_code = TrilaterationResult.TRIL_4SPHERES if position is not None else TrilaterationResult.ERROR
        else:
            return None, TrilaterationResult.ERROR

        if position is not None:
            return Point3D(position[0], position[1], position[2]), result_code
        else:
            return None, TrilaterationResult.ERROR

    def _trilaterate_3d(self, anchors: List[np.ndarray],
                        distances: List[float]) -> Optional[np.ndarray]:
        """
        三锚点定位算法

        Args:
            anchors: 锚点坐标列表 [[x0,y0,z0], [x1,y1,z1], [x2,y2,z2]]
            distances: 距离列表 [d0, d1, d2]

        Returns:
            标签位置 [x, y, z] 或 None
        """
        try:
            P1, P2, P3 = anchors[0], anchors[1], anchors[2]
            r1, r2, r3 = distances[0], distances[1], distances[2]

            # 建立坐标系：P1为原点，P2在x轴上
            ex = (P2 - P1) / np.linalg.norm(P2 - P1)

            # 计算P3在ex方向的投影
            i = np.dot(ex, P3 - P1)

            # 计算y轴方向
            ey = (P3 - P1 - i * ex)
            ey_norm = np.linalg.norm(ey)
            if ey_norm < 1e-6:
                return None
            ey = ey / ey_norm

            # 计算z轴方向
            ez = np.cross(ex, ey)

            # P2在新坐标系中的x坐标
            d = np.linalg.norm(P2 - P1)

            # P3在新坐标系中的y坐标
            j = np.dot(ey, P3 - P1)

            # 求解标签在新坐标系中的坐标
            x = (r1**2 - r2**2 + d**2) / (2 * d)
            y = (r1**2 - r3**2 + i**2 + j**2) / (2 * j) - (i / j) * x

            z_squared = r1**2 - x**2 - y**2
            if z_squared < 0:
                z = 0  # 二维定位
            else:
                z = np.sqrt(z_squared)

            # 转换回原坐标系
            position = P1 + x * ex + y * ey + z * ez

            return position

        except Exception as e:
            print(f"三边定位计算错误: {e}")
            return None

    def _trilaterate_4d(self, anchors: List[np.ndarray],
                        distances: List[float]) -> Optional[np.ndarray]:
        """
        四锚点定位算法（非线性最小二乘法）

        Args:
            anchors: 锚点坐标列表
            distances: 距离列表

        Returns:
            标签位置 [x, y, z] 或 None
        """
        try:
            from scipy.optimize import least_squares

            # 定义残差函数
            def residuals(pos):
                return [np.linalg.norm(pos - anchor) - dist
                        for anchor, dist in zip(anchors, distances)]

            # 使用三锚点结果作为初始猜测
            initial_guess = self._trilaterate_3d(anchors[:3], distances[:3])
            if initial_guess is None:
                # 如果三锚点失败，使用锚点中心作为初始猜测
                initial_guess = np.mean(anchors, axis=0)

            # 非线性最小二乘优化
            result = least_squares(residuals, initial_guess, method='lm')

            if result.success:
                return result.x
            else:
                return None

        except Exception as e:
            print(f"四边定位计算错误: {e}")
            return None


if __name__ == "__main__":
    # 测试代码
    print("=== 三边定位算法测试 ===\n")

    # 创建定位系统
    tril = Trilateration()

    # 添加4个锚点（矩形布局）
    tril.add_anchor(0, 0.0, 0.0, 2.0)
    tril.add_anchor(1, 5.0, 0.0, 2.0)
    tril.add_anchor(2, 5.0, 4.0, 2.0)
    tril.add_anchor(3, 0.0, 4.0, 1.0)

    print("锚点配置:")
    for aid, anchor in tril.anchors.items():
        pos = anchor.position
        print(f"  锚点{aid}: ({pos.x:.1f}, {pos.y:.1f}, {pos.z:.1f})")

    # 模拟标签位置
    true_position = Point3D(2.5, 2.0, 2.0)
    print(f"\n真实标签位置: ({true_position.x:.1f}, {true_position.y:.1f}, {true_position.z:.1f})")

    # 计算理论距离
    ranges = {}
    for aid, anchor in tril.anchors.items():
        distance = true_position.distance_to(anchor.position) * 1000  # 转换为mm
        ranges[aid] = distance

    print("\n理论测距值:")
    for aid, dist in ranges.items():
        print(f"  到锚点{aid}: {dist:.1f} mm ({dist/1000:.3f} m)")

    # 测试三锚点定位
    print("\n--- 三锚点定位测试 ---")
    ranges_3 = {0: ranges[0], 1: ranges[1], 2: ranges[2]}
    position, result = tril.calculate_position(ranges_3)

    if position:
        print(f"✓ 定位成功")
        print(f"  计算位置: ({position.x:.3f}, {position.y:.3f}, {position.z:.3f})")
        error = true_position.distance_to(position)
        print(f"  定位误差: {error:.3f} m")
    else:
        print("✗ 定位失败")

    # 测试四锚点定位
    print("\n--- 四锚点定位测试 ---")
    position, result = tril.calculate_position(ranges)

    if position:
        print(f"✓ 定位成功")
        print(f"  计算位置: ({position.x:.3f}, {position.y:.3f}, {position.z:.3f})")
        error = true_position.distance_to(position)
        print(f"  定位误差: {error:.3f} m")
    else:
        print("✗ 定位失败")
