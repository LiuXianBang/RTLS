"""
RTLS 核心模块
整合串口通信和数据解析功能，实现自动设备发现和数据包解析
"""

import time
from typing import Optional, Callable, Dict, Any, Tuple

# 导入数据读取模块
from serial_reader import SerialReader, SerialDeviceInfo

# 导入数据解析模块
from data_parser import RTLSDataParser, RangeReport, ReportType

# 导入配置管理模块
from config_manager import ConfigManager

# 导入定位算法模块
from trilateration import Trilateration, Point3D, TrilaterationResult

# 导入滤波器模块
from kalman_filter import MultiKalmanFilter
from moving_average_filter import Position3DFilter


# ==================== RTLS 核心类 ====================

class RTLSCore:
    """RTLS 核心类 - 整合设备发现、连接和数据解析"""

    def __init__(self, config_file: str = "config.json", use_config: bool = True,
                 enable_positioning: bool = False, enable_kalman: bool = False,
                 enable_ma_filter: bool = False):
        """
        初始化 RTLS 核心

        Args:
            config_file: 配置文件路径
            use_config: 是否使用配置文件
            enable_positioning: 是否启用定位功能
            enable_kalman: 是否启用卡尔曼滤波
            enable_ma_filter: 是否启用移动平均滤波
        """
        # 配置管理器
        self.config: Optional[ConfigManager] = None
        self.use_config = use_config

        if use_config:
            self.config = ConfigManager(config_file, auto_create=True)
            self._init_default_config()

        # 创建串口读取器
        self.reader = SerialReader()

        # 创建数据解析器
        self.parser = RTLSDataParser()

        # 连接状态
        self.is_connected = False
        self.connection_version = ""
        self.connection_config = ""

        # 定位功能
        self.enable_positioning = enable_positioning
        self.trilateration: Optional[Trilateration] = None
        if enable_positioning:
            self.trilateration = Trilateration()

        # 滤波器
        self.enable_kalman = enable_kalman
        self.enable_ma_filter = enable_ma_filter
        self.kalman_filter: Optional[MultiKalmanFilter] = None
        self.position_filters: Dict[int, Position3DFilter] = {}  # 每个标签一个位置滤波器

        if enable_kalman:
            self.kalman_filter = MultiKalmanFilter()

        # 用户回调函数
        self.on_report_parsed: Optional[Callable[[RangeReport], None]] = None
        self.on_position_calculated: Optional[Callable[[int, Point3D, int], None]] = None
        self.on_connected: Optional[Callable[[str, str], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None

        # 设置读取器的回调函数
        self._setup_reader_callbacks()

        # 从配置文件加载串口参数
        if use_config:
            self._load_serial_config()
            self._load_positioning_config()

    def _init_default_config(self):
        """初始化默认配置"""
        if not self.config:
            return

        # 设置默认串口参数
        if not self.config.has('serial'):
            self.config.set('serial.baudrate', 460800, auto_save=False)
            self.config.set('serial.bytesize', 8, auto_save=False)
            self.config.set('serial.parity', 'N', auto_save=False)
            self.config.set('serial.stopbits', 1, auto_save=False)
            self.config.set('serial.timeout', 1.0, auto_save=False)

        # 设置默认设备信息
        if not self.config.has('device'):
            self.config.set('device.last_port', '', auto_save=False)
            self.config.set('device.auto_connect', True, auto_save=False)

        # 保存配置
        self.config.save()

    def _load_serial_config(self):
        """从配置文件加载串口参数"""
        if not self.config:
            return

        # 加载串口参数到 reader
        if self.config.has('serial.baudrate'):
            self.reader.BAUDRATE = self.config.get('serial.baudrate')
        if self.config.has('serial.timeout'):
            self.reader.TIMEOUT = self.config.get('serial.timeout')

    def _load_positioning_config(self):
        """从配置文件加载定位配置"""
        if not self.config or not self.trilateration:
            return

        # 加载锚点配置
        if self.config.has('anchors'):
            anchors = self.config.get('anchors', [])
            for anchor in anchors:
                if 'id' in anchor and 'x' in anchor and 'y' in anchor:
                    z = anchor.get('z', 0.0)
                    self.add_anchor(anchor['id'], anchor['x'], anchor['y'], z)

    def _setup_reader_callbacks(self):
        """设置串口读取器的回调函数"""
        # 当接收到版本信息时
        self.reader.on_version_received = self._on_version_received

        # 当接收到报文数据时
        self.reader.on_report_received = self._on_report_received

        # 错误回调
        self.reader.on_error = self._on_error

    def _on_version_received(self, version_data: bytearray):
        """处理版本信息"""
        version, config = self.parser.parse_version_info(version_data)
        if version and config:
            self.connection_version = version
            self.connection_config = config

            print(f"设备版本: {self.connection_version}")
            print(f"设备配置: {self.connection_config}")

            # 保存设备信息到配置文件
            if self.use_config and self.config:
                self.config.set('device.version', version, auto_save=False)
                self.config.set('device.config', config, auto_save=True)

            if self.on_connected:
                self.on_connected(self.connection_version, self.connection_config)

    def _on_report_received(self, report_data: bytes):
        """处理报文数据"""
        report = self.parser.parse_report(report_data)
        if not report:
            return

        # 调用用户的报文回调
        if self.on_report_parsed:
            self.on_report_parsed(report)

        # 如果启用了定位功能，进行位置计算
        if self.enable_positioning and self.trilateration:
            self._process_positioning(report)

    def _on_error(self, error: str):
        """处理错误"""
        if self.on_error:
            self.on_error(error)

    def _process_positioning(self, report: RangeReport):
        """
        处理定位计算

        Args:
            report: 测距报文
        """
        # 获取有效的测距值
        ranges = self.get_valid_ranges(report)
        if len(ranges) < 3:
            return  # 至少需要3个锚点

        tag_id = report.tag_id

        # 应用卡尔曼滤波
        if self.enable_kalman and self.kalman_filter:
            ranges = self.kalman_filter.filter_ranges(tag_id, ranges)

        # 计算位置
        position, result_code = self.trilateration.calculate_position(ranges, tag_id)

        if position is None:
            return

        # 应用移动平均滤波
        if self.enable_ma_filter:
            if tag_id not in self.position_filters:
                self.position_filters[tag_id] = Position3DFilter(
                    filter_type="me", window_size=5
                )

            fx, fy, fz = self.position_filters[tag_id].update(
                position.x, position.y, position.z
            )
            position = Point3D(fx, fy, fz)

        # 调用位置回调
        if self.on_position_calculated:
            self.on_position_calculated(tag_id, position, result_code)

    # ==================== 设备发现与连接 ====================

    def find_devices(self):
        """
        自动扫描并查找所有可用的 RTLS 设备

        Returns:
            符合条件的串口设备列表
        """
        return self.reader.find_devices()

    def connect(self, port: str) -> bool:
        """
        连接到指定串口设备

        Args:
            port: 串口名称 (如 'COM3' 或 '/dev/ttyUSB0')

        Returns:
            是否成功连接
        """
        result = self.reader.connect(port)
        self.is_connected = result

        # 保存最后连接的端口到配置文件
        if result and self.use_config and self.config:
            self.config.set('device.last_port', port, auto_save=True)

        return result

    def auto_connect(self) -> bool:
        """
        自动查找并连接第一个可用的 RTLS 设备

        Returns:
            是否成功连接
        """
        result = self.reader.auto_connect()
        self.is_connected = result
        return result

    def disconnect(self):
        """断开串口连接"""
        self.reader.disconnect()
        self.is_connected = False

    # ==================== 定位功能方法 ====================

    def add_anchor(self, anchor_id: int, x: float, y: float, z: float = 0.0):
        """
        添加锚点

        Args:
            anchor_id: 锚点ID
            x, y, z: 锚点坐标 (米)
        """
        if self.trilateration:
            self.trilateration.add_anchor(anchor_id, x, y, z)

    def set_anchor_correction(self, anchor_id: int, tag_id: int, correction_cm: float):
        """
        设置锚点对特定标签的测距校正值

        Args:
            anchor_id: 锚点ID
            tag_id: 标签ID
            correction_cm: 校正值 (cm)
        """
        if self.trilateration:
            self.trilateration.set_anchor_correction(anchor_id, tag_id, correction_cm)

    def calculate_position_manual(self, ranges: Dict[int, float],
                                  tag_id: int = 0) -> Tuple[Optional[Point3D], int]:
        """
        手动计算标签位置（不通过报文）

        Args:
            ranges: 字典 {锚点ID: 测距值(mm)}
            tag_id: 标签ID

        Returns:
            (位置, 状态码)
        """
        if not self.trilateration:
            return None, TrilaterationResult.ERROR

        return self.trilateration.calculate_position(ranges, tag_id)

    # ==================== 配置管理方法 ====================

    def get_config(self, key: str, default: Any = None) -> Any:
        """
        获取配置项

        Args:
            key: 配置键，支持嵌套访问（如 'serial.baudrate'）
            default: 默认值

        Returns:
            配置值
        """
        if not self.config:
            return default
        return self.config.get(key, default)

    def set_config(self, key: str, value: Any, auto_save: bool = True) -> None:
        """
        设置配置项

        Args:
            key: 配置键，支持嵌套访问
            value: 配置值
            auto_save: 是否自动保存到文件
        """
        if self.config:
            self.config.set(key, value, auto_save)

    def save_config(self) -> None:
        """保存配置到文件"""
        if self.config:
            self.config.save()

    def reload_config(self) -> None:
        """重新加载配置文件"""
        if self.config:
            self.config.reload()
            self._load_serial_config()

    def get_all_config(self) -> Dict[str, Any]:
        """
        获取所有配置

        Returns:
            完整的配置字典
        """
        if self.config:
            return self.config.get_all()
        return {}

    # ==================== 工具方法 ====================

    def get_valid_ranges(self, report: RangeReport):
        """
        根据掩码获取有效的测距值

        Args:
            report: 报文对象

        Returns:
            字典 {锚点ID: 测距值(mm)}
        """
        return self.parser.get_valid_ranges(report)

    def format_report(self, report: RangeReport) -> str:
        """
        格式化报文为可读字符串

        Args:
            report: 报文对象

        Returns:
            格式化的字符串
        """
        return self.parser.format_report(report)

    def __del__(self):
        """析构函数，确保资源释放"""
        self.disconnect()


# ==================== 测试代码 ====================

def main():
    """主测试函数"""
    print("=== RTLS 核心模块测试 ===\n")

    # 创建核心实例
    rtls = RTLSCore()

    # 统计变量
    report_count = 0
    start_time = None

    # 定义回调函数
    def on_connected(version: str, config: str):
        print(f"\n✓ 设备连接成功!")
        print(f"  版本: {version}")
        print(f"  配置: {config}")
        print("\n开始接收数据...\n")

    def on_report(report: RangeReport):
        nonlocal report_count, start_time

        if start_time is None:
            start_time = time.time()

        report_count += 1

        # 每10个报文打印一次详细信息
        if report_count % 10 == 0:
            print(f"\n--- 报文 #{report_count} ---")
            print(rtls.format_report(report))

            # 计算接收速率
            elapsed = time.time() - start_time
            rate = report_count / elapsed if elapsed > 0 else 0
            print(f"\n统计: 已接收 {report_count} 个报文, 速率: {rate:.1f} 报文/秒")

    def on_error(error: str):
        print(f"\n错误: {error}")

    # 设置回调
    rtls.on_connected = on_connected
    rtls.on_report_parsed = on_report
    rtls.on_error = on_error

    # 自动连接设备
    if rtls.auto_connect():
        print("\n等待数据... (按 Ctrl+C 退出)\n")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\n正在关闭...")
            rtls.disconnect()
            print(f"\n总计接收 {report_count} 个报文")
    else:
        print("\n连接失败，请检查设备连接")


def main_with_positioning():
    """带定位功能的测试函数"""
    print("=== RTLS 定位系统测试 ===\n")

    # 创建核心实例，启用定位和滤波功能
    rtls = RTLSCore(
        enable_positioning=True,
        enable_kalman=True,
        enable_ma_filter=True
    )

    # 配置锚点（示例：矩形布局）
    print("配置锚点...")
    rtls.add_anchor(0, 0.0, 0.0, 0.0)
    rtls.add_anchor(1, 1.5, 0.0, 0.0)
    rtls.add_anchor(2, 1.5, 1.5, 0.0)
    rtls.add_anchor(3, 0.0, 1.5, 0.0)
    print("锚点配置完成\n")

    # 统计变量
    position_count = 0
    report_count = 0

    # 定义回调函数
    def on_connected(version: str, config: str):
        print(f"✓ 设备连接成功!")
        print(f"  版本: {version}")
        print(f"  配置: {config}")
        print("\n开始接收数据并计算位置...\n")

    def on_report(report: RangeReport):
        nonlocal report_count
        report_count += 1

    def on_position(tag_id: int, position: Point3D, result_code: int):
        nonlocal position_count
        position_count += 1

        # 每5个位置打印一次
        if position_count % 1 == 0:
            result_str = "3锚点" if result_code == TrilaterationResult.TRIL_3SPHERES else "4锚点"
            print(f"标签{tag_id}: ({position.x:.3f}, {position.y:.3f}, {position.z:.3f}) m [{result_str}]")

    def on_error(error: str):
        print(f"错误: {error}")

    # 设置回调
    rtls.on_connected = on_connected
    rtls.on_report_parsed = on_report
    rtls.on_position_calculated = on_position
    rtls.on_error = on_error

    # 自动连接设备
    if rtls.auto_connect():
        print("等待数据... (按 Ctrl+C 退出)\n")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\n正在关闭...")
            rtls.disconnect()
            print(f"\n统计:")
            print(f"  接收报文: {report_count}")
            print(f"  计算位置: {position_count}")
    else:
        print("连接失败，请检查设备连接")


if __name__ == "__main__":
    # 运行基础测试
    # main()

    # 运行带定位功能的测试
    main_with_positioning()
