"""
RTLS Serial Data Reader Module
Responsible for serial device discovery, connection and data reading
"""

import serial
import serial.tools.list_ports
import threading
import time
from typing import List, Optional, Callable
from dataclasses import dataclass


# ==================== Data Structure Definitions ====================

@dataclass
class SerialDeviceInfo:
    """Serial Device Information"""
    port: str
    description: str
    vid: int
    pid: int


# ==================== Serial Reader Class ====================

class SerialReader:
    """Serial Data Reader - Responsible for device discovery, connection and data reading"""

    # Serial port configuration parameters
    BAUDRATE = 460800
    BYTESIZE = serial.EIGHTBITS
    PARITY = serial.PARITY_NONE
    STOPBITS = serial.STOPBITS_ONE
    TIMEOUT = 1.0

    # Report length definitions
    INST_REPORT_LEN = 65
    INST_REPORT_LEN_HEADER = 20

    def __init__(self):
        # Serial port related
        self.serial_port: Optional[serial.Serial] = None
        self.is_connected = False
        self.connection_version = ""
        self.connection_config = ""

        # Thread control
        self._read_thread: Optional[threading.Thread] = None
        self._stop_reading = threading.Event()

        # Data buffer - for handling fragmented received data
        self._data_buffer = bytearray()

        # Callback functions
        self.on_data_received: Optional[Callable[[bytes], None]] = None
        self.on_version_received: Optional[Callable[[bytearray], None]] = None
        self.on_report_received: Optional[Callable[[bytes], None]] = None
        self.on_connected: Optional[Callable[[str, str], None]] = None
        self.on_error: Optional[Callable[[str], None]] = None

    # ==================== 设备发现与连接 ====================

    def find_devices(self) -> List[SerialDeviceInfo]:
        """
        自动扫描并查找所有可用的 RTLS 设备

        Returns:
            符合条件的串口设备列表
        """
        devices = []
        print("正在扫描串口设备...")

        for port in serial.tools.list_ports.comports():
            print(f"发现设备: {port.device} - {port.description} "
                  f"(VID: {port.vid}, PID: {port.pid})")

            # 根据设备描述筛选目标设备
            if "USB Serial" in port.description:
                device_info = SerialDeviceInfo(
                    port=port.device,
                    description=port.description,
                    vid=port.vid if port.vid else 0,
                    pid=port.pid if port.pid else 0
                )
                devices.append(device_info)
                print(f"  ✓ 匹配的 RTLS 设备")

        return devices

    def connect(self, port: str) -> bool:
        """
        连接到指定串口设备

        Args:
            port: 串口名称 (如 'COM3' 或 '/dev/ttyUSB0')

        Returns:
            是否成功连接
        """
        try:
            # 关闭已存在的连接
            if self.serial_port and self.serial_port.is_open:
                self.disconnect()

            # 打开串口
            self.serial_port = serial.Serial(
                port=port,
                baudrate=self.BAUDRATE,
                bytesize=self.BYTESIZE,
                parity=self.PARITY,
                stopbits=self.STOPBITS,
                timeout=self.TIMEOUT
            )

            if not self.serial_port.is_open:
                raise Exception("串口打开失败")

            self.is_connected = True
            print(f"串口已打开: {port}")
            print(f"配置: {self.BAUDRATE} bps, 8N1")

            # 清空输入缓冲区
            self.serial_port.reset_input_buffer()

            # 发送初始化命令
            self.serial_port.write(b"deca$q")

            # 启动读取线程
            self._stop_reading.clear()
            self._read_thread = threading.Thread(target=self._read_loop, daemon=True)
            self._read_thread.start()

            return True

        except Exception as e:
            print(f"连接失败: {e}")
            if self.on_error:
                self.on_error(str(e))
            return False

    def auto_connect(self) -> bool:
        """
        自动查找并连接第一个可用的 RTLS 设备

        Returns:
            是否成功连接
        """
        devices = self.find_devices()

        if not devices:
            print("未找到匹配的 RTLS 设备")
            return False

        print(f"\n找到 {len(devices)} 个设备")
        for i, dev in enumerate(devices):
            print(f"  [{i}] {dev.port} - {dev.description}")

        # 连接第一个设备
        print(f"\n尝试连接: {devices[0].port}")
        return self.connect(devices[0].port)

    def disconnect(self):
        """断开串口连接"""
        # 停止读取线程
        if self._read_thread and self._read_thread.is_alive():
            self._stop_reading.set()
            self._read_thread.join(timeout=2.0)

        # 关闭串口
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()
            print("串口已关闭")

        self.is_connected = False
        self.serial_port = None

    # ==================== 数据读取与处理 ====================

    def _read_loop(self):
        """数据读取线程主循环"""
        print("数据读取线程已启动")

        while not self._stop_reading.is_set():
            try:
                if self.serial_port and self.serial_port.is_open:
                    # 检查是否有数据可读
                    if self.serial_port.in_waiting > 0:
                        data = self.serial_port.read(self.serial_port.in_waiting)
                        if data:
                            # 触发原始数据回调
                            if self.on_data_received:
                                self.on_data_received(data)
                            # 处理接收到的数据
                            self._process_received_data(data)
                else:
                    break

                time.sleep(0.001)  # 短暂休眠避免CPU占用过高

            except Exception as e:
                print(f"读取数据错误: {e}")
                if self.on_error:
                    self.on_error(str(e))
                break

        print("数据读取线程已停止")

    def _process_received_data(self, data: bytes):
        """
        处理接收到的原始数据，使用缓冲区处理分片数据

        Args:
            data: 接收到的原始字节数据
        """
        # 将新数据追加到缓冲区
        self._data_buffer.extend(data)

        # 持续处理缓冲区中的数据
        while len(self._data_buffer) > 0:
            # 查找 "nV" (版本信息)
            if len(self._data_buffer) >= 2 and self._data_buffer[:2] == b'nV':
                if len(self._data_buffer) >= self.INST_REPORT_LEN_HEADER:
                    # 提取版本信息数据
                    version_data = bytearray(self._data_buffer[:self.INST_REPORT_LEN_HEADER])

                    # 触发版本信息回调
                    if self.on_version_received:
                        self.on_version_received(version_data)

                    # 移除已处理的数据
                    self._data_buffer = self._data_buffer[self.INST_REPORT_LEN_HEADER:]
                else:
                    # 数据不足，等待更多数据
                    break

            # 查找测距报文 (ma/mc/mr)
            elif len(self._data_buffer) >= 2 and self._data_buffer[:2] in [b'ma', b'mc', b'mr']:
                if len(self._data_buffer) >= self.INST_REPORT_LEN:
                    # 提取完整报文
                    report_data = bytes(self._data_buffer[:self.INST_REPORT_LEN])

                    # 触发报文数据回调
                    if self.on_report_received:
                        self.on_report_received(report_data)

                    # 移除已处理的数据
                    self._data_buffer = self._data_buffer[self.INST_REPORT_LEN:]
                else:
                    # 数据不足，等待更多数据
                    break

            else:
                # 未找到有效报文头，移除第一个字节继续查找
                self._data_buffer = self._data_buffer[1:]

    def __del__(self):
        """析构函数，确保资源释放"""
        self.disconnect()
