"""
RTLS Data Parser Module
Responsible for parsing raw data received from serial port and extracting ranging report information
"""

import re
from typing import Optional, Dict, List
from dataclasses import dataclass
from enum import Enum


# ==================== Data Structure Definitions ====================

class ReportType(Enum):
    """Report Type"""
    TAG_RANGE = 'c'      # Tag to anchor ranging (mc)
    ANCHOR_RANGE = 'a'   # Anchor to anchor ranging (ma)
    UNKNOWN = 'u'


@dataclass
class RangeReport:
    """Range Report Data Structure"""
    report_type: ReportType
    mask: int                    # Mask (indicates which ranges are valid)
    ranges: List[int]            # Range value array (mm)
    line_number: int             # Line number
    sequence: int                # Sequence number
    range_time: int              # Range timestamp
    tag_id: int                  # Tag ID
    anchor_id: int               # Anchor ID


# ==================== Data Parser Class ====================

class RTLSDataParser:
    """RTLS Data Parser - Responsible for parsing ranging reports"""

    # Report length definitions
    INST_REPORT_LEN = 65
    INST_REPORT_LEN_HEADER = 20
    INST_VERSION_LEN = 16
    INST_CONFIG_LEN = 1

    def __init__(self):
        """Initialize parser"""
        # Report parsing regular expression
        # Format: mc 0f 00000663 000005a3 00000512 000004cb 095f c1 00024c24 a0:0
        self.report_pattern = re.compile(
            rb'm([ca])\s+'           # Report type (c=tag, a=anchor)
            rb'([0-9a-fA-F]+)\s+'    # mask
            rb'([0-9a-fA-F]+)\s+'    # range[0]
            rb'([0-9a-fA-F]+)\s+'    # range[1]
            rb'([0-9a-fA-F]+)\s+'    # range[2]
            rb'([0-9a-fA-F]+)\s+'    # range[3]
            rb'([0-9a-fA-F]+)\s+'    # line number
            rb'([0-9a-fA-F]+)\s+'    # sequence
            rb'([0-9a-fA-F]+)\s+'    # range time
            rb'([a-zA-Z])(\d+):(\d+)' # Device type:Tag ID:Anchor ID
        )

    def parse_report(self, data: bytes) -> Optional[RangeReport]:
        """
        Parse ranging report

        Args:
            data: 65-byte report data

        Returns:
            Parsed report object, returns None if parsing fails
        """
        if len(data) < self.INST_REPORT_LEN:
            return None

        try:
            # Parse using regular expression
            match = self.report_pattern.search(data)
            if not match:
                return None

            # Extract each field
            report_type_char = match.group(1).decode('utf-8')
            mask = int(match.group(2), 16)
            range0 = int(match.group(3), 16)
            range1 = int(match.group(4), 16)
            range2 = int(match.group(5), 16)
            range3 = int(match.group(6), 16)
            line_num = int(match.group(7), 16)
            seq = int(match.group(8), 16)
            range_time = int(match.group(9), 16)
            tag_id = int(match.group(11))
            anchor_id = int(match.group(12))

            # Anchor ID only takes lower 2 bits
            anchor_id &= 0x3

            # Determine report type
            if report_type_char == 'c':
                report_type = ReportType.TAG_RANGE
            elif report_type_char == 'a':
                report_type = ReportType.ANCHOR_RANGE
            else:
                report_type = ReportType.UNKNOWN

            # Build report object
            report = RangeReport(
                report_type=report_type,
                mask=mask,
                ranges=[range0, range1, range2, range3],
                line_number=line_num,
                sequence=seq,
                range_time=range_time,
                tag_id=tag_id,
                anchor_id=anchor_id
            )

            return report

        except Exception as e:
            print(f"Failed to parse report: {e}")
            return None

    def parse_version_info(self, data: bytearray) -> tuple[Optional[str], Optional[str]]:
        """
        Parse version information

        Args:
            data: Data buffer containing version information

        Returns:
            (version, config) tuple, returns (None, None) if parsing fails
        """
        if len(data) < self.INST_REPORT_LEN_HEADER:
            return None, None

        try:
            version_start = 1
            version_end = version_start + self.INST_VERSION_LEN
            config_start = version_end
            config_end = config_start + self.INST_CONFIG_LEN

            if config_end <= len(data):
                version = data[version_start:version_end].decode('utf-8', errors='ignore').strip()
                config = data[config_start:config_end].decode('utf-8', errors='ignore').strip()
                return version, config

        except Exception as e:
            print(f"Failed to parse version info: {e}")

        return None, None

    # ==================== Utility Methods ====================

    def get_valid_ranges(self, report: RangeReport) -> Dict[int, int]:
        """
        Get valid range values based on mask

        Args:
            report: Report object

        Returns:
            Dictionary {Anchor ID: Range value(mm)}
        """
        valid_ranges = {}

        for i in range(4):
            # Check if corresponding bit in mask is 1
            if report.mask & (1 << i):
                valid_ranges[i] = report.ranges[i]

        return valid_ranges

    def format_report(self, report: RangeReport) -> str:
        """
        Format report as readable string

        Args:
            report: Report object

        Returns:
            Formatted string
        """
        type_str = "Tag Range" if report.report_type == ReportType.TAG_RANGE else "Anchor Range"
        valid_ranges = self.get_valid_ranges(report)

        lines = [
            f"Report Type: {type_str}",
            f"Tag ID: {report.tag_id}, Anchor ID: {report.anchor_id}",
            f"Sequence: {report.sequence}, Timestamp: {report.range_time}",
            f"Mask: 0x{report.mask:02X}",
            "Range Values:"
        ]

        for anc_id, distance in valid_ranges.items():
            lines.append(f"  Anchor{anc_id}: {distance} mm ({distance/1000:.3f} m)")

        return "\n".join(lines)
