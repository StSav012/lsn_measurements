import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

with patch("nidaqmx.system.system.System.local", return_value=SimpleNamespace(devices=[])):
    from hardware.thyracont_vsm import (
        AccessCode,
        ThyracontProtocolError,
        ThyracontVSM,
        find_vsm_device,
    )


class FakeSerial:
    def __init__(self, response: bytes = b"") -> None:
        self.response: bytearray = bytearray(response)
        self.written: bytearray = bytearray()
        self.closed: bool = False

    def read(self, size: int = 1) -> bytes:
        chunk: bytes = bytes(self.response[:size])
        del self.response[:size]
        return chunk

    def write(self, data: bytes) -> int:
        self.written.extend(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def response_packet(access_code: int, command: str, data: bytes = b"", *, binary: bool = False) -> bytes:
    length: bytes = len(data).to_bytes(2, "big") if binary else f"{len(data):02d}".encode("ascii")
    body: bytes = b"001" + str(access_code).encode("ascii") + command.encode("ascii") + length + data
    return body + bytes((sum(body) % 64 + 64,)) + b"\r"


class ThyracontVSMTest(unittest.TestCase):
    def test_find_vsm_device_returns_identification_and_successful_baudrate(self) -> None:
        other_gauge: Mock = Mock()
        other_gauge.read.return_value = "VSR53D"
        found_gauge: Mock = Mock()
        found_gauge.read.return_value = "VSM77D"
        gauge_factory: Mock = Mock(side_effect=[other_gauge, found_gauge])

        device = find_vsm_device(["COM1"], 2, baudrates=(9600, 19200), gauge_factory=gauge_factory)

        assert device is not None
        self.assertEqual(
            (device.port, device.address, device.device_type, device.baudrate), ("COM1", 2, "VSM77D", 19200)
        )
        self.assertEqual(
            gauge_factory.call_args_list,
            [
                call(port="COM1", address=2, baudrate=9600, timeout=0.1),
                call(port="COM1", address=2, baudrate=19200, timeout=0.1),
            ],
        )
        other_gauge.close.assert_called_once_with()
        found_gauge.close.assert_called_once_with()

    def test_find_vsm_device_returns_none_when_no_td_response_is_found(self) -> None:
        gauge: Mock = Mock()
        gauge.read.side_effect = TimeoutError

        device = find_vsm_device(["COM1", "COM2"], 1, baudrates=(9600,), gauge_factory=Mock(return_value=gauge))

        self.assertIsNone(device)
        self.assertEqual(gauge.close.call_count, 2)

    def test_build_packet_matches_protocol_checksum_example(self) -> None:
        packet: bytes = ThyracontVSM.build_packet(1, AccessCode.READ, "MV")

        self.assertEqual(packet, b"0010MV00D\r")

    def test_read_decodes_valid_measurement_response(self) -> None:
        connection: FakeSerial = FakeSerial(response_packet(1, "MV", b"973.4"))
        gauge: ThyracontVSM = ThyracontVSM(connection=connection)

        self.assertEqual(gauge.pressure, 973.4)
        self.assertEqual(connection.written, b"0010MV00D\r")

    def test_read_decodes_td_device_identification(self) -> None:
        connection: FakeSerial = FakeSerial(response_packet(1, "TD", b"VSM77D"))
        gauge: ThyracontVSM = ThyracontVSM(connection=connection)

        self.assertEqual(gauge.read("TD"), "VSM77D")
        self.assertEqual(connection.written, ThyracontVSM.build_packet(1, AccessCode.READ, "TD"))

    def test_write_uses_write_access_and_ascii_payload_length(self) -> None:
        connection: FakeSerial = FakeSerial(response_packet(3, "C1"))
        gauge: ThyracontVSM = ThyracontVSM(connection=connection)

        gauge.write("C1", "2.22")

        self.assertEqual(connection.written[:8], b"0012C104")
        self.assertTrue(connection.written.endswith(b"\r"))

    def test_invalid_checksum_is_rejected(self) -> None:
        response: bytearray = bytearray(response_packet(1, "MV", b"973.4"))
        response[-2] ^= 1
        gauge: ThyracontVSM = ThyracontVSM(connection=FakeSerial(bytes(response)))

        with self.assertRaisesRegex(ThyracontProtocolError, "checksum"):
            gauge.read("MV")

    def test_timeout_when_response_is_incomplete(self) -> None:
        gauge: ThyracontVSM = ThyracontVSM(connection=FakeSerial())

        with self.assertRaises(TimeoutError):
            gauge.read("MV")

    def test_vsm_command_access_is_checked_before_sending(self) -> None:
        connection: FakeSerial = FakeSerial()
        gauge: ThyracontVSM = ThyracontVSM(connection=connection)

        with self.assertRaisesRegex(ValueError, "not supported"):
            gauge.write("MV", "1")
        self.assertEqual(connection.written, b"")

    def test_binary_frames_use_binary_length_and_allow_cr_in_data(self) -> None:
        data: bytes = b"a\rb"
        connection: FakeSerial = FakeSerial(response_packet(9, "LR", data, binary=True))
        gauge: ThyracontVSM = ThyracontVSM(connection=connection)

        response = gauge.exchange("LR", AccessCode.BINARY, data, binary=True)

        self.assertEqual(response.data, data)
        self.assertEqual(connection.written[6:8], b"\x00\x03")

    def test_binary_request_parses_ascii_length_on_error_response(self) -> None:
        connection: FakeSerial = FakeSerial(response_packet(7, "LR", b"bad request"))
        gauge: ThyracontVSM = ThyracontVSM(connection=connection)

        with self.assertRaisesRegex(ThyracontProtocolError, "Gauge returned an error"):
            gauge.exchange("LR", AccessCode.BINARY, b"data", binary=True)


if __name__ == "__main__":
    unittest.main()
