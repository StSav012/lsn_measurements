from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar, Final, Protocol, Self

from serial import Serial

__all__ = [
    "AccessCode",
    "DiscoveredVSM",
    "Packet",
    "ThyracontProtocolError",
    "ThyracontVSM",
    "find_vsm_device",
]

SUPPORTED_BAUDRATES: Final[tuple[int, ...]] = (9600, 14400, 19200, 28800, 38400, 57600, 115200, 230400, 250000)
DEVICE_PROBE_TIMEOUT: Final[float] = 0.1


class AccessCode(IntEnum):
    READ = 0
    READ_RESPONSE = 1
    WRITE = 2
    WRITE_RESPONSE = 3
    FACTORY_DEFAULT = 4
    FACTORY_DEFAULT_RESPONSE = 5
    STREAMING_RESPONSE = 6
    ERROR = 7
    BINARY = 8
    BINARY_RESPONSE = 9


@dataclass(frozen=True)
class Packet:
    address: str
    access_code: int
    command: str
    data: bytes


class SerialConnection(Protocol):
    def read(self, size: int = 1) -> bytes: ...

    def write(self, data: bytes) -> int: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class ThyracontProtocolError(RuntimeError):
    def __init__(self, message: str, packet: Packet | None = None) -> None:
        super().__init__(message)
        self.packet: Final[Packet | None] = packet


@dataclass(frozen=True)
class DiscoveredVSM:
    port: str
    address: int | str
    device_type: str
    baudrate: int


class GaugeReader(Protocol):
    def read(self, command: str) -> str: ...

    def close(self) -> None: ...


class ThyracontVSM:
    """Communicate with a Thyracont VSM over its ASCII-framed serial protocol."""

    VSM_COMMAND_ACCESS: ClassVar[dict[str, frozenset[AccessCode]]] = {
        "MR": frozenset({AccessCode.READ}),
        "MV": frozenset({AccessCode.READ}),
        "M1": frozenset({AccessCode.READ}),
        "M4": frozenset({AccessCode.READ}),
        "R1": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "R2": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "DU": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "DO": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "DD": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "AH": frozenset({AccessCode.WRITE}),
        "AL": frozenset({AccessCode.WRITE}),
        "ST": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "CA": frozenset({AccessCode.READ}),
        "CM": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "CC": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "C1": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "C4": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "OC": frozenset({AccessCode.READ, AccessCode.FACTORY_DEFAULT}),
        "TD": frozenset({AccessCode.READ}),
        "PN": frozenset({AccessCode.READ}),
        "SD": frozenset({AccessCode.READ}),
        "SH": frozenset({AccessCode.READ}),
        "BR": frozenset({AccessCode.WRITE}),
        "RD": frozenset({AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT}),
        "VD": frozenset({AccessCode.READ}),
        "VF": frozenset({AccessCode.READ}),
        "VB": frozenset({AccessCode.READ}),
        "DR": frozenset({AccessCode.WRITE}),
        "OH": frozenset({AccessCode.READ}),
        "PM": frozenset({AccessCode.READ, AccessCode.FACTORY_DEFAULT}),
    }
    _SEND_ACCESS_CODES: ClassVar[frozenset[AccessCode]] = frozenset(
        {AccessCode.READ, AccessCode.WRITE, AccessCode.FACTORY_DEFAULT, AccessCode.BINARY}
    )
    _EXPECTED_RESPONSE: ClassVar[dict[AccessCode, AccessCode]] = {
        AccessCode.READ: AccessCode.READ_RESPONSE,
        AccessCode.WRITE: AccessCode.WRITE_RESPONSE,
        AccessCode.FACTORY_DEFAULT: AccessCode.FACTORY_DEFAULT_RESPONSE,
        AccessCode.BINARY: AccessCode.BINARY_RESPONSE,
    }

    def __init__(
        self,
        port: str | None = None,
        *,
        address: int | str = 1,
        baudrate: int = 9600,
        timeout: float = 1,
        connection: SerialConnection | None = None,
    ) -> None:
        if connection is None:
            if port is None:
                raise ValueError("Specify a serial port or an existing serial connection")
            connection = Serial(port=port, baudrate=baudrate, timeout=timeout)
        self.connection: Final[SerialConnection] = connection
        self.address: Final[str] = self._format_address(address)

    @staticmethod
    def _format_address(address: int | str) -> str:
        if isinstance(address, bool):
            raise TypeError(f"Invalid device address: {address!r}")
        address_text: str = f"{address:03d}" if isinstance(address, int) else address
        if (
            len(address_text) != 3
            or not address_text.isascii()
            or not address_text.isdigit()
            or (not 1 <= int(address_text) <= 16 and int(address_text) != 100)
        ):
            raise ValueError(f"Invalid device address: {address!r}")
        return address_text

    @staticmethod
    def checksum(data: bytes) -> int:
        return sum(data) % 64 + 64

    @classmethod
    def build_packet(
        cls,
        address: int | str,
        access_code: AccessCode,
        command: str,
        data: bytes = b"",
        *,
        binary: bool = False,
    ) -> bytes:
        address_text: str = cls._format_address(address)
        cls._validate_command(command)
        try:
            access_code = AccessCode(access_code)
        except ValueError as error:
            raise ValueError(f"Unknown access code: {access_code!r}") from error
        if access_code not in cls._SEND_ACCESS_CODES:
            raise ValueError(f"Access code {access_code!r} cannot be sent by the master")
        if not isinstance(data, bytes):
            raise TypeError("Packet data must be bytes")
        if binary != (access_code is AccessCode.BINARY):
            raise ValueError("Binary length encoding must be used only with binary access")
        if binary:
            if len(data) > 65535:
                raise ValueError("Binary data cannot exceed 65535 bytes")
            length: bytes = len(data).to_bytes(2, "big")
        else:
            if len(data) > 99:
                raise ValueError("ASCII data cannot exceed 99 bytes")
            length = f"{len(data):02d}".encode("ascii")
            if b"\r" in data:
                raise ValueError("ASCII packet data cannot contain a carriage return")
        body: bytes = (
            address_text.encode("ascii")
            + str(int(access_code)).encode("ascii")
            + command.encode("ascii")
            + length
            + data
        )
        return body + bytes((cls.checksum(body),)) + b"\r"

    @staticmethod
    def _validate_command(command: str) -> None:
        if len(command) != 2 or not command.isascii() or not command.isalnum() or not command.isupper():
            raise ValueError(f"Invalid command: {command!r}")

    def _read_exactly(self, size: int) -> bytes:
        data: bytearray = bytearray()
        while len(data) < size:
            chunk: bytes = self.connection.read(size - len(data))
            if not chunk:
                raise TimeoutError(f"Timed out reading {size} bytes from the Thyracont gauge")
            data.extend(chunk)
        return bytes(data)

    def _read_packet(self) -> Packet:
        prefix: bytes = self._read_exactly(4)
        try:
            access_code: int = int(prefix[3:4])
        except ValueError as error:
            raise ThyracontProtocolError("Response header contains an invalid access code") from error
        header: bytes = prefix + self._read_exactly(4)
        binary: bool = access_code == AccessCode.BINARY_RESPONSE
        if binary:
            data_length: int = int.from_bytes(header[6:8], "big")
        else:
            if not header[6:8].isdigit():
                raise ThyracontProtocolError(f"Invalid ASCII data length: {header[6:8]!r}")
            data_length = int(header[6:8])
        trailer: bytes = self._read_exactly(data_length + 2)
        data: bytes = trailer[:data_length]
        checksum_byte: int = trailer[data_length]
        if trailer[data_length + 1 :] != b"\r":
            raise ThyracontProtocolError("Response is missing its carriage-return terminator")
        if checksum_byte != self.checksum(header + data):
            raise ThyracontProtocolError("Response checksum does not match")
        try:
            address: str = header[:3].decode("ascii")
            command: str = header[4:6].decode("ascii")
        except (UnicodeDecodeError, ValueError) as error:
            raise ThyracontProtocolError("Response header contains invalid ASCII fields") from error
        return Packet(address, access_code, command, data)

    def read_packet(self) -> Packet:
        """Read an unsolicited response, such as a streaming-mode packet."""
        return self._read_packet()

    def exchange(
        self,
        command: str,
        access_code: AccessCode = AccessCode.READ,
        data: str | bytes = b"",
        *,
        binary: bool = False,
    ) -> Packet:
        self._validate_command(command)
        try:
            access_code = AccessCode(access_code)
        except ValueError as error:
            raise ValueError(f"Unknown access code: {access_code!r}") from error
        if access_code not in self._SEND_ACCESS_CODES:
            raise ValueError(f"Access code {access_code!r} cannot be sent by the master")
        if isinstance(data, str):
            try:
                data = data.encode("ascii")
            except UnicodeEncodeError as error:
                raise ValueError("Text data must contain only ASCII characters") from error
        elif not isinstance(data, bytes):
            raise TypeError("Data must be text or bytes")
        packet: bytes = self.build_packet(self.address, access_code, command, data, binary=binary)
        bytes_written: int = self.connection.write(packet)
        if bytes_written != len(packet):
            raise OSError(f"Only {bytes_written} of {len(packet)} packet bytes were written")
        self.connection.flush()
        response: Packet = self._read_packet()
        if response.access_code == AccessCode.ERROR:
            raise ThyracontProtocolError(f"Gauge returned an error for command {command}: {response.data!r}", response)
        expected_access: AccessCode = self._EXPECTED_RESPONSE[access_code]
        if command == "SM" and access_code is AccessCode.WRITE:
            expected_access = AccessCode.STREAMING_RESPONSE
        if response.address != self.address:
            raise ThyracontProtocolError(
                f"Response address {response.address!r} does not match {self.address!r}", response
            )
        if response.command != command:
            raise ThyracontProtocolError(f"Response command {response.command!r} does not match {command!r}", response)
        if response.access_code != expected_access:
            raise ThyracontProtocolError(
                f"Response access code {response.access_code} does not match expected {int(expected_access)}", response
            )
        return response

    def _check_vsm_access(self, command: str, access_code: AccessCode) -> None:
        allowed_access: frozenset[AccessCode] | None = self.VSM_COMMAND_ACCESS.get(command)
        if allowed_access is None:
            raise ValueError(f"Command {command!r} is not listed for the VSM")
        if access_code not in allowed_access:
            raise ValueError(f"Access code {int(access_code)} is not supported for VSM command {command!r}")

    def read(self, command: str) -> str:
        self._check_vsm_access(command, AccessCode.READ)
        try:
            return self.exchange(command).data.decode("ascii")
        except UnicodeDecodeError as error:
            raise ThyracontProtocolError(f"Response data for {command} is not ASCII") from error

    def write(self, command: str, value: str | float) -> Packet:
        self._check_vsm_access(command, AccessCode.WRITE)
        return self.exchange(command, AccessCode.WRITE, str(value))

    def factory_default(self, command: str) -> Packet:
        self._check_vsm_access(command, AccessCode.FACTORY_DEFAULT)
        return self.exchange(command, AccessCode.FACTORY_DEFAULT)

    @property
    def pressure(self) -> float:
        return float(self.read("MV"))

    @property
    def measurement_range(self) -> str:
        return self.read("MR")

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def find_vsm_device(
    ports: Iterable[str],
    address: int | str,
    *,
    baudrates: Iterable[int] = SUPPORTED_BAUDRATES,
    timeout: float = DEVICE_PROBE_TIMEOUT,
    gauge_factory: Callable[..., GaugeReader] | None = None,
) -> DiscoveredVSM | None:
    """Find a VSM by querying its TD identification at each supported baud rate."""
    factory: Callable[..., GaugeReader] = gauge_factory or ThyracontVSM
    for port in ports:
        for baudrate in baudrates:
            try:
                gauge = factory(port=port, address=address, baudrate=baudrate, timeout=timeout)
            except (OSError, RuntimeError, ValueError):
                continue
            try:
                device_type: str = gauge.read("TD").strip()
            except (OSError, RuntimeError, ValueError):
                device_type = ""
            finally:
                with suppress(Exception):
                    gauge.close()
            if "VSM" in device_type.upper():
                return DiscoveredVSM(port=port, address=address, device_type=device_type, baudrate=baudrate)
    return None
