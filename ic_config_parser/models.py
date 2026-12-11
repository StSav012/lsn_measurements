import re
import warnings
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import Field, dataclass, field, fields, is_dataclass
from enum import Enum
from functools import cache
from pathlib import Path
from typing import Literal, get_args, get_origin, get_type_hints

from ic_config_parser.enums import (
    ChannelName,
    ChannelShortName,
    ChannelType,
    DependenceDirection,
    DeviceType,
    InterfaceType,
    Language as LanguageEnum,
    LibraryName,
    PhysicalType,
    PhysicalUnit,
    SourcePanelType as SourcePanelTypeEnum,
    UnitType,
    UserAddButton,
    UserButton,
)

_SECTION_PATTERN = re.compile(r"^\s*\[([^]]+)]\s*(?:\r?\n)?$")
_NUMBERED_SECTION_PATTERN = re.compile(r"^(.*?)(\d+)$")
_NUMBERED_KEY_PATTERN = re.compile(r"^(\d+)(\D.*)$")
_TRAILING_NUMBERED_KEY_PATTERN = re.compile(r"^(.+?)(\d+)$")
_MULTILINE_VALUE_PATTERN = re.compile(r"^(?P<key>.+?)[ _]Line(?P<line>\d{4,})$")
_ASSIGNMENT_PATTERN = re.compile(r"^(?P<prefix>\s*[^=]+?=\s*)(?P<value>.*)$")
_COMMENT_LINE_PATTERN = re.compile(r"^\s*(?:#|;|//)")
_INTEGER_PATTERN = re.compile(r"^[+-]?\d+$")
_FLOAT_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _section_family(name: str) -> tuple[str, int | None]:
    match = _NUMBERED_SECTION_PATTERN.fullmatch(name)
    if match is not None and match.group(1) in NUMBERED_SECTION_NAMES:
        return match.group(1), int(match.group(2))
    return name, None


@cache
def _key_types(section_class: type) -> dict[str, object]:
    hints = get_type_hints(section_class)
    return {
        key: hints[item.name]
        for item in fields(section_class)
        if item.name not in {"number", "numbered_values"}
        for key in (
            item.metadata.get("ini_key", item.name),
            *item.metadata.get("ini_key_aliases", ()),
        )
    }


def _matching_key(mapping: Mapping[str, object], key: str) -> str | None:
    if key in mapping:
        return key
    matches = [candidate for candidate in mapping if candidate.casefold() == key.casefold()]
    return matches[0] if len(matches) == 1 else None


def _numbered_list_key(section_class: type, key: str) -> tuple[str, int, object] | None:
    hints = get_type_hints(section_class)
    for sequence_field in fields(section_class):
        sequence_type = hints[sequence_field.name]
        suffix = sequence_field.metadata.get("ini_key_suffix")
        if (
            sequence_field.name in {"number", "numbered_values"}
            or get_origin(sequence_type) is not list
            or suffix is None
        ):
            continue
        field_key = sequence_field.metadata.get("ini_key", sequence_field.name)
        match = re.fullmatch(rf"{re.escape(field_key)}(\d+){re.escape(suffix)}", key)
        if match is None:
            continue
        index = match.group(1)
        index_width = _sequence_index_width(section_class, field_key)
        if index_width and len(index) != index_width:
            return None
        return field_key, int(index), sequence_type

    match = _TRAILING_NUMBERED_KEY_PATTERN.fullmatch(key)
    if match is None:
        return None
    field_key = match.group(1)
    index = match.group(2)
    sequence_field = _sequence_field(section_class, field_key)
    if sequence_field is None:
        return None
    expected_type = get_type_hints(section_class)[sequence_field.name]
    if get_origin(expected_type) is not list:
        return None
    index_width = _sequence_index_width(section_class, field_key)
    if index_width and len(index) != index_width:
        return None
    return field_key, int(index), expected_type


def _sequence_field(section_class: type, field_key: str) -> Field | None:
    hints = get_type_hints(section_class)
    return next(
        (
            item
            for item in fields(section_class)
            if item.name not in {"number", "numbered_values"}
            and get_origin(hints[item.name]) is list
            and item.metadata.get("ini_key", item.name) == field_key
        ),
        None,
    )


def _sequence_index_start(section_class: type, field_key: str) -> int:
    sequence_field = _sequence_field(section_class, field_key)
    if sequence_field is None:
        return 1
    return sequence_field.metadata.get("ini_index_start", 1)


def _sequence_index_width(section_class: type, field_key: str) -> int:
    sequence_field = _sequence_field(section_class, field_key)
    if sequence_field is None:
        return 0
    return sequence_field.metadata.get("ini_index_width", 0)


def _numbered_item_path(
    section_class: type,
    key: str,
) -> tuple[tuple[tuple[str, int, type], ...], str, object] | None:
    hints = get_type_hints(section_class)
    sequence_fields = sorted(
        (
            item
            for item in fields(section_class)
            if item.name not in {"number", "numbered_values"} and get_origin(hints[item.name]) is list
        ),
        key=lambda item: len(item.metadata.get("ini_key", item.name)),
        reverse=True,
    )
    for sequence_field in sequence_fields:
        field_key = sequence_field.metadata.get("ini_key", sequence_field.name)
        sequence_type = hints[sequence_field.name]
        if get_origin(sequence_type) is not list:
            continue
        item_type = get_args(sequence_type)[0]
        if not isinstance(item_type, type) or not is_dataclass(item_type):
            continue
        if sequence_field.metadata.get("ini_item_key_layout") == "trailing_number":
            item_key_types = _key_types(item_type)
            for item_key in sorted(item_key_types, key=len, reverse=True):
                trailing_match = re.fullmatch(rf"{re.escape(item_key)}(\d+)", key)
                if trailing_match is not None:
                    return (
                        ((field_key, int(trailing_match.group(1)), item_type),),
                        item_key,
                        item_key_types[item_key],
                    )
            continue
        match = re.match(rf"^{re.escape(field_key)}(\d+)(.*)$", key)
        if match is None:
            continue
        number, item_key = match.groups()
        item_key_types = _key_types(item_type)
        if item_key in item_key_types:
            return ((field_key, int(number), item_type),), item_key, item_key_types[item_key]
        nested_path = _numbered_item_path(item_type, item_key)
        if nested_path is not None:
            path, final_key, expected_type = nested_path
            return ((field_key, int(number), item_type), *path), final_key, expected_type
    return None


def _expected_value_type(section_class: type, key: str) -> object | None:
    numbered_key = _NUMBERED_KEY_PATTERN.fullmatch(key)
    numbered_item_path = _numbered_item_path(section_class, key)
    numbered_list_key = _numbered_list_key(section_class, key)
    if numbered_key is not None:
        key_types = _key_types(NumberedValues)
        matching_key = _matching_key(key_types, numbered_key.group(2))
        return key_types.get(matching_key) if matching_key is not None else None
    if numbered_item_path is not None:
        return numbered_item_path[2]
    if numbered_list_key is not None:
        return get_args(numbered_list_key[2])[0]
    key_types = _key_types(section_class)
    matching_key = _matching_key(key_types, key)
    return key_types.get(matching_key) if matching_key is not None else None


def _multiline_value_key(section_class: type, key: str) -> tuple[str, int] | None:
    match = _MULTILINE_VALUE_PATTERN.fullmatch(key)
    if match is None:
        return None
    base_key = match.group("key")
    expected_type = _expected_value_type(section_class, base_key)
    accepted_types = get_args(expected_type) or (expected_type,)
    if str not in accepted_types:
        return None
    return base_key, int(match.group("line"))


def _canonical_item_key(section_class: type, key: str) -> str:
    multiline_value_key = _multiline_value_key(section_class, key)
    if multiline_value_key is not None:
        return _canonical_item_key(section_class, multiline_value_key[0])
    numbered_item_path = _numbered_item_path(section_class, key)
    if numbered_item_path is None:
        return key
    item_path, item_key, _ = numbered_item_path
    item_type = item_path[-1][2]
    item_attribute = _key_fields(item_type)[item_key]
    item_field = next(item for item in fields(item_type) if item.name == item_attribute)
    if len(item_path) == 1:
        sequence_field = _sequence_field(section_class, item_path[0][0])
        if sequence_field is not None and sequence_field.metadata.get("ini_item_key_layout") == "trailing_number":
            return f"{item_field.metadata.get('ini_key', item_field.name)}{item_path[0][1]}"
    prefix = "".join(f"{field_key}{number}" for field_key, number, _ in item_path)
    return f"{prefix}{item_field.metadata.get('ini_key', item_field.name)}"


def _parse_value(section: object, section_name: str, key: str, value: str) -> object:
    expected_type = _expected_value_type(type(section), key)
    if expected_type is None:
        raise MalformedIniError(f"Unsupported key {key!r} in [{section_name}]")

    non_string_value = value.rstrip()
    accepted_types = get_args(expected_type) or (expected_type,)
    accepted_types = tuple(value_type for value_type in accepted_types if value_type is not type(None))
    for value_type in accepted_types:
        if get_origin(value_type) is Literal:
            literal_values = get_args(value_type)
            if all(type(literal_value) is int for literal_value in literal_values) and _INTEGER_PATTERN.fullmatch(
                non_string_value
            ):
                parsed_value = int(non_string_value)
                if parsed_value in literal_values:
                    return parsed_value
            continue
        if isinstance(value_type, type) and issubclass(value_type, Enum):
            try:
                return value_type(non_string_value)
            except ValueError:
                continue
        if value_type is int and _INTEGER_PATTERN.fullmatch(non_string_value):
            return int(non_string_value)
        if value_type is float and _FLOAT_PATTERN.fullmatch(non_string_value):
            return float(non_string_value)
        if value_type is str:
            return value

    expected = " or ".join(
        " or ".join(str(literal_value) for literal_value in get_args(value_type))
        if get_origin(value_type) is Literal
        else value_type.__name__
        for value_type in accepted_types
    )
    raise InvalidValueError(f"Invalid value {value!r} for {section_name}.{key}; expected {expected}")


def _comment_start(value: str) -> int | None:
    quote: str | None = None
    escaped = False
    for index, character in enumerate(value):
        if escaped:
            escaped = False
            continue
        if character == "\\":
            escaped = True
            continue
        if quote is not None:
            if character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
        elif character in {"#", ";"} and (index == 0 or value[index - 1].isspace()):
            return index
    return None


def _line_ending(line: str) -> str:
    if line.endswith("\r\n"):
        return "\r\n"
    if line.endswith(("\n", "\r")):
        return line[-1]
    return ""


def _clean_value(raw_value: str) -> str:
    line = raw_value.rstrip("\r\n")
    comment_index = _comment_start(line)
    if comment_index is not None:
        line = line[:comment_index].rstrip()
    return line.lstrip()


@cache
def _key_fields(section_class: type) -> dict[str, str]:
    return {
        key: item.name
        for item in fields(section_class)
        if item.name not in {"number", "numbered_values"}
        for key in (
            item.metadata.get("ini_key", item.name),
            *item.metadata.get("ini_key_aliases", ()),
        )
    }


def _duplicate_key_identity(section_class: type, key: str) -> str:
    key_fields = _key_fields(section_class)
    matching_key = _matching_key(key_fields, key)
    return key_fields[matching_key] if matching_key is not None else key.casefold()


def _append_numbered_items(
    values: dict[str, object],
    key_prefix: str,
    items: list[object],
    item_type: type,
    index_start: int,
    item_key_layout: str = "prefixed",
) -> None:
    for number, sequence_item in enumerate(items, start=index_start):
        item_prefix = f"{key_prefix}{number}"
        for item in fields(item_type):
            if item.name in {"number", "numbered_values"}:
                continue
            field_key = item.metadata.get("ini_key", item.name)
            field_value = getattr(sequence_item, item.name)
            field_type = _key_types(item_type).get(field_key)
            if get_origin(field_type) is list and is_dataclass(get_args(field_type)[0]):
                _append_numbered_items(
                    values,
                    f"{item_prefix}{field_key}",
                    field_value,
                    get_args(field_type)[0],
                    _sequence_index_start(item_type, field_key),
                    item.metadata.get("ini_item_key_layout", "prefixed"),
                )
            elif field_value is not None:
                key = f"{field_key}{number}" if item_key_layout == "trailing_number" else f"{item_prefix}{field_key}"
                values[key] = field_value


def _section_values(section: object) -> dict[str, object]:
    values: dict[str, object] = {}
    hints = get_type_hints(type(section))
    for item in fields(section):
        if item.name in {"number", "numbered_values"}:
            continue
        key = item.metadata.get("ini_key", item.name)
        value = getattr(section, item.name)
        sequence_type = hints[item.name]
        if get_origin(sequence_type) is list and is_dataclass(get_args(sequence_type)[0]):
            _append_numbered_items(
                values,
                key,
                value,
                get_args(sequence_type)[0],
                _sequence_index_start(type(section), key),
                item.metadata.get("ini_item_key_layout", "prefixed"),
            )
        elif get_origin(sequence_type) is list:
            index_width = _sequence_index_width(type(section), key)
            index_suffix = item.metadata.get("ini_key_suffix", "")
            values.update(
                (
                    f"{key}{number:0{index_width}d}{index_suffix}" if index_width else f"{key}{number}{index_suffix}",
                    sequence_value,
                )
                for number, sequence_value in enumerate(value, start=1)
                if sequence_value is not None
            )
        elif value is not None:
            values[key] = value
    for numbered in getattr(section, "numbered_values", []):
        for key, attribute in _key_fields(NumberedValues).items():
            value = getattr(numbered, attribute)
            if value is not None:
                values[f"{numbered.number}{key}"] = value
    return values


def _assign_value(section: object, section_name: str, key: str, value: object) -> None:
    numbered_key = _NUMBERED_KEY_PATTERN.fullmatch(key)
    numbered_item_path = _numbered_item_path(type(section), key)
    if numbered_key is not None:
        number = int(numbered_key.group(1))
        suffix = numbered_key.group(2)
        key_fields = _key_fields(NumberedValues)
        matching_key = _matching_key(key_fields, suffix)
        attribute = key_fields.get(matching_key) if matching_key is not None else None
        if attribute is None:
            raise MalformedIniError(f"Unsupported key {key!r} in [{section_name}]")
        if hasattr(section, "numbered_values"):
            numbered_values = section.numbered_values
            numbered = next((item for item in numbered_values if item.number == number), None)
            if numbered is None:
                numbered = NumberedValues(number=number)
                numbered_values.append(numbered)
                numbered_values.sort(key=lambda item: item.number)
            setattr(numbered, attribute, value)
        return

    if numbered_item_path is not None:
        item_path, item_key, _ = numbered_item_path
        item = section
        for field_key, number, item_type in item_path:
            sequence_field = _sequence_field(type(item), field_key)
            index_start = _sequence_index_start(type(item), field_key)
            if number < index_start:
                raise SequenceGapError(f"key sequence {section_name}.{field_key}: invalid indices ({number},)")
            if sequence_field is None:
                raise MalformedIniError(f"Unsupported sequence {field_key!r} in [{section_name}]")
            items = getattr(item, sequence_field.name)
            item_index = number - index_start
            items.extend(item_type() for _ in range(item_index + 1 - len(items)))
            item = items[item_index]
        item_key_fields = _key_fields(type(item))
        matching_key = _matching_key(item_key_fields, item_key)
        if matching_key is None:
            raise MalformedIniError(f"Unsupported key {key!r} in [{section_name}]")
        item_attribute = item_key_fields[matching_key]
        setattr(item, item_attribute, value)
        return

    numbered_list_key = _numbered_list_key(type(section), key)
    if numbered_list_key is not None:
        field_key, number, _ = numbered_list_key
        if number < 1:
            raise SequenceGapError(f"key sequence {section_name}.{field_key}: invalid indices ({number},)")
        key_fields = _key_fields(type(section))
        matching_key = _matching_key(key_fields, field_key)
        if matching_key is None:
            raise MalformedIniError(f"Unsupported key {key!r} in [{section_name}]")
        attribute = key_fields[matching_key]
        values = getattr(section, attribute)
        values.extend([None] * (number - len(values)))
        values[number - 1] = value
        return

    key_fields = _key_fields(type(section))
    matching_key = _matching_key(key_fields, key)
    attribute = key_fields.get(matching_key) if matching_key is not None else None
    if attribute is None:
        raise MalformedIniError(f"Unsupported key {key!r} in [{section_name}]")
    setattr(section, attribute, value)


def _decode_ini(data: bytes) -> tuple[str, str]:
    """Decode bytes to a string, accepting UTF-8 and Windows-1251 fixtures."""
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("cp1251"), "cp1251"


def _string_value(value: object) -> str:
    # noinspection string-conversion-without-dunder-method
    return str(value)


def _serialized_value_lines(key: str, value: object, line_ending: str = "\n") -> list[str]:
    if isinstance(value, str) and len(value) > 80:
        return [
            f"{key} Line{line_number:04d} = {value[start : start + 80]}{line_ending}"
            for line_number, start in enumerate(range(0, len(value), 80), start=1)
        ]
    return [f"{key} = {_string_value(value)}{line_ending}"]


def _replace_assignment_value(line: str, value: str) -> str:
    ending = _line_ending(line)
    content = line[: -len(ending)] if ending else line
    match = _ASSIGNMENT_PATTERN.match(content)
    if match is None:
        return line
    raw_value = match.group("value")
    comment_index = _comment_start(raw_value)
    if comment_index is not None:
        raw_value = raw_value[:comment_index]
    trailing_whitespace = raw_value[len(raw_value.rstrip()) :]
    return f"{match.group('prefix')}{value}{trailing_whitespace}{ending}"


def _trim_trailing_whitespace(line: str) -> str:
    ending = _line_ending(line)
    content = line[: -len(ending)] if ending else line
    return f"{content.rstrip()}{ending}"


class MalformedIniError(ValueError):
    """Base exception for malformed Irtecon INI files."""


class DuplicateSectionError(MalformedIniError):
    """Raised when a section name occurs more than once in a file."""


class DuplicateKeyError(MalformedIniError):
    """Raised when a key occurs more than once within a section."""


class SequenceGapError(MalformedIniError):
    """Raised when a numbered section or key sequence is not continuous."""


class InvalidValueError(MalformedIniError):
    """Raised when a value does not match its declared dataclass field type."""


@dataclass(slots=True)
class NumberedValues:
    number: int
    Delay: float | None = None
    GetChannel: int | None = None
    GetChannelValue: float | None = None
    HowGo: int | None = None
    Max: float | None = None
    Min: float | None = None
    Points: int | None = None
    SetChannel: int | None = None
    SetChannelPoints: int | None = None
    SetChannelValue: float | None = None
    SetChannelValueMax: float | None = None
    SetChannelValueMin: float | None = None
    SetRelPoints: int | None = None
    Source: int | None = None
    StopChannel: int | None = None
    StopChannelHow: int | None = None
    StopChannelMax: int | None = None
    StopChannelMin: int | None = None
    StopChannelSteps: int | None = None
    TypeOfOptimization: int | None = None
    UseDelay: int | None = None
    UseList: int | None = None
    UseZero: int | None = None
    Way: int | None = None


@dataclass(slots=True)
class AddChannelLoad:
    Load_G_DIFF: int | None = None
    Load_G_MANUAL: int | None = None
    Load_S_MANUAL: int | None = None
    Load_S_STATE: int | None = None
    Load_S_TABLE: int | None = None


@dataclass(slots=True)
class AdvanceOffsetItem:
    ChannelCurrent: int | None = None
    ChannelVoltage: int | None = None
    Name: str | None = None
    Scan: int | None = None
    ScanPoints: int | None = None
    ScanRange: float | None = None


@dataclass(slots=True)
class AdvanceOffsets:
    Item: list[AdvanceOffsetItem] = field(default_factory=list)


@dataclass(slots=True)
class ChannelItem:
    Name: str | None = None
    Value: int | None = None


@dataclass(slots=True)
class VirtualSourceItem:
    Channel: int | None = field(default=None, metadata={"ini_key": ""})
    Max: float | None = None
    Min: float | None = None


@dataclass(slots=True)
class InternalParameterItem:
    Data: int | float | str | None = None
    Name: str | None = None
    Type: int | None = None
    Use: int | None = None


@dataclass(slots=True)
class MonitorItem:
    Name: int | None = None
    Scale: int | float | None = None


@dataclass(slots=True)
class RangeIVItem:
    Name: str | None = None
    Scale: float | None = None


@dataclass(slots=True)
class RangeItem:
    Filter: float | None = None
    Gain: float | None = None
    MeasRes: float | None = None
    Name: str | None = None
    Scale: float | None = None


@dataclass(slots=True)
class IntChannelItem:
    Channel: int | None = field(default=None, metadata={"ini_key": ""})
    Filter: int | None = None
    HardMax: int | float | None = None
    HardMin: int | float | None = None


@dataclass(slots=True)
class DioPortLine:
    Direction: int | None = None


@dataclass(slots=True)
class DioPort:
    Lines: int | None = None
    Directions: int | None = None
    Handshakings: int | None = None
    Line: list[DioPortLine] = field(
        default_factory=list,
        metadata={"ini_index_start": 0, "ini_validate_sequence": False},
    )


DioPortItem = DioPort


@dataclass(slots=True)
class Channel:
    number: int | None = field(default=None, repr=False)
    Adc: int | None = None
    AutoStepCycleMax: int | None = None
    AutoStepCycleMin: int | None = None
    AutoStepPoints: int | None = None
    AutoStepRangeChannel: int | None = None
    AutoStepRangeMax: float | None = None
    Averaging: int | None = None
    Bit: int | None = None
    Byte: int | None = None
    ChannelInternalParameter: int | None = None
    Command: str | None = None
    CommandNpos: int | None = None
    Comment: str | None = None
    Controlled1: int | None = None
    Controlled2: int | None = None
    ControlledBySource: int | None = None
    CycleMax: float | None = None
    CycleMin: float | None = None
    CyclePoints: int | None = None
    CycleStartDelay: float | None = None
    CycleStepType: int | None = None
    CycleUseDelay: int | None = None
    CycleUseZero: int | None = None
    Dac: int | None = None
    DelayMultiplexer: float | None = None
    Dependence: list[DependenceDirection] = field(default_factory=list)
    DependenceType: DependenceDirection | None = None
    Device: int | None = None
    DeviceFormatType: int | None = None
    DeviceInternalDefinition: int | None = None
    DeviceInternalParameter: int | None = None
    DevicePrecision: int | None = None
    DiffAbsMode: int | None = None
    DiffModeY: int | None = None
    DiffScanBy: int | None = None
    DiffScanDeltaProcent: float | None = None
    DiffScanFilterProcent: float | None = None
    DiffXMeasure: int | None = None
    DiffYMeasure: int | None = None
    FastMonitoring: int | None = None
    Filter: float | None = None
    FormatType: int | None = None
    Formula: str | None = None
    Function: str | None = None
    Gain: int | None = None
    HardJump: int | None = None
    HardMax: float | None = None
    HardMaxStep: float | None = None
    HardMin: float | None = None
    HardMinStep: float | None = None
    HowSwitch: int | None = None
    InitData: float | None = None
    IntChannel1: int | None = None
    InternalParameter: list[InternalParameterItem] = field(default_factory=list)
    InternalParametersUse: int | None = None
    Invert: int | None = None
    Item: list[ChannelItem] = field(default_factory=list)
    LV_VI: str | None = None
    LV_VI_Control: str | None = None
    LV_VI_RunAtLoad: int | None = None
    LV_VI_RunForNewData: int | None = None
    LV_VI_WaitAfterRun: int | None = None
    Line: int | None = None
    Load: str | None = None
    MeasureOffset: int | None = None
    Name: ChannelName | str | None = None
    NeedMeasure: list[int] = field(default_factory=list)
    NetAddress: str | None = None
    OutputRange: int | None = None
    PhysType: PhysicalType | None = None
    PhysUnit: PhysicalUnit | str | None = None
    Port: int | None = None
    Precision: int | None = None
    Range: int | None = None
    RemoteRefresh: int | None = None
    Resistor: float | None = None
    RestByChannel: int | None = None
    RestByChannelListLoadFromFile: str | None = None
    RestrictionMax: float | None = None
    RestrictionMin: float | None = None
    Rotation: int | None = None
    ScaleFromChannel: int | None = None
    ScaleMax: float | None = None
    ScaleMaxStep: float | None = None
    ScaleMin: str | None = None
    ScaleMinStep: float | None = None
    ShortName: ChannelShortName | str | None = None
    SisNumber: int | None = None
    SourcePanelPlace: int | None = None
    SourcePanelType: SourcePanelTypeEnum | None = None
    State0Text: str | None = None
    State1Text: str | None = None
    TempGetCurrentCh: int | None = None
    TempGetResistanceCh: int | None = None
    TempGetVoltageCh: int | None = None
    TempMode: int | None = None
    TempRscale: float | None = None
    TempSetCurrentCh: int | None = None
    TempSetMaxCurrent: float | None = None
    TestMonitoring: int | None = None
    TriggerMeasure: int | None = None
    Type: ChannelType | None = None
    TypeAveraging: int | None = None
    TypeScale: int | None = None
    Unit: PhysicalUnit | str | None = None
    Use: int | None = None
    UseDelayMultiplexer: int | None = None
    UseScale: int | None = None
    UseTurnOff: int | None = None
    UserMeasFunction: str | None = None
    VariableStepFormula: str | None = None
    ViewUnitsOnly: int | None = None
    VirtualCycleMax: float | None = None
    VirtualCycleMin: float | None = None
    VirtualPoints: int | None = None
    VirtualSource: list[VirtualSourceItem] = field(default_factory=list)
    WaitBeforeSet: int | None = None


@dataclass(slots=True)
class Comment:
    Line: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Comments:
    pass


@dataclass(slots=True)
class Common:
    BlockRecursion: int | None = None
    CAN_BAUD_RATE: int | None = None
    LocalUsers: str | None = None
    MultiThread: int | None = None
    MuteInterface: int | None = None
    RemoteProgram: str | None = None
    SampleName: str | None = None
    SampleNumber: str | None = None
    TightVNCViewer: str | None = None
    TimerActiveAlways: int | None = None
    UseToolTips: int | None = None
    UserName: str | None = None
    Version: float | None = None


@dataclass(slots=True)
class DatabaseStates:
    FFO_Load_HM: int | None = None
    FFO_Load_SIS: int | None = None
    GraphHM: int | None = None
    GraphJunction: int | None = None
    GraphSIS: int | None = None


@dataclass(slots=True)
class Device:
    number: int | None = field(default=None, repr=False)
    AdcAisence: int | None = None
    AdcMode: int | None = None
    AdcMultyplexer: int | None = None
    AdcRange: int | None = None
    AdcRes: int | None = None
    AdcUniPolarity: int | None = None
    Address: int | None = None
    AdvCardNum: int | None = None
    AutoInstallation: int | None = None
    AutoReset: int | None = None
    Board: int | None = None
    ChannelAnalogOutput: int | None = None
    ChannelDigitalOutput: int | None = None
    ComPort: int | None = None
    Comment: str | None = None
    D_Rate: float | None = None
    DacExtReference: int | None = None
    DacReference: float | None = None
    DacRes: int | None = None
    DacUniPolarity: int | None = None
    DeinitString: str | None = None
    DigitalControlByDevice: int | None = None
    DioModeAll: int | None = None
    DioPort: list[DioPortItem] = field(
        default_factory=list,
        metadata={"ini_index_start": 0},
    )
    FileDescription: str | None = None
    FilePresets: str | None = None
    FileTurnON: str | None = None
    GpibInitString: str | None = None
    Heater: int | None = None
    I_Reset: float | None = None
    InitAddress: str | None = None
    InitAtStart: int | None = None
    InitPreset: int | None = None
    InitString: str | None = None
    Interface: InterfaceType | None = None
    InternalParameter: list[InternalParameterItem] = field(default_factory=list)
    Library: LibraryName | None = None
    LoadToProgramPanel: int | None = None
    Local: int | None = None
    MeasureArray: int | None = None
    MioCard: int | None = None
    MotorChMoveBack: int | None = None
    MotorChMoveForward: int | None = None
    MotorChPower: int | None = None
    MotorDataBackMove: int | None = None
    MotorDataForwardMove: int | None = None
    MotorDataPowerOff: int | None = None
    MotorDataPowerOn: int | None = None
    MotorStartCh1: int | None = None
    MotorStartCon1: int | None = None
    MotorStartHow1: int | None = None
    MotorStopCh1: int | None = None
    MotorStopCon1: float | None = None
    MotorStopHow1: int | None = None
    Name: str | None = None
    NetAddress: str | None = None
    NetPort: int | None = None
    NiDAQCardNum: int | None = None
    P_Gain: float | None = None
    QAdcs: int | None = None
    QDacs: int | None = None
    QDioBytes: int | None = None
    QDioPorts: int | None = None
    QOutputCounters: int | None = None
    Remote: int | None = None
    RemoteEnableLine: int | None = None
    SetCurrent: float | None = None
    SetPoint: float | None = None
    Terminator: int | None = None
    Timeout: float | None = None
    Type: DeviceType | None = None
    UseEOI: int | None = None
    Viewer: str | None = None
    Visible: int | None = None


@dataclass(slots=True)
class Email:
    From: str | None = None
    Server: str | None = None
    Subject: str | None = None
    ToUser: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Event:
    number: int | None = field(default=None, repr=False)
    Active: int | None = None
    Channel: int | None = None
    Min: float | None = None
    Sound: str | None = None
    Text: str | None = None


@dataclass(slots=True)
class INTERFACE_GPIB:
    LogicalGpibNumber: int | None = None
    NeedInstall: Literal[0, 1] | None = None
    RemoteEnableLine: int | None = None


@dataclass(slots=True)
class INTERFACE_CAN:
    NeedInstall: Literal[0, 1] | None = None


@dataclass(slots=True)
class INTERFACE_RS232:
    @dataclass(slots=True)
    class ComItem:
        Bound: int | None = None
        DataBits: int | None = None
        HH: int | None = None
        Parity: int | None = None
        Port: int | None = None
        QueueSize: int | None = None
        SH: int | None = None
        StopBits: int | None = None
        Time: float | None = None

    Com: list[ComItem] = field(default_factory=list)
    NeedInstall: Literal[0, 1] | None = None


@dataclass(slots=True)
class INTERFACE_TCPIP:
    NeedInstall: Literal[0, 1] | None = None


@dataclass(slots=True)
class INTERFACE_VISA:
    pass


@dataclass(slots=True)
class Ic:
    pass


@dataclass(slots=True)
class LabView:
    Dir: str | None = None
    OpenVI: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Macros:
    AddMacro: list[str] = field(default_factory=list)
    LoadToProgramPanel: int | None = None
    NeedInstall: Literal[0, 1] | None = None


@dataclass(slots=True)
class Options:
    AutoSave_Graphs: int | None = None
    AutoSave_Tables: int | None = None
    AutoSave_Time: float | None = None
    Debug: int | None = None
    Delays_CritRecalculationForGet: int | None = None
    Graph_TypeInterpolation: int | None = None
    Info_ChannelControl: int | None = None
    Language: LanguageEnum | None = None
    Measure_FastArray: int | None = None
    Measure_TTLhigh: float | None = None
    Measure_TTLlow: float | None = None
    Sound_FinishProgram: int | None = None
    Sound_StartProgram: int | None = None
    Sound_Use: int | None = None
    Speak_Use: int | None = None
    View_Commands: int | None = None
    View_CycleOutputTime: int | None = None
    View_HideList: int | None = None
    View_Jokes: int | None = None
    View_MeasureList: int | None = None
    View_SourceList: int | None = None


@dataclass(slots=True)
class RunActionsAtStart:
    LoadGraphAndTable: list[str] = field(
        default_factory=list,
        metadata={"ini_key_suffix": "FromFile"},
    )


@dataclass(slots=True)
class RunApplicationItem:
    Command: str | None = field(default=None, metadata={"ini_key": "", "ini_key_aliases": ("Command",)})
    Name: str | None = None
    VI: str | None = None


@dataclass(slots=True)
class RunApplication:
    Run: list[RunApplicationItem] = field(default_factory=list)
    RunLabVIEW: int | None = None
    RunMatlab: int | None = None


@dataclass(slots=True)
class Scripts:
    AddScript: list[str] = field(default_factory=list)
    Definitions: str | None = None
    FloatingStyle: int | None = None
    Group: list[str] = field(default_factory=list)
    Lib: list[str] = field(default_factory=list)
    LoadToProgramPanel: int | None = None


@dataclass(slots=True)
class Servers:
    Control: int | None = None
    Graph: int | None = None
    Measure: int | None = None
    Output: int | None = None


@dataclass(slots=True)
class SetInitinalStateOrder:
    AddChannel: list[int] = field(default_factory=list)


@dataclass(slots=True)
class Speak:
    AbsentJunction: str | None = None
    AbsentJunctionUse: int | None = None
    Attantion: str | None = None
    Attention: str | None = None
    Bye: str | None = None
    ByeUse: int | None = None
    Condition: str | None = None
    CurveEmpty: str | None = None
    Error: str | None = None
    GraphAbsent: str | None = None
    GraphAbsentUse: int | None = None
    GraphEmpty: str | None = None
    GraphEmptyUse: int | None = None
    Language: int | None = None
    MeasureEnd: str | None = None
    MeasureEndUse: int | None = None
    MeasureError: str | None = None
    MeasureReady: str | None = None
    MouseOnControlUse: int | None = None
    NewPoint: str | None = None
    NewPointUse: int | None = None
    NoActiveGraph: str | None = None
    NoActiveGraphUse: int | None = None
    Point: str | None = None
    Question: str | None = None
    ReadError: str | None = None
    Ready: str | None = None
    Sample: str | None = None
    SetInitinal: int | None = None
    SetJunction: str | None = None
    SetJunctionUse: int | None = None
    SetMaximum: int | None = None
    SetMinimum: int | None = None
    SetTest: str | None = None
    SetTestUse: int | None = None
    Sound_Use: int | None = None
    Speak_Use: int | None = None
    StartRunUse: int | None = None
    StopRunUse: int | None = None
    Use: int | None = None
    UserConfirm: str | None = None
    UserConfirmUse: int | None = None
    WelcomeUse: int | None = None
    WriteError: str | None = None


@dataclass(slots=True)
class Unit:
    number: int | None = field(default=None, repr=False)
    Byte: int | None = None
    ChannelGet: int | None = None
    ChannelGetLOVcorr: int | None = None
    ChannelGetLOlock: int | None = None
    ChannelSet: int | None = None
    ChannelSetLOfrequency: int | None = None
    ChannelSetLOpowerPA: int | None = None
    ChannelSetLOpowerPB: int | None = None
    ChannelSetRFfrequency: int | None = None
    ChannelSetRFpower: int | None = None
    CheckType: int | None = None
    CheckValue: float | None = None
    Device: int | None = None
    DeviceCurrentControl: int | None = None
    DevicePowerAmpl: int | None = None
    DevicePowerRF: int | None = None
    DeviceSyntRF: int | None = None
    File: str | None = None
    FilterIn: float | None = None
    FilterOut: float | None = None
    IntChannel: list[IntChannelItem] = field(default_factory=list)
    InternalGainV: float | None = None
    InternalParameter: list[InternalParameterItem] = field(default_factory=list)
    LO_max__Hz: float | None = field(default=None, metadata={"ini_key": "LO_max, Hz"})
    LO_min__Hz: float | None = field(default=None, metadata={"ini_key": "LO_min, Hz"})
    Layout: str | None = None
    LoadToProgramPanel: int | None = None
    MeasRes: float | None = None
    Mode: int | None = None
    MonitorI: list[MonitorItem] = field(default_factory=list)
    MonitorIValue: int | None = field(default=None, metadata={"ini_key": "MonitorI"})
    MonitorIitems: int | None = None
    MonitorV: list[MonitorItem] = field(default_factory=list)
    MonitorVValue: int | None = field(default=None, metadata={"ini_key": "MonitorV"})
    MonitorVitems: int | None = None
    Multi: int | None = None
    Name: str | None = None
    RF_max__Hz: float | None = field(default=None, metadata={"ini_key": "RF_max, Hz"})
    RF_min__Hz: float | None = field(default=None, metadata={"ini_key": "RF_min, Hz"})
    Range: list[RangeItem] = field(default_factory=list)
    RangeDefault: int | None = None
    RangeI: list[RangeIVItem] = field(default_factory=list)
    RangeV: list[RangeIVItem] = field(default_factory=list)
    Saved: int | None = None
    Type: UnitType | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserAction:
    number: int | None = field(default=None, repr=False)
    ActiveGraph1: int | None = None
    Channel1: int | None = None
    DeactiveGraph: str | None = None
    Name: str | None = None
    Value1: float | None = None


@dataclass(slots=True)
class UserButtonItem:
    Channel: int | UserButton | str | None = field(default=None, metadata={"ini_key": ""})
    Label: str | None = None


@dataclass(slots=True)
class UserButtonsPanel:
    AddButton: list[UserAddButton | str] = field(default_factory=list)
    Button: list[UserButtonItem] = field(default_factory=list)
    Left: int | None = None
    Top: int | None = None


@dataclass(slots=True)
class UserChannelList:
    AddChannel: list[int] = field(default_factory=list)


@dataclass(slots=True)
class UserConstantItem:
    ID: str | None = None
    Name: str | None = None
    Value: float | None = None
    Formula: str | None = None


@dataclass(slots=True)
class UserConstants:
    Constant: list[UserConstantItem] = field(
        default_factory=list,
        metadata={"ini_item_key_layout": "trailing_number"},
    )


@dataclass(slots=True)
class UserCycleScheme:
    number: int | None = field(default=None, repr=False)
    numbered_values: list[NumberedValues] = field(default_factory=list)
    ActionBefore: int | None = None
    Name: str | None = None
    Rest1Channel: int | None = None
    Rest1Max: float | None = None
    Set1Channel: int | None = None
    Set1Data: int | None = None
    Set1Recover: int | None = None


@dataclass(slots=True)
class UserFastChannels:
    AddChannel: list[int] = field(default_factory=list)


@dataclass(slots=True)
class UserFastHelp:
    File: str | None = None
    FileUserHelp: str | None = None


@dataclass(slots=True)
class UserFunctionItem:
    Name: str | None = None
    Text: str | None = None
    Comment: str | None = None


@dataclass(slots=True)
class UserFunctions:
    Function: list[UserFunctionItem] = field(
        default_factory=list,
        metadata={"ini_item_key_layout": "trailing_number"},
    )


@dataclass(slots=True)
class UserGraph:
    number: int | None = field(default=None, repr=False)
    AutoCalculate: int | None = None
    Automatic: int | None = None
    AutomaticCycle: int | None = None
    AutomaticDeactivate: int | None = None
    AxisX__max: float | None = field(default=None, metadata={"ini_key": "AxisX ,max"})
    AxisX__min: float | None = field(default=None, metadata={"ini_key": "AxisX ,min"})
    AxisX_Division: int | None = field(default=None, metadata={"ini_key": "AxisX,Division"})
    AxisX_FormatType: int | None = field(default=None, metadata={"ini_key": "AxisX,FormatType"})
    AxisX_Grid: int | None = field(default=None, metadata={"ini_key": "AxisX,Grid"})
    AxisX_channel: int | None = field(default=None, metadata={"ini_key": "AxisX,channel"})
    AxisX_grid: int | None = field(default=None, metadata={"ini_key": "AxisX,grid"})
    AxisX_max: float | None = field(default=None, metadata={"ini_key": "AxisX,max"})
    AxisX_min: float | None = field(default=None, metadata={"ini_key": "AxisX,min"})
    AxisY1_FormatType: int | None = field(default=None, metadata={"ini_key": "AxisY1,FormatType"})
    AxisY1_Grid: int | None = field(default=None, metadata={"ini_key": "AxisY1,Grid"})
    AxisY1_Precision: int | None = field(default=None, metadata={"ini_key": "AxisY1,Precision"})
    AxisY1_channel: int | None = field(default=None, metadata={"ini_key": "AxisY1,channel"})
    AxisY1_grid: int | None = field(default=None, metadata={"ini_key": "AxisY1,grid"})
    AxisY1_max: float | None = field(default=None, metadata={"ini_key": "AxisY1,max"})
    AxisY1_min: float | None = field(default=None, metadata={"ini_key": "AxisY1,min"})
    AxisY2_FormatType: int | None = field(default=None, metadata={"ini_key": "AxisY2,FormatType"})
    AxisY2_Grid: int | None = field(default=None, metadata={"ini_key": "AxisY2,Grid"})
    AxisY2_Precision: int | None = field(default=None, metadata={"ini_key": "AxisY2,Precision"})
    AxisY2_channel: int | None = field(default=None, metadata={"ini_key": "AxisY2,channel"})
    AxisY2_max: float | None = field(default=None, metadata={"ini_key": "AxisY2,max"})
    AxisY2_min: float | None = field(default=None, metadata={"ini_key": "AxisY2,min"})
    AxisZ1_channel: int | None = field(default=None, metadata={"ini_key": "AxisZ1,channel"})
    AxisZ1_max: float | None = field(default=None, metadata={"ini_key": "AxisZ1,max"})
    AxisZ1_min: float | None = field(default=None, metadata={"ini_key": "AxisZ1,min"})
    CursorType: int | None = None
    Height: int | None = None
    Left: int | None = None
    Title: str | None = None
    Top: str | None = None
    UseColorRange: int | None = None
    Visible: int | None = None
    Width: int | None = None


@dataclass(slots=True)
class UserGraphCommon:
    FFO: int | None = None
    SIS: int | None = None


@dataclass(slots=True)
class UserJunctionDefaultParameters:
    DefaultArea: float | None = None
    DefaultAreaType: int | None = None
    DefaultArrayType: int | None = None
    DefaultJunctionType: int | None = None
    DefaultNumberInArray: int | None = None
    WorkVoltage: float | None = None


@dataclass(slots=True)
class UserJunctionFFOCalculation:
    FfoBias: int | None = None
    FfoBiasCl: int | None = None
    FfoClCurrent: int | None = None
    FfoCurrent: int | None = None
    FfoFrequency: int | None = None
    FfoVoltage: int | None = None
    PumpPercent: float | None = None
    VjumpGap: float | None = None
    Vmax: float | None = None


@dataclass(slots=True)
class UserJunctionSINCalculation:
    Coeff_Vmax_Ic: float | None = None
    Coeff_Vmax_Rn: float | None = None
    Coeff_Vmin_Ic: float | None = None
    Coeff_Vmin_R2: float | None = None
    Coeff_Vmin_Rj: float | None = None
    Coeff_Vmin_Rn: float | None = None
    Coeff_Vquantum_Rn: float | None = None
    Coeff_for_DVg: float | None = None
    Coeff_for_Ig: float | None = None
    Coeff_for_dVg: float | None = None
    WorkVoltage: float | None = None


@dataclass(slots=True)
class UserJunctionSISCalculation:
    Coeff_Vmax_Ic: float | None = None
    Coeff_Vmax_Rn: float | None = None
    Coeff_Vmin_Ic: float | None = None
    Coeff_Vmin_R2: float | None = None
    Coeff_Vmin_Rj: float | None = None
    Coeff_Vmin_Rn: float | None = None
    Coeff_for_DVg: float | None = None
    Coeff_for_Ig: float | None = None
    Coeff_for_dVg: float | None = None
    LoadToProgramPanel: int | None = None
    WorkVoltage: float | None = None


@dataclass(slots=True)
class UserJunctionTest:
    AxisX_Grid: int | None = field(default=None, metadata={"ini_key": "AxisX,Grid"})
    AxisX_Precision: int | None = field(default=None, metadata={"ini_key": "AxisX,Precision"})
    AxisX_grid: int | None = field(default=None, metadata={"ini_key": "AxisX,grid"})
    AxisY1_Grid: int | None = field(default=None, metadata={"ini_key": "AxisY1,Grid"})
    AxisY1_Precision: int | None = field(default=None, metadata={"ini_key": "AxisY1,Precision"})
    AxisY1_grid: int | None = field(default=None, metadata={"ini_key": "AxisY1,grid"})
    ChannelCurrent: int | None = None
    ChannelVoltage: int | None = None
    CursorType: int | None = None
    Height: int | None = None
    Left: int | None = None
    Multiplexer: int | None = None
    MultiplexerMode: int | None = None
    MultiplexerUse: int | None = None
    Name: str | None = None
    NumberOfSamples: int | None = None
    SourceScan: int | None = None
    SourceScanStep: int | None = None
    Top: int | None = None
    Unit: int | None = None
    Visible: int | None = None
    Width: int | None = None


@dataclass(slots=True)
class UserLists:
    File: list[str] = field(default_factory=list)
    Name: list[str] = field(default_factory=list)


@dataclass(slots=True)
class UserObjectAlmaCartridgeStepItem:
    Points: int | None = None
    Vmin: float | None = None


@dataclass(slots=True)
class UserObjectAlmaCartridge:
    ChannelGetIF: list[int] = field(default_factory=list)
    ChannelPortIF: int | None = None
    ChannelRefFrequency: int | None = None
    ChannelRefPower: int | None = None
    Channel_GetIF_PM: int | None = None
    Channel_GetIF_SA: int | None = None
    Channel_SetColdHot: int | None = None
    Channel_SetLOfrequency: int | None = None
    Channel_SetPortIF: int | None = None
    Channel_SetRFfrequency: int | None = None
    Channel_SetRFpower: int | None = None
    Channel_SetRefFrequency: int | None = None
    Channel_SetRefPower: int | None = None
    Channel_SetSAorPM: int | None = None
    ChennelSetColdHot: int | None = None
    ChennelSetLOfrequency: int | None = None
    ChennelSetRFfrequency: int | None = None
    ChennelSetRFpower: int | None = None
    HarmonicAdd: int | None = None
    HarmonicMain: int | None = None
    IFfreq_max: float | None = None
    IFfreq_min: float | None = None
    IFpoints: int | None = None
    LO_LoopBW: int | None = None
    LO_SetAbove: int | None = None
    LO_SetTypeNew: int | None = None
    LOfreq_max: float | None = None
    LOfreq_min: float | None = None
    LastDirectory: str | None = None
    LoadToProgramPanel: int | None = None
    MULTI_AMC: int | None = None
    MULTI_REF: int | None = None
    MULTI_TOTAL: int | None = None
    SIS_Current_Magnetic: float | None = None
    SIS_Current_Magnetic_Max: float | None = None
    SIS_Current_Optimum: float | None = None
    SIS_Voltage_Optimum: float | None = None
    SpectrumAnalyzerDevice: int | None = None
    Step: list[UserObjectAlmaCartridgeStepItem] = field(default_factory=list)
    TableLO: str | None = None
    UseLOsystem: int | None = None
    UseRFsystem: int | None = None
    Visible: int | None = None
    YIG_max__Hz: float | None = field(default=None, metadata={"ini_key": "YIG_max, Hz"})
    YIG_min__Hz: float | None = field(default=None, metadata={"ini_key": "YIG_min, Hz"})


@dataclass(slots=True)
class UserObjectAlmaHybrid:
    Channel_Pres: int | None = None
    Channel_TempA: int | None = None
    Channel_TempB: int | None = None
    Device_MC: int | None = None
    Device_Pressure: int | None = None
    Device_Temp: int | None = None
    Device_VNA: int | None = None
    Devive_Compressor: int | None = None
    File_State_Calib_RT: str | None = None
    File_State_Calib_ShortFixture_Cold: str | None = None
    File_State_Calib_ShortFixture_Cold_DFC: str | None = None
    FloatingStyle: int | None = None
    HideMainPanel: int | None = None
    HomeDirectory: str | None = None
    LoadToProgramPanel: int | None = None
    NameBox: str | None = None
    NameHybrid: str | None = None
    PresetFile: str | None = None
    SpanA: float | None = None
    SpanB: float | None = None
    TNVviewer: str | None = None
    TempAlarm: float | None = None
    TempRoom: float | None = None
    TimeAddWarm: float | None = None
    UserCommandFile: str | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserObjectApexReceiver:
    CartridgeA_PosCold: float | None = None
    CartridgeA_PosHot: float | None = None
    CartridgeA_PosSky: float | None = None
    CartridgeB_PosSky: float | None = None
    CartridgeC_PosSky: float | None = None
    CartridgeNumber: int | None = None
    Channel_Motor: int | None = None
    Channel_Pres: int | None = None
    Channel_SetColdHotSky: int | None = None
    Channel_TempA: int | None = None
    Channel_TempB: int | None = None
    Channel_TempC: int | None = None
    Channel_TempD: int | None = None
    Device_GPIO: int | None = None
    Device_M_C: int | None = field(default=None, metadata={"ini_key": "Device_M&C"})
    Device_Mirror: int | None = None
    Device_Pres: int | None = None
    Device_Switch: list[int] = field(default_factory=list)
    Device_Temp: int | None = None
    HomeDirectory: str | None = None
    LoadToProgramPanel: int | None = None
    Name: str | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserObjectFFO:
    LoadToProgramPanel: int | None = None


@dataclass(slots=True)
class UserObjectReceiver:
    AdjustBy: int | None = None
    AdjustScale: float | None = None
    Attenuator: int | None = None
    FfoBias: int | None = None
    FfoBiasCl: int | None = None
    FfoClCurrent: int | None = None
    FfoCurrent: int | None = None
    FfoFrequency: int | None = None
    FfoVoltage: int | None = None
    FiskeVoltageDataError: float | None = None
    FiskeVoltageSearchDelta: float | None = None
    HmBias: int | None = None
    HmBiasCl: int | None = None
    HmClCurrent: int | None = None
    HmCurrent: int | None = None
    HmVoltage: int | None = None
    LoadToProgramPanel: int | None = None
    SisBias: int | None = None
    SisBiasCl: int | None = None
    SisClCurrent: int | None = None
    SisCurrent: int | None = None
    SisNewCl: int | None = None
    SisVoltage: int | None = None
    SynthesizerIF: float | None = None
    YIGfilter: int | None = None


@dataclass(slots=True)
class UserObjectSIS:
    LoadToProgramPanel: int | None = None


@dataclass(slots=True)
class UserObjectsLoadSISItem:
    Current: int | None = field(default=None, metadata={"ini_key": "_Current"})
    Graph: int | None = field(default=None, metadata={"ini_key": "_Graph"})
    Voltage: int | None = field(default=None, metadata={"ini_key": "_Voltage"})
    WorkVoltage: float | None = field(default=None, metadata={"ini_key": "_WorkVoltage"})


@dataclass(slots=True)
class UserObjectsLoad:
    APEX_Load: int | None = None
    BOLOMETER_Load: int | None = None
    CARTRIDGE_Load: int | None = None
    FFO_Graph: int | None = None
    FFO_Load: int | None = None
    HYBRID_Load: int | None = None
    RECEIVER_Load: int | None = None
    SIS: list[UserObjectsLoadSISItem] = field(default_factory=list)
    SIS_Load: int | None = None
    SIS_Number: int | None = None


@dataclass(slots=True)
class UserOptimizationCritAcceptItem:
    Channel: int | None = None
    Max: float | None = None
    Min: float | None = None
    UseMax: int | None = None
    UseMin: int | None = None


@dataclass(slots=True)
class UserOptimization:
    number: int | None = field(default=None, repr=False)
    numbered_values: list[NumberedValues] = field(default_factory=list)
    AutoStop: int | None = None
    AutoStopPoints: int | None = None
    ChannelA: int | None = None
    ChannelB: int | None = None
    CritAccept: list[UserOptimizationCritAcceptItem] = field(default_factory=list)
    CritAcceptAndOr: int | None = None
    CriterionsUse: int | None = None
    DelayA: float | None = None
    DelayB: float | None = None
    DelayEnd: float | None = None
    Name: str | None = None
    RecoverA: int | None = None
    RecoverB: int | None = None
    SetAfterChannel: int | None = None
    SetAfterChannelValue: float | None = None
    SetAfterDelay: float | None = None
    SetBeforeChannel: int | None = None
    SetBeforeChannelValue: float | None = None
    SetBeforeDelay: float | None = None
    Use: int | None = None
    ValueA: float | None = None
    ValueB: float | None = None


@dataclass(slots=True)
class UserPredefinedGraph:
    number: int | None = field(default=None, repr=False)
    AxisAdd_channel: int | None = field(default=None, metadata={"ini_key": "AxisAdd,channel"})
    AxisX_channel: int | None = field(default=None, metadata={"ini_key": "AxisX,channel"})
    AxisY1_channel: int | None = field(default=None, metadata={"ini_key": "AxisY1,channel"})
    AxisY2_channel: int | None = field(default=None, metadata={"ini_key": "AxisY2,channel"})
    AxisZ1_channel: int | None = field(default=None, metadata={"ini_key": "AxisZ1,channel"})
    Name: str | None = None
    Title: str | None = None


@dataclass(slots=True)
class UserPresetChannelItem:
    Channel: int | None = field(default=None, metadata={"ini_key": ""})
    JunctionWorkPoint: float | None = None
    RestMax: float | None = None
    RestMin: float | None = None
    SetMax: float | None = None
    SetMin: float | None = None
    SetPoints: int | None = None


@dataclass(slots=True)
class UserPresetConstantItem:
    Name: str | None = None
    Data: float | None = None


@dataclass(slots=True)
class UserPresetItem:
    Name: str | None = None
    Channel: list[UserPresetChannelItem] = field(default_factory=list)
    Constant: list[UserPresetConstantItem] = field(default_factory=list)
    BwoFile: str | None = None
    RunScriptFile: str | None = None


@dataclass(slots=True)
class UserPresets:
    IndexDefault: int | None = None
    PS: list[UserPresetItem] = field(default_factory=list)
    Run1UserPreset: int | None = None


@dataclass(slots=True)
class UserProcedureAnodizing:
    ButtonName: str | None = None
    Channel_Current: int | None = None
    Channel_Voltage: int | None = None
    CurrentData: float | None = None
    DeltaTime: float | None = None
    FloatingStyle: int | None = None
    HideMainPanel: int | None = None
    LoadToProgramPanel: int | None = None
    MeasTime: float | None = None
    Name: str | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserProcedureBeamPatternScanItem:
    Scan: int | None = field(default=None, metadata={"ini_key": ""})
    Points: int | None = None
    Min: float | None = None
    Max: float | None = None


@dataclass(slots=True)
class UserProcedureBeamPattern:
    Scan: list[UserProcedureBeamPatternScanItem] = field(default_factory=list)
    Visible: int | None = None


@dataclass(slots=True)
class UserProcedureFtsSpeedItem:
    Speed: float | None = field(default=None, metadata={"ini_key": ""})
    Name: int | None = None


@dataclass(slots=True)
class UserProcedureFts:
    AutoDelta: int | None = None
    AutoStop: int | None = None
    ControlDistance: int | None = None
    ControlMode: int | None = None
    ControlSignal: int | None = None
    ControlStart: int | None = None
    Device: int | None = None
    DeviceLockIn: int | None = None
    DeviceMotor: int | None = None
    Distance: int | None = None
    Distance1: int | None = None
    Distance2: int | None = None
    HowControlStart: int | None = None
    Nsteps: int | None = None
    SampleRate: float | None = None
    Signal: int | None = None
    Speed: list[UserProcedureFtsSpeedItem] = field(default_factory=list)
    SpeedValue: int | None = field(default=None, metadata={"ini_key": "Speed"})
    StartData: float | None = None
    Step: int | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserProcedureIcItem:
    AnalysedChannel: int | None = None
    ChannelX: int | None = None
    ChannelY: int | None = None
    ExternalCycle: int | None = None
    InternalScan: int | None = None
    Name: str | None = None


@dataclass(slots=True)
class UserProcedureIc:
    Item: list[UserProcedureIcItem] = field(default_factory=list)


@dataclass(slots=True)
class UserProcedureIcOptimizeItem:
    GetCurrent: int | None = None
    GetMeasure: int | None = None
    GetVoltage: int | None = None
    Name: str | None = None
    ScanCL: int | None = None
    ScanCLmax: float | None = None
    ScanCLmin: float | None = None
    ScanCLpoints: int | None = None
    ScanIVC: int | None = None
    ScanIVCmax: float | None = None
    ScanIVCmin: float | None = None
    ScanIVCpoints: int | None = None


@dataclass(slots=True)
class UserProcedureIcOptimize:
    Item: list[UserProcedureIcOptimizeItem] = field(default_factory=list)


@dataclass(slots=True)
class UserProcedureMonitoring:
    FloatingStyle: int | None = None
    LoadToProgramPanel: int | None = None


@dataclass(slots=True)
class UserProcedureNep:
    ChannelReference: int | None = None
    ChannelSignal: int | None = None
    ConnectToChannel: int | None = None
    Device: int | None = None
    MeasureTime: float | None = None
    SampleRate: int | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserProcedureOscillograph:
    AmplScan: int | None = None
    ChannelScan: int | None = None
    ChannelX: int | None = None
    ChannelY: int | None = None


@dataclass(slots=True)
class UserProcedurePsd:
    AdcSignal: int | None = None
    ChannelSignal: int | None = None
    ConnectToChannel: int | None = None
    Device: int | None = None
    MeasureTime: float | None = None
    SampleRate: int | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserProcedureSoftLockIn:
    AdcReference: int | None = None
    AdcSignal: int | None = None
    ChannelReference: int | None = None
    ChannelSignal: int | None = None
    ConnectToChannel: int | None = None
    Device: int | None = None
    MeasureTime: float | None = None
    SampleRate: int | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserProcedureTc:
    BiasCurrent: int | None = None
    Current: int | None = None
    DeltaResistance: float | None = None
    DeltaTemperatute: float | None = None
    SetCurrent: float | None = None
    Temperature: int | None = None
    UseDeltaResistance: int | None = None
    UseSetCurrent: int | None = None
    Voltage: int | None = None


@dataclass(slots=True)
class UserProcedureTif:
    Bandwidth: float | None = None
    ChannelCurrent: int | None = None
    ChannelIf: int | None = None
    ChannelPowerControl: str | None = None
    ChannelTrx: int | None = None
    ChannelVoltage: int | None = None
    Delay: float | None = None
    Rif: float | None = None


@dataclass(slots=True)
class UserProcedureTimeMeasurements:
    AxisA: int | None = None
    AxisB: int | None = None
    AxisC: int | None = None
    ButtonName: str | None = None
    ChannelY1: int | None = None
    ChannelY2: int | None = None
    CurrentChannel: int | None = None
    CurrentData: float | None = None
    DeltaTime: float | None = None
    Koeff: float | None = None
    MeasPoints: int | None = None
    MeasTime: float | None = None
    Name: str | None = None
    NameKoeff: str | None = None
    NameResult: str | None = None
    RestChannel: int | None = None
    RestDataMax: int | None = None
    RestDataMin: int | None = None
    RestUseMax: int | None = None
    RestUseMin: int | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserProceduresLoad:
    LoadAnodizing: int | None = None
    LoadBeamPattern: int | None = None
    LoadCircuitAnalysis: int | None = None
    LoadFts: int | None = None
    LoadIc: int | None = None
    LoadLW: int | None = None
    LoadNep: int | None = None
    LoadOptimizeIc: int | None = None
    LoadPolarization: int | None = None
    LoadPsd: int | None = None
    LoadResonance: int | None = None
    LoadSoftLockIn: int | None = None
    LoadSpattering: int | None = None
    LoadTc: int | None = None
    LoadTest: int | None = None
    LoadTif: int | None = None
    LoadTimeDomain: int | None = None
    LoadTimeMeasurements: int | None = None
    LoadTrx: int | None = None


@dataclass(slots=True)
class UserSourceList:
    AddSource: list[int] = field(default_factory=list)
    NumberColumns: int | None = None
    NumberRows: int | None = None
    SourcePlace: list[int] = field(default_factory=list)


@dataclass(slots=True)
class UserTable:
    @dataclass(slots=True)
    class ColumnItem:
        Channel: int | None = field(default=None, metadata={"ini_key": ""})
        Format: int | None = None
        Precision: int | None = None

    number: int | None = field(default=None, repr=False)
    Column: list[ColumnItem] = field(default_factory=list)
    Title: str | None = None
    UserInfo: str | None = None
    Visible: int | None = None


@dataclass(slots=True)
class UserTestChannels:
    AddChannel: list[int] = field(default_factory=list)


SECTION_CLASSES: dict[str, type] = {
    "AddChannelLoad": AddChannelLoad,
    "AdvanceOffsets": AdvanceOffsets,
    "Channel": Channel,
    "Comment": Comment,
    "Comments": Comments,
    "Common": Common,
    "DatabaseStates": DatabaseStates,
    "Device": Device,
    "Email": Email,
    "Event": Event,
    "INTERFACE_CAN": INTERFACE_CAN,
    "INTERFACE_GPIB": INTERFACE_GPIB,
    "INTERFACE_RS232": INTERFACE_RS232,
    "INTERFACE_TCPIP": INTERFACE_TCPIP,
    "INTERFACE_VISA": INTERFACE_VISA,
    "Ic": Ic,
    "LabView": LabView,
    "Macros": Macros,
    "Options": Options,
    "RunActionsAtStart": RunActionsAtStart,
    "RunApplication": RunApplication,
    "Scripts": Scripts,
    "Servers": Servers,
    "SetInitinalStateOrder": SetInitinalStateOrder,
    "Speak": Speak,
    "Unit": Unit,
    "UserAction": UserAction,
    "UserButtonsPanel": UserButtonsPanel,
    "UserChannelList": UserChannelList,
    "UserConstants": UserConstants,
    "UserCycleScheme": UserCycleScheme,
    "UserFastChannels": UserFastChannels,
    "UserFastHelp": UserFastHelp,
    "UserFunctions": UserFunctions,
    "UserGraph": UserGraph,
    "UserGraph_Common": UserGraphCommon,
    "UserJunction_DefaultParameters": UserJunctionDefaultParameters,
    "UserJunction_FFO_Calculation": UserJunctionFFOCalculation,
    "UserJunction_SIN_Calculation": UserJunctionSINCalculation,
    "UserJunction_SIS_Calculation": UserJunctionSISCalculation,
    "UserJunction_Test": UserJunctionTest,
    "UserLists": UserLists,
    "UserObject_AlmaCartridge": UserObjectAlmaCartridge,
    "UserObject_AlmaHybrid": UserObjectAlmaHybrid,
    "UserObject_ApexReceiver": UserObjectApexReceiver,
    "UserObject_FFO": UserObjectFFO,
    "UserObject_Receiver": UserObjectReceiver,
    "UserObject_SIS": UserObjectSIS,
    "UserObjectsLoad": UserObjectsLoad,
    "UserOptimization": UserOptimization,
    "UserPredefinedGraph": UserPredefinedGraph,
    "UserPresets": UserPresets,
    "UserProcedure_Anodizing": UserProcedureAnodizing,
    "UserProcedure_BeamPattern": UserProcedureBeamPattern,
    "UserProcedure_Fts": UserProcedureFts,
    "UserProcedure_Ic": UserProcedureIc,
    "UserProcedure_IcOptimize": UserProcedureIcOptimize,
    "UserProcedure_Monitoring": UserProcedureMonitoring,
    "UserProcedure_Nep": UserProcedureNep,
    "UserProcedure_Oscillograph": UserProcedureOscillograph,
    "UserProcedure_Psd": UserProcedurePsd,
    "UserProcedure_SoftLockIn": UserProcedureSoftLockIn,
    "UserProcedure_Tc": UserProcedureTc,
    "UserProcedure_Tif": UserProcedureTif,
    "UserProcedure_TimeMeasurements": UserProcedureTimeMeasurements,
    "UserProceduresLoad": UserProceduresLoad,
    "UserSourceList": UserSourceList,
    "UserTable": UserTable,
    "UserTestChannels": UserTestChannels,
}

NUMBERED_SECTION_NAMES = frozenset(
    [
        "Channel",
        "Device",
        "Event",
        "Unit",
        "UserAction",
        "UserCycleScheme",
        "UserGraph",
        "UserOptimization",
        "UserPredefinedGraph",
        "UserTable",
    ]
)


@dataclass(frozen=True, slots=True)
class SequenceGap:
    section: str
    missing: tuple[int, ...]
    kind: str = "section"
    invalid: tuple[int, ...] = ()


@dataclass
class IrteconConfig:
    AddChannelLoad: AddChannelLoad = field(default_factory=AddChannelLoad)
    AdvanceOffsets: AdvanceOffsets = field(default_factory=AdvanceOffsets)
    Channel: list[Channel] = field(default_factory=list)
    Comment: Comment = field(default_factory=Comment)
    Comments: Comments = field(default_factory=Comments)
    Common: Common = field(default_factory=Common)
    DatabaseStates: DatabaseStates = field(default_factory=DatabaseStates)
    Device: list[Device] = field(default_factory=list)
    Email: Email = field(default_factory=Email)
    Event: list[Event] = field(default_factory=list)
    INTERFACE_CAN: INTERFACE_CAN = field(default_factory=INTERFACE_CAN)
    INTERFACE_GPIB: INTERFACE_GPIB = field(default_factory=INTERFACE_GPIB)
    INTERFACE_RS232: INTERFACE_RS232 = field(default_factory=INTERFACE_RS232)
    INTERFACE_TCPIP: INTERFACE_TCPIP = field(default_factory=INTERFACE_TCPIP)
    INTERFACE_VISA: INTERFACE_VISA = field(default_factory=INTERFACE_VISA)
    Ic: Ic = field(default_factory=Ic)
    LabView: LabView = field(default_factory=LabView)
    Macros: Macros = field(default_factory=Macros)
    Options: Options = field(default_factory=Options)
    RunActionsAtStart: RunActionsAtStart = field(default_factory=RunActionsAtStart)
    RunApplication: RunApplication = field(default_factory=RunApplication)
    Scripts: Scripts = field(default_factory=Scripts)
    Servers: Servers = field(default_factory=Servers)
    SetInitinalStateOrder: SetInitinalStateOrder = field(default_factory=SetInitinalStateOrder)
    Speak: Speak = field(default_factory=Speak)
    Unit: list[Unit] = field(default_factory=list)
    UserAction: list[UserAction] = field(default_factory=list)
    UserButtonsPanel: UserButtonsPanel = field(default_factory=UserButtonsPanel)
    UserChannelList: UserChannelList = field(default_factory=UserChannelList)
    UserConstants: UserConstants = field(default_factory=UserConstants)
    UserCycleScheme: list[UserCycleScheme] = field(default_factory=list)
    UserFastChannels: UserFastChannels = field(default_factory=UserFastChannels)
    UserFastHelp: UserFastHelp = field(default_factory=UserFastHelp)
    UserFunctions: UserFunctions = field(default_factory=UserFunctions)
    UserGraph: list[UserGraph] = field(default_factory=list)
    UserGraph_Common: UserGraphCommon = field(default_factory=UserGraphCommon)
    UserJunction_DefaultParameters: UserJunctionDefaultParameters = field(default_factory=UserJunctionDefaultParameters)
    UserJunction_FFO_Calculation: UserJunctionFFOCalculation = field(default_factory=UserJunctionFFOCalculation)
    UserJunction_SIN_Calculation: UserJunctionSINCalculation = field(default_factory=UserJunctionSINCalculation)
    UserJunction_SIS_Calculation: UserJunctionSISCalculation = field(default_factory=UserJunctionSISCalculation)
    UserJunction_Test: UserJunctionTest = field(default_factory=UserJunctionTest)
    UserLists: UserLists = field(default_factory=UserLists)
    UserObject_AlmaCartridge: UserObjectAlmaCartridge = field(default_factory=UserObjectAlmaCartridge)
    UserObject_AlmaHybrid: UserObjectAlmaHybrid = field(default_factory=UserObjectAlmaHybrid)
    UserObject_ApexReceiver: UserObjectApexReceiver = field(default_factory=UserObjectApexReceiver)
    UserObject_FFO: UserObjectFFO = field(default_factory=UserObjectFFO)
    UserObject_Receiver: UserObjectReceiver = field(default_factory=UserObjectReceiver)
    UserObject_SIS: UserObjectSIS = field(default_factory=UserObjectSIS)
    UserObjectsLoad: UserObjectsLoad = field(default_factory=UserObjectsLoad)
    UserOptimization: list[UserOptimization] = field(default_factory=list)
    UserPredefinedGraph: list[UserPredefinedGraph] = field(default_factory=list)
    UserPresets: UserPresets = field(default_factory=UserPresets)
    UserProcedure_Anodizing: UserProcedureAnodizing = field(default_factory=UserProcedureAnodizing)
    UserProcedure_BeamPattern: UserProcedureBeamPattern = field(default_factory=UserProcedureBeamPattern)
    UserProcedure_Fts: UserProcedureFts = field(default_factory=UserProcedureFts)
    UserProcedure_Ic: UserProcedureIc = field(default_factory=UserProcedureIc)
    UserProcedure_IcOptimize: UserProcedureIcOptimize = field(default_factory=UserProcedureIcOptimize)
    UserProcedure_Monitoring: UserProcedureMonitoring = field(default_factory=UserProcedureMonitoring)
    UserProcedure_Nep: UserProcedureNep = field(default_factory=UserProcedureNep)
    UserProcedure_Oscillograph: UserProcedureOscillograph = field(default_factory=UserProcedureOscillograph)
    UserProcedure_Psd: UserProcedurePsd = field(default_factory=UserProcedurePsd)
    UserProcedure_SoftLockIn: UserProcedureSoftLockIn = field(default_factory=UserProcedureSoftLockIn)
    UserProcedure_Tc: UserProcedureTc = field(default_factory=UserProcedureTc)
    UserProcedure_Tif: UserProcedureTif = field(default_factory=UserProcedureTif)
    UserProcedure_TimeMeasurements: UserProcedureTimeMeasurements = field(default_factory=UserProcedureTimeMeasurements)
    UserProceduresLoad: UserProceduresLoad = field(default_factory=UserProceduresLoad)
    UserSourceList: UserSourceList = field(default_factory=UserSourceList)
    UserTable: list[UserTable] = field(default_factory=list)
    UserTestChannels: UserTestChannels = field(default_factory=UserTestChannels)
    _sections_by_name: dict[str, object] = field(default_factory=dict, init=False, repr=False)
    _source_lines: list[str] | None = field(default=None, init=False, repr=False)
    _source_encoding: str = field(default="utf-8", init=False, repr=False)
    _original_values: dict[tuple[str, str], str] = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def from_text(cls, text: str, *, encoding: str = "utf-8") -> "IrteconConfig":
        """Parse INI text into the fixed Irtecon dataclass model."""
        config = cls()
        config.set_source_encoding(encoding)
        text = text.removeprefix("\ufeff")

        lines: list[str] = []
        current_name: str | None = None
        current_section: object | None = None
        seen_sections: set[str] = set()
        seen_keys: dict[str, set[str]] = defaultdict(set)
        multiline_values: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
        multiline_base_keys: dict[tuple[str, str], str] = {}
        direct_value_keys: set[tuple[str, str]] = set()
        for line_number, line in enumerate(text.splitlines(keepends=True), start=1):
            if _COMMENT_LINE_PATTERN.match(line):
                continue

            section_match = _SECTION_PATTERN.match(line)
            if section_match is not None and (current_name := section_match.group(1)) is not None:
                duplicate_section = current_name in seen_sections
                if duplicate_section:
                    warnings.warn(
                        f"line {line_number}: duplicate section [{current_name}]; using latest section",
                        UserWarning,
                        stacklevel=2,
                    )
                    seen_keys[current_name].clear()
                    for identity in tuple(multiline_values):
                        if identity[0] == current_name:
                            del multiline_values[identity]
                            multiline_base_keys.pop(identity, None)
                    direct_value_keys = {identity for identity in direct_value_keys if identity[0] != current_name}
                seen_sections.add(current_name)
                lines.append(line)
                attribute, number = _section_family(current_name)
                if attribute not in SECTION_CLASSES:
                    raise ValueError(f"Unsupported INI section [{current_name}]")
                current_section = config.get_or_create_section(
                    current_name,
                    attribute,
                    number,
                    replace_existing=duplicate_section,
                )
                continue

            lines.append(line)
            if current_name is None or current_section is None or "=" not in line:
                continue
            key, raw_value = line.split("=", 1)
            key = key.strip()
            duplicate_identity = _duplicate_key_identity(type(current_section), key)
            duplicate_key = duplicate_identity in seen_keys[current_name]
            if duplicate_key:
                warnings.warn(
                    f"line {line_number}: duplicate key {key!r} in [{current_name}]; using latest value",
                    UserWarning,
                    stacklevel=2,
                )
            seen_keys[current_name].add(duplicate_identity)
            value = _clean_value(raw_value)
            multiline_value_key = _multiline_value_key(type(current_section), key)
            if multiline_value_key is not None:
                base_key, line_index = multiline_value_key
                parsed_value = _parse_value(current_section, current_name, base_key, value)
                if not isinstance(parsed_value, str):
                    raise InvalidValueError(f"key {key!r} in [{current_name}] must be a string")
                canonical_key = _canonical_item_key(type(current_section), base_key)
                identity = (current_name, canonical_key)
                if identity in direct_value_keys:
                    raise MalformedIniError(
                        f"Conflicting direct and multiline values for {current_name}.{canonical_key}"
                    )
                line_values = multiline_values[identity]
                if line_index in line_values and not duplicate_key:
                    warnings.warn(
                        f"line {line_number}: duplicate key {key!r} in [{current_name}]; using latest value",
                        UserWarning,
                        stacklevel=2,
                    )
                line_values[line_index] = parsed_value
                multiline_base_keys[identity] = base_key
                continue
            parsed_value = _parse_value(current_section, current_name, key, value)
            canonical_key = _canonical_item_key(type(current_section), key)
            identity = (current_name, canonical_key)
            if identity in multiline_values:
                raise MalformedIniError(f"Conflicting direct and multiline values for {current_name}.{canonical_key}")
            _assign_value(current_section, current_name, key, parsed_value)
            direct_value_keys.add(identity)
            config.remember_original_value(current_name, key, _string_value(parsed_value))
            if canonical_key != key:
                config.remember_original_value(current_name, canonical_key, _string_value(parsed_value))

        for identity, line_values in multiline_values.items():
            section_name, canonical_key = identity
            base_key = multiline_base_keys[identity]
            missing = tuple(number for number in range(1, max(line_values) + 1) if number not in line_values)
            invalid = tuple(sorted(number for number in line_values if number < 1))
            if missing or invalid:
                details = [f"missing {missing}"] if missing else []
                if invalid:
                    details.append(f"invalid indices {invalid}")
                raise SequenceGapError(f"key sequence {section_name}.{base_key}.Line: {', '.join(details)}")
            section = config.get_section(section_name)
            if section is None:
                raise MalformedIniError(f"Unsupported section [{section_name}]")
            combined_value = "".join(line_values[number] for number in sorted(line_values))
            _assign_value(section, section_name, base_key, combined_value)
            config.remember_original_value(section_name, canonical_key, combined_value)
            if base_key != canonical_key:
                config.remember_original_value(section_name, base_key, combined_value)

        config.set_source_layout(lines)
        config.validate_sequences()
        return config

    @classmethod
    def from_file(cls, path: str | Path) -> "IrteconConfig":
        """Read and parse a file, accepting UTF-8 and Windows-1251 fixtures."""
        text, encoding = _decode_ini(Path(path).read_bytes())
        return cls.from_text(text, encoding=encoding)

    def _all_config_sections(self) -> list[tuple[str, object]]:

        sections: list[tuple[str, object]] = []
        for name in SECTION_CLASSES:
            value = getattr(self, name)
            if isinstance(value, list):
                for item in value:
                    if item.number is None:
                        continue
                    sections.append((f"{name}{item.number}", item))
            elif _section_values(value):
                sections.append((name, value))
        return sections

    def find_sequence_gaps(self) -> list[SequenceGap]:
        """Return missing indices in numbered sections and numeric-prefixed keys."""
        section_numbers: dict[str, set[int]] = defaultdict(set)
        for section_name in self.sections:
            family, number = _section_family(section_name)
            if number is not None and family in NUMBERED_SECTION_NAMES:
                section_numbers[family].add(number)

        gaps: list[SequenceGap] = []
        for section_name, numbers in section_numbers.items():
            if numbers:
                missing = tuple(number for number in range(1, max(numbers) + 1) if number not in numbers)
                invalid = tuple(sorted(number for number in numbers if number < 1))
                if missing or invalid:
                    gaps.append(SequenceGap(section=section_name, missing=missing, kind="section", invalid=invalid))

        for section_name, section in self.sections.items():
            key_sequences: dict[str, set[int]] = defaultdict(set)
            key_sequence_starts: dict[str, int] = {}
            for key in _section_values(section):
                match = _NUMBERED_KEY_PATTERN.fullmatch(key)
                if match is not None:
                    key_sequences[match.group(2)].add(int(match.group(1)))
                    continue
                numbered_item_path = _numbered_item_path(type(section), key)
                if numbered_item_path is not None:
                    item_path, _, _ = numbered_item_path
                    parent_name = ""
                    parent_type = type(section)
                    for field_key, number, item_type in item_path:
                        sequence_field = _sequence_field(parent_type, field_key)
                        if sequence_field is None or sequence_field.metadata.get("ini_validate_sequence", True):
                            key_name = f"{parent_name}.{field_key}" if parent_name else field_key
                            key_sequences[key_name].add(number)
                            key_sequence_starts[key_name] = _sequence_index_start(parent_type, field_key)
                        parent_name = f"{parent_name}.{field_key}{number}" if parent_name else f"{field_key}{number}"
                        parent_type = item_type
                    continue
                numbered_list_key = _numbered_list_key(type(section), key)
                if numbered_list_key is not None:
                    key_name, number, _ = numbered_list_key
                    key_sequences[key_name].add(number)
                    key_sequence_starts[key_name] = _sequence_index_start(type(section), key_name)
            for key_name, numbers in key_sequences.items():
                index_start = key_sequence_starts.get(key_name, 1)
                missing = tuple(number for number in range(index_start, max(numbers) + 1) if number not in numbers)
                invalid = tuple(sorted(number for number in numbers if number < index_start))
                if missing or invalid:
                    gaps.append(
                        SequenceGap(section=f"{section_name}.{key_name}", missing=missing, kind="key", invalid=invalid)
                    )
        return gaps

    def validate_sequences(self) -> None:
        if gaps := self.find_sequence_gaps():
            descriptions = []
            for gap in gaps:
                details = [f"missing {gap.missing}"] if gap.missing else []
                if gap.invalid:
                    details.append(f"invalid indices {gap.invalid}")
                descriptions.append(f"{gap.kind} sequence {gap.section}: {', '.join(details)}")
            description = "; ".join(descriptions)
            raise SequenceGapError(description)

    def _serialize_new_config(self) -> str:

        blocks: list[str] = []
        for section_name, section in self._all_config_sections():
            lines = [f"[{section_name}]\n"]
            for key, value in _section_values(section).items():
                lines.extend(_serialized_value_lines(key, value))
            blocks.append("".join(lines))
        return "\n".join(blocks)

    def serialize_ini(self) -> str:
        """Serialize the config, preserving source layout when it was parsed."""
        source_lines = self.source_lines
        if source_lines is None:
            return self._serialize_new_config()

        output: list[str] = []
        emitted_new_values: set[tuple[str, str]] = set()
        original_sections = set(self.sections)
        current_name: str | None = None

        def append_new_values(_section_name: str | None, /) -> None:
            if _section_name is None:
                return
            _section = self.get_section(_section_name)
            if _section is None:
                return
            for _key, _value in _section_values(_section).items():
                _identity = (_section_name, _key)
                if not self.has_original_value(*_identity) and _identity not in emitted_new_values:
                    output.extend(_serialized_value_lines(_key, _value))
                    emitted_new_values.add(_identity)

        for line in source_lines:
            section_match = _SECTION_PATTERN.match(line)
            if section_match is not None:
                append_new_values(current_name)
                current_name = section_match.group(1)
                output.append(line)
                continue

            if current_name is not None and "=" in line:
                key = line.split("=", 1)[0].strip()
                section = self.get_section(current_name)
                if section is not None:
                    values = _section_values(section)
                    multiline_value_key = _multiline_value_key(type(section), key)
                    base_key = multiline_value_key[0] if multiline_value_key is not None else key
                    value_key = _canonical_item_key(type(section), base_key)
                    identity = (current_name, value_key)
                    if identity in emitted_new_values:
                        continue
                    if value_key not in values:
                        continue
                    current_value = values[value_key]
                    original_value = self.get_original_value(*identity)
                    should_serialize_value = (
                        multiline_value_key is not None
                        and (
                            not isinstance(current_value, str)
                            or len(current_value) <= 80
                            or current_value != original_value
                        )
                    ) or (multiline_value_key is None and isinstance(current_value, str) and len(current_value) > 80)
                    if should_serialize_value:
                        line_ending = _line_ending(line) or "\n"
                        output.extend(_serialized_value_lines(value_key, current_value, line_ending))
                        emitted_new_values.add(identity)
                        continue
                    if original_value is not None and _string_value(current_value) != original_value:
                        replacement = _replace_assignment_value(line, _string_value(current_value))
                        output.append(
                            replacement if isinstance(current_value, str) else _trim_trailing_whitespace(replacement)
                        )
                        emitted_new_values.add(identity)
                        continue
                    if not isinstance(current_value, str):
                        output.append(_trim_trailing_whitespace(line))
                        continue
            output.append(line)

        append_new_values(current_name)
        for section_name, section in self._all_config_sections():
            if section_name in original_sections:
                continue
            if output and not output[-1].endswith(("\n", "\r")):
                output.append("\n")
            if output and output[-1].strip():
                output.append("\n")
            output.append(f"[{section_name}]\n")
            for key, value in _section_values(section).items():
                output.extend(_serialized_value_lines(key, value))
        return "".join(output)

    def write_ini(self, path: str | Path) -> None:
        """Write the serialized config using its source encoding."""
        Path(path).write_bytes(self.serialize_ini().encode(self.source_encoding))

    def get_or_create_section(
        self,
        section_name: str,
        attribute: str,
        number: int | None,
        *,
        replace_existing: bool = False,
    ) -> object:
        section = self._sections_by_name.get(section_name)
        if section is None or replace_existing:
            if number is None:
                if replace_existing:
                    section = SECTION_CLASSES[attribute]()
                    setattr(self, attribute, section)
                else:
                    section = getattr(self, attribute)
            else:
                sections: list[object] = getattr(self, attribute)
                section_index = next(
                    (index for index, item in enumerate(sections) if item.number == number),
                    None,
                )
                if section_index is None:
                    section = SECTION_CLASSES[attribute](number=number)
                    sections.append(section)
                    sections.sort(key=lambda item: item.number if item.number is not None else 0)
                elif replace_existing:
                    section = SECTION_CLASSES[attribute](number=number)
                    sections[section_index] = section
                else:
                    section = sections[section_index]
            self._sections_by_name[section_name] = section
        return section

    def get_section(self, section_name: str) -> object | None:
        return self._sections_by_name.get(section_name)

    def remember_original_value(self, section_name: str, key: str, value: str) -> None:
        self._original_values[(section_name, key)] = value

    def has_original_value(self, section_name: str, key: str) -> bool:
        return (section_name, key) in self._original_values

    def get_original_value(self, section_name: str, key: str) -> str | None:
        return self._original_values.get((section_name, key))

    def set_source_layout(self, lines: list[str]) -> None:
        self._source_lines = lines

    def set_source_encoding(self, encoding: str) -> None:
        self._source_encoding = encoding

    @property
    def source_lines(self) -> tuple[str, ...] | None:
        return tuple(self._source_lines) if self._source_lines is not None else None

    @property
    def source_encoding(self) -> str:
        return self._source_encoding

    @property
    def sections(self) -> dict[str, object]:
        return self._sections_by_name
