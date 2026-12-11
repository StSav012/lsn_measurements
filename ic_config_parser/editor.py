import re
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

from ic_config_parser.models import NUMBERED_SECTION_NAMES, SECTION_CLASSES, IrteconConfig

_NUMBERED_SECTION_PATTERN = re.compile(r"^(.*?)(\d+)$")


def _section_name(family: str, number: int) -> str:
    return f"{family}{number}"


def _section_family(name: str) -> tuple[str, int | None]:
    match = _NUMBERED_SECTION_PATTERN.fullmatch(name)
    if match is not None and match.group(1) in NUMBERED_SECTION_NAMES:
        return match.group(1), int(match.group(2))
    return name, None


def _default_value(value_type: object) -> object:
    origin = get_origin(value_type)
    args = get_args(value_type)
    if str(origin) == "typing.Literal":
        return args[0] if args else None
    if origin is not None and args:
        candidates = [candidate for candidate in args if candidate is not type(None)]
        if candidates:
            value_type = candidates[0]
            return _default_value(value_type)
    if isinstance(value_type, type) and issubclass(value_type, str) and hasattr(value_type, "__members__"):
        return next(iter(value_type))
    if value_type is int:
        return 0
    if value_type is float:
        return 0.0
    if value_type is str:
        return ""
    return None


class ConfigEditorDocument:
    """Editable configuration state with section inclusion and reference maintenance."""

    def __init__(self, config: IrteconConfig, path: str | Path | None = None) -> None:
        self.config = config
        self.path = Path(path) if path is not None else None
        self.checked_sections = set(config.sections)

    @classmethod
    def from_file(cls, path: str | Path) -> "ConfigEditorDocument":
        path = Path(path)
        return cls(IrteconConfig.from_file(path), path)

    def section_object(self, section_name: str) -> object | None:
        section = self.config.get_section(section_name)
        if section is not None:
            return section
        family, number = _section_family(section_name)
        if number is not None and family in NUMBERED_SECTION_NAMES:
            return next(
                (item for item in getattr(self.config, family) if item.number == number),
                None,
            )
        if family in SECTION_CLASSES:
            return getattr(self.config, family)
        return None

    def set_section_checked(self, section_name: str, checked: bool) -> None:
        family, number = _section_family(section_name)
        if number is not None and family in NUMBERED_SECTION_NAMES:
            section = self.section_object(section_name)
        elif family in SECTION_CLASSES:
            section = getattr(self.config, family)
        else:
            return
        if section is None:
            return
        if checked:
            self.checked_sections.add(section_name)
            self.config.sections[section_name] = section
        else:
            self.checked_sections.discard(section_name)
            self.config.sections.pop(section_name, None)
            self._clear_values(section)

    def set_value_checked(self, owner: object, field_name: str, checked: bool) -> None:
        value = getattr(owner, field_name)
        if isinstance(value, list):
            if checked and not value:
                self.add_list_item(owner, field_name)
            elif not checked:
                value.clear()
            return
        if checked and value is None:
            hint = get_type_hints(type(owner))[field_name]
            setattr(owner, field_name, _default_value(hint))
        elif not checked:
            setattr(owner, field_name, None)

    def add_list_item(self, owner: object, field_name: str) -> object:
        values = getattr(owner, field_name)
        hint = get_type_hints(type(owner))[field_name]
        item_type = get_args(hint)[0]
        if is_dataclass(item_type):
            item = item_type()
            if field_name == "numbered_values" and hasattr(item, "number"):
                item.number = max((value.number or 0 for value in values), default=0) + 1
        else:
            item = _default_value(item_type)
        values.append(item)
        return item

    @staticmethod
    def remove_list_item(owner: object, field_name: str, index: int) -> None:
        values = getattr(owner, field_name)
        if 0 <= index < len(values):
            del values[index]

    def add_section(self, family: str) -> str:
        if family not in NUMBERED_SECTION_NAMES:
            raise ValueError(f"{family!r} is not a numbered section family")
        sections: list[object] = getattr(self.config, family)
        number = max((item.number or 0 for item in sections), default=0) + 1
        section = SECTION_CLASSES[family](number=number)
        sections.append(section)
        name = _section_name(family, number)
        self.checked_sections.add(name)
        self.config.sections[name] = section
        return name

    def remove_section(self, section_name: str) -> None:
        family, number = _section_family(section_name)
        if number is None or family not in NUMBERED_SECTION_NAMES:
            raise ValueError(f"{section_name!r} is not a numbered section")
        sections: list[object] = getattr(self.config, family)
        removed = next((item for item in sections if item.number == number), None)
        if removed is None:
            return

        if family == "Device":
            removed_channel_numbers = {
                item.number for item in self.config.Channel if item.Device == number and item.number is not None
            }
            self.config.Channel[:] = [
                item for item in self.config.Channel if item.number not in removed_channel_numbers
            ]
            self._rewrite_add_channel_references({}, removed_channel_numbers)
            channel_mapping = self._renumber_items("Channel")
            self._rewrite_add_channel_references(channel_mapping, set())
            del sections[sections.index(removed)]
            device_mapping = self._renumber_items("Device")
            self._rewrite_device_references(device_mapping)
        elif family == "Channel":
            del sections[sections.index(removed)]
            self._rewrite_add_channel_references({}, {number})
            channel_mapping = self._renumber_items("Channel")
            self._rewrite_add_channel_references(channel_mapping, set())
        else:
            del sections[sections.index(removed)]
            self._renumber_items(family)

    def move_section(self, family: str, old_number: int, new_number: int) -> None:
        if family not in NUMBERED_SECTION_NAMES:
            raise ValueError(f"{family!r} is not a numbered section family")
        sections: list[object] = getattr(self.config, family)
        old_index = next((index for index, item in enumerate(sections) if item.number == old_number), None)
        if old_index is None or not sections:
            return
        new_index = max(0, min(len(sections) - 1, new_number - 1))
        item = sections.pop(old_index)
        sections.insert(new_index, item)
        number_mapping = self._renumber_items(family)
        if family == "Device":
            self._rewrite_device_references(number_mapping)
        elif family == "Channel":
            self._rewrite_add_channel_references(number_mapping, set())

    def _renumber_items(self, family: str) -> dict[int, int]:
        sections: list[object] = getattr(self.config, family)
        number_mapping: dict[int, int] = {}
        for number, item in enumerate(sections, start=1):
            if item.number is not None:
                number_mapping[item.number] = number
            item.number = number
        self._replace_section_registry(family, number_mapping)
        return number_mapping

    def _replace_section_registry(self, family: str, number_mapping: dict[int, int]) -> None:
        previous_checked = set(self.checked_sections)
        self.checked_sections = {name for name in self.checked_sections if _section_family(name)[0] != family}
        for old_number, new_number in number_mapping.items():
            old_name = _section_name(family, old_number)
            new_name = _section_name(family, new_number)
            if old_name in previous_checked:
                self.checked_sections.add(new_name)

        for name in tuple(self.config.sections):
            if _section_family(name)[0] == family:
                del self.config.sections[name]
        for item in getattr(self.config, family):
            name = _section_name(family, item.number)
            if name in self.checked_sections:
                self.config.sections[name] = item

    def _rewrite_device_references(self, number_mapping: dict[int, int]) -> None:
        for channel in self.config.Channel:
            if channel.Device in number_mapping:
                channel.Device = number_mapping[channel.Device]

    def _rewrite_add_channel_references(self, number_mapping: dict[int, int], removed: set[int]) -> None:
        def visit(value: object) -> None:
            if isinstance(value, list):
                for item in value:
                    visit(item)
                return
            if not is_dataclass(value):
                return
            for model_field in fields(value):
                if model_field.name.startswith("_"):
                    continue
                current = getattr(value, model_field.name)
                if model_field.metadata.get("ini_key", model_field.name) == "AddChannel" and isinstance(current, list):
                    updated = []
                    for channel_number in current:
                        if channel_number in removed:
                            continue
                        updated.append(number_mapping.get(channel_number, channel_number))
                    setattr(value, model_field.name, updated)
                else:
                    visit(current)

        for model_field in fields(self.config):
            if model_field.name.startswith("_"):
                continue
            visit(getattr(self.config, model_field.name))

    @staticmethod
    def _clear_values(section: object) -> None:
        for model_field in fields(section):
            if model_field.name == "number":
                continue
            value = getattr(section, model_field.name)
            if isinstance(value, list):
                value.clear()
            else:
                setattr(section, model_field.name, None)

    def to_config(self) -> IrteconConfig:
        """Build a clean config containing only checked sections and values."""
        device_items = [
            item for item in self.config.Device if _section_name("Device", item.number) in self.checked_sections
        ]
        device_mapping = {item.number: index for index, item in enumerate(device_items, start=1)}
        existing_device_numbers = {item.number for item in self.config.Device}
        channel_items = [
            item
            for item in self.config.Channel
            if _section_name("Channel", item.number) in self.checked_sections
            and (item.Device is None or item.Device not in existing_device_numbers or item.Device in device_mapping)
        ]
        channel_mapping = {item.number: index for index, item in enumerate(channel_items, start=1)}
        existing_channel_numbers = {item.number for item in self.config.Channel}
        removed_channel_numbers = existing_channel_numbers - set(channel_mapping)

        selected_names: list[str] = []
        selected_models: dict[str, list[object] | object] = {}
        for family in SECTION_CLASSES:
            if family in NUMBERED_SECTION_NAMES:
                items = [
                    item
                    for item in getattr(self.config, family)
                    if _section_name(family, item.number) in self.checked_sections
                ]
                if family == "Device":
                    items = device_items
                elif family == "Channel":
                    items = channel_items
                cloned_items = []
                for new_number, item in enumerate(items, start=1):
                    clone = _copy_dataclass(item)
                    clone.number = new_number
                    cloned_items.append(clone)
                    selected_names.append(_section_name(family, new_number))
                selected_models[family] = cloned_items
            elif family in self.checked_sections:
                selected_names.append(family)
                selected_models[family] = _copy_dataclass(getattr(self.config, family))

        header_text = "".join(f"[{name}]\n" for name in selected_names)
        result = IrteconConfig.from_text(header_text)
        result.set_source_encoding(self.config.source_encoding)
        for family, model in selected_models.items():
            setattr(result, family, model)
            if family in NUMBERED_SECTION_NAMES:
                for item in model:
                    result.sections[_section_name(family, item.number)] = item
            else:
                result.sections[family] = model

        self._rewrite_snapshot_references(result, device_mapping, channel_mapping, removed_channel_numbers)
        return result

    @staticmethod
    def _rewrite_snapshot_references(
        config: IrteconConfig,
        device_mapping: dict[int, int],
        channel_mapping: dict[int, int],
        removed_channel_numbers: set[int],
    ) -> None:
        for channel in config.Channel:
            if channel.Device in device_mapping:
                channel.Device = device_mapping[channel.Device]

        def visit(value: object) -> None:
            if isinstance(value, list):
                for item in value:
                    visit(item)
                return
            if not is_dataclass(value):
                return
            for model_field in fields(value):
                if model_field.name.startswith("_"):
                    continue
                current = getattr(value, model_field.name)
                if model_field.metadata.get("ini_key", model_field.name) == "AddChannel" and isinstance(current, list):
                    updated = []
                    for channel_number in current:
                        if channel_number in removed_channel_numbers:
                            continue
                        updated.append(channel_mapping.get(channel_number, channel_number))
                    setattr(value, model_field.name, updated)
                else:
                    visit(current)

        for model_field in fields(config):
            if model_field.name.startswith("_"):
                continue
            visit(getattr(config, model_field.name))


def _copy_dataclass(value: object) -> object:
    from copy import deepcopy

    return deepcopy(value)
