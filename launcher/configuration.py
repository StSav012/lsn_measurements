import base64
import binascii
import configparser
import json
import re
from pathlib import Path

type Configuration = dict[str, dict[str, str]]
VALUE_HISTORY_SECTION = "__launcher_history__"


def read_ini_file(path: Path) -> Configuration:
    parser: configparser.ConfigParser = configparser.ConfigParser(
        allow_no_value=True, inline_comment_prefixes=("#", ";"), interpolation=None
    )
    parser.optionxform = str
    try:
        parser.read(path, encoding="utf-8")
    except configparser.Error:
        return {}
    else:
        return {section: dict(parser.items(section, raw=True)) for section in parser.sections()}


def merge_sample_configuration(
    base_configuration: Configuration,
    sample_configuration: Configuration,
    sample_name: str,
) -> Configuration:
    merged: Configuration = {}
    sample_overrides: Configuration = {}

    for section, values in base_configuration.items():
        if "/" in section:
            base_section, configured_sample = section.rsplit("/", 1)
            if configured_sample.casefold() == sample_name.casefold():
                sample_overrides.setdefault(base_section, {}).update(values)
        else:
            merged[section] = dict(values)

    for section, values in sample_overrides.items():
        merged.setdefault(section, {}).update(values)

    for section, values in sample_configuration.items():
        if "/" in section:
            base_section, configured_sample = section.rsplit("/", 1)
            section = base_section if configured_sample.casefold() == sample_name.casefold() else section
        merged.setdefault(section, {}).update(values)

    return merged


def load_sample_configuration(
    config_path: Path, config_directory: Path, sample_name: str
) -> tuple[Configuration, bool]:
    base_configuration: Configuration = read_ini_file(config_path)
    sample_path: Path | None = (
        next(
            (
                path
                for path in config_directory.iterdir()
                if path.is_file()
                and path.suffix.casefold() == ".ini"
                and path.stem.casefold() == sample_name.casefold()
            ),
            None,
        )
        if config_directory.is_dir()
        else None
    )
    sample_configuration: Configuration = read_ini_file(sample_path) if sample_path is not None else {}
    return merge_sample_configuration(base_configuration, sample_configuration, sample_name), sample_path is not None


def load_sample_value_histories(config_directory: Path, sample_name: str) -> dict[str, list[str]]:
    sample_path: Path | None = _sample_configuration_path(config_directory, sample_name)
    if sample_path is None:
        return {}

    sample_configuration: Configuration = read_ini_file(sample_path)
    histories: dict[str, list[str]] = {}
    for section, entries in sample_configuration.items():
        if section.casefold() == VALUE_HISTORY_SECTION.casefold():
            continue
        for history_key, encoded_history in entries.items():
            if not history_key.startswith("_") or len(history_key) == 1 or encoded_history is None:
                continue
            try:
                decoded: object = json.loads(encoded_history)
            except json.JSONDecodeError:
                decoded = encoded_history
            if isinstance(decoded, str):
                values = [decoded]
            elif isinstance(decoded, list):
                values = [value for value in decoded if isinstance(value, str)]
            else:
                continue
            unique_values: list[str] = list(dict.fromkeys(value for value in values if value.strip()))[:30]
            if unique_values:
                histories[json.dumps([sample_name, section, history_key[1:]], ensure_ascii=False)] = unique_values

    stored_histories: dict[str, str | None] = sample_configuration.get(VALUE_HISTORY_SECTION, {})
    for encoded_key, encoded_history in stored_histories.items():
        if encoded_history is None:
            continue
        try:
            key: object = _decode_history_value(encoded_key)
            history: object = _decode_history_value(encoded_history)
        except (ValueError, UnicodeDecodeError, binascii.Error):
            continue
        if (
            isinstance(key, list)
            and len(key) == 2
            and all(isinstance(part, str) for part in key)
            and isinstance(history, list)
        ):
            values = list(dict.fromkeys(value for value in history if isinstance(value, str) and value.strip()))[:30]
            if values:
                histories.setdefault(json.dumps([sample_name, *key], ensure_ascii=False), values)
    return histories


def visible_configuration(configuration: Configuration) -> Configuration:
    visible: Configuration = {}
    for section, values in configuration.items():
        if section.casefold() == VALUE_HISTORY_SECTION.casefold():
            continue
        visible_values: dict[str, str] = {
            key: value
            for key, value in values.items()
            if not key.startswith("_") and not (section.casefold() == "circuitry" and key.casefold() == "sample name")
        }
        if visible_values:
            visible[section] = visible_values
    return visible


def update_ini_values(path: Path | None, updates: Configuration) -> None:
    newline: str = "\r\n" if path is not None and path.exists() and b"\r\n" in path.read_bytes() else "\n"
    lines: list[str] = (
        path.read_text(encoding="utf-8").splitlines(keepends=True) if path is not None and path.exists() else []
    )

    def section_range(section_name: str) -> tuple[int, int] | None:
        sections: list[tuple[str, int]] = []
        for _line_number, _line in enumerate(lines):
            match = re.match(r"^\s*\[([^]]+)]", _line)
            if match:
                sections.append((match.group(1), _line_number))
        for section_index, (name, _start) in enumerate(sections):
            if name == section_name:
                _end = sections[section_index + 1][1] if section_index + 1 < len(sections) else len(lines)
                return _start, _end
        return None

    for section, values in updates.items():
        bounds: tuple[int, int] | None = section_range(section)
        if bounds is None:
            if lines and not lines[-1].endswith(("\n", "\r")):
                lines[-1] += newline
            if lines and lines[-1].strip():
                lines.append(newline)
            lines.append(f"[{section}]{newline}")
            lines.extend(
                f"{key} = {'' if value is None else value}{newline}"
                for key, value in values.items()
                if not (key.startswith("_") and value is None)
            )
            continue

        additions: list[str] = []
        for key, value in values.items():
            bounds = section_range(section)
            if bounds is None:
                continue
            start, end = bounds
            matching_line: int | None = None
            for line_number in range(start + 1, end):
                line = lines[line_number]
                if line.lstrip().startswith(("#", ";")):
                    continue
                delimiter = min(
                    (position for position in (line.find("="), line.find(":")) if position >= 0), default=-1
                )
                if delimiter >= 0 and line[:delimiter].strip() == key:
                    matching_line = line_number
                    break

            is_history_entry: bool = key.startswith("_")
            if is_history_entry and not value:
                if matching_line is not None:
                    lines.pop(matching_line)
                continue

            replacement: str = "" if value is None else str(value)
            if matching_line is None:
                new_line: str = f"{key} = {replacement}{newline}"
                if is_history_entry:
                    parent_line: int | None = None
                    for line_number in range(start + 1, end):
                        line = lines[line_number]
                        delimiter = min(
                            (position for position in (line.find("="), line.find(":")) if position >= 0), default=-1
                        )
                        if delimiter >= 0 and line[:delimiter].strip() == key[1:]:
                            parent_line = line_number
                            break
                    if parent_line is not None:
                        lines.insert(parent_line + 1, new_line)
                        continue
                additions.append(new_line)
                continue

            line = lines[matching_line]
            delimiter = min((position for position in (line.find("="), line.find(":")) if position >= 0), default=-1)
            value_start = delimiter + 1
            while value_start < len(line) and line[value_start] in " \t":
                value_start += 1
            old_value = line[value_start:].rstrip("\r\n")
            comment = re.search(r"\s+[;#].*$", old_value)
            if comment is not None:
                suffix = comment.group()
            else:
                trailing_space = re.search(r"\s+$", old_value)
                suffix = trailing_space.group() if trailing_space is not None else ""
            line_ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            lines[matching_line] = f"{line[:value_start]}{replacement}{suffix}{line_ending}"

            if is_history_entry:
                parent_line: int | None = None
                bounds = section_range(section)
                if bounds is not None:
                    for line_number in range(bounds[0] + 1, bounds[1]):
                        parent = lines[line_number]
                        delimiter = min(
                            (position for position in (parent.find("="), parent.find(":")) if position >= 0), default=-1
                        )
                        if delimiter >= 0 and parent[:delimiter].strip() == key[1:]:
                            parent_line = line_number
                            break
                if parent_line is not None and matching_line is not None:
                    history_index: int = int(matching_line)
                    if history_index != parent_line + 1:
                        history_line = lines.pop(history_index)
                        if history_index < parent_line:
                            parent_line -= 1
                        lines.insert(parent_line + 1, history_line)

        if additions:
            bounds = section_range(section)
            if bounds is not None:
                lines[bounds[1] : bounds[1]] = additions

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(lines), encoding="utf-8", newline="")


def _sample_configuration_path(config_directory: Path, sample_name: str) -> Path | None:
    if not config_directory.is_dir():
        return None
    return next(
        (
            path
            for path in config_directory.iterdir()
            if path.is_file() and path.suffix.casefold() == ".ini" and path.stem.casefold() == sample_name.casefold()
        ),
        None,
    )


def _encode_history_value(value: object) -> str:
    encoded: bytes = json.dumps(value, ensure_ascii=False).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).decode("ascii").rstrip("=")


def _decode_history_value(value: str) -> object:
    padding: str = "=" * (-len(value) % 4)
    decoded: bytes = base64.urlsafe_b64decode(value + padding)
    return json.loads(decoded.decode("utf-8"))


def _remove_legacy_history_section(path: Path) -> None:
    if not path.exists():
        return
    lines: list[str] = path.read_text(encoding="utf-8").splitlines(keepends=True)
    output: list[str] = []
    in_legacy_section: bool = False
    removed: bool = False
    for line in lines:
        section_match = re.match(r"^\s*\[([^]]+)]", line)
        if section_match is not None:
            in_legacy_section = section_match.group(1).casefold() == VALUE_HISTORY_SECTION.casefold()
            removed = removed or in_legacy_section
            if in_legacy_section:
                continue
        if in_legacy_section:
            if line.lstrip().startswith(("#", ";")) or not line.strip():
                output.append(line)
            continue
        output.append(line)
    if removed:
        path.write_text("".join(output), encoding="utf-8", newline="")


def save_sample_configuration(
    config_path: Path,
    config_directory: Path,
    sample_name: str,
    configuration: Configuration,
    value_histories: dict[str, list[str]] | None = None,
) -> None:
    if not sample_name or sample_name in (".", "..") or "/" in sample_name or "\\" in sample_name:
        raise ValueError("The sample name cannot contain path separators.")

    sample_path: Path | None = _sample_configuration_path(config_directory, sample_name)
    if sample_path is None:
        sample_path = config_directory / f"{sample_name}.ini"
    assert sample_path is not None

    sample_updates: Configuration = {}
    for section, values in configuration.items():
        sample_values: dict[str, str] = {}
        for key, current_value in values.items():
            sample_values[key] = current_value
            history_key: str = json.dumps([sample_name, section, key], ensure_ascii=False)
            history = (value_histories or {}).get(history_key, [])
            recent_values: list[str] = list(
                dict.fromkeys(value for value in history if isinstance(value, str) and value.strip())
            )[:30]
            if current_value is not None:
                recent_values = [value for value in recent_values if value != current_value]
            if recent_values:
                sample_values[f"_{key}"] = json.dumps(recent_values, ensure_ascii=False)
            elif f"_{key}" in sample_values:
                del sample_values[f"_{key}"]
        sample_updates[section] = sample_values

    update_ini_values(sample_path, sample_updates)
    _remove_legacy_history_section(sample_path)
    update_ini_values(config_path, {"circuitry": {"sample name": sample_name}})
