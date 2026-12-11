import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtCore, QtWidgets

from ic_config_parser.editor import ConfigEditorDocument
from ic_config_parser.gui import IrteconConfigEditor
from ic_config_parser.models import IrteconConfig, MalformedIniError

CONFIGS_DIR = Path(__file__).parent / "irtecon_configs"


class ConfigEditorDocumentTest(unittest.TestCase):
    def test_only_checked_sections_and_values_are_serialized(self) -> None:
        config = IrteconConfig.from_text(
            "[Common]\nVersion = 2.5\nSampleName = test\n[Device1]\nName = device\n[Channel1]\nDevice = 1\n"
        )
        document = ConfigEditorDocument(config)
        document.set_value_checked(config.Common, "SampleName", False)
        document.set_section_checked("Device1", False)

        serialized = document.to_config().serialize_ini()

        self.assertIn("[Common]", serialized)
        self.assertIn("Version = 2.5", serialized)
        self.assertNotIn("SampleName", serialized)
        self.assertNotIn("[Device1]", serialized)
        self.assertNotIn("[Channel1]", serialized)

    def test_device_reorder_updates_channel_device_references(self) -> None:
        config = IrteconConfig.from_text(
            "[Device1]\nName = first\n[Device2]\nName = second\n[Channel1]\nDevice = 1\n[Channel2]\nDevice = 2\n"
        )
        document = ConfigEditorDocument(config)

        document.move_section("Device", 1, 2)

        self.assertEqual([device.Name for device in config.Device], ["second", "first"])
        self.assertEqual([device.number for device in config.Device], [1, 2])
        self.assertEqual([channel.Device for channel in config.Channel], [2, 1])
        self.assertEqual(document.checked_sections.intersection({"Device1", "Device2"}), {"Device1", "Device2"})

    def test_channel_reorder_updates_add_channel_values(self) -> None:
        config = IrteconConfig.from_text(
            "[Channel1]\nName = first\n[Channel2]\nName = second\n"
            "[UserTestChannels]\nAddChannel1 = 1\nAddChannel2 = 2\n"
        )
        document = ConfigEditorDocument(config)

        document.move_section("Channel", 1, 2)

        self.assertEqual([channel.Name for channel in config.Channel], ["second", "first"])
        self.assertEqual(config.UserTestChannels.AddChannel, [2, 1])
        self.assertIn("AddChannel1 = 2", document.to_config().serialize_ini())
        self.assertIn("AddChannel2 = 1", document.to_config().serialize_ini())

    def test_removing_device_removes_dependent_channels_and_channel_references(self) -> None:
        config = IrteconConfig.from_text(
            "[Device1]\nName = first\n[Device2]\nName = second\n"
            "[Channel1]\nDevice = 1\n[Channel2]\nDevice = 2\n"
            "[UserTestChannels]\nAddChannel1 = 1\nAddChannel2 = 2\n"
        )
        document = ConfigEditorDocument(config)

        document.remove_section("Device1")

        self.assertEqual([device.number for device in config.Device], [1])
        self.assertEqual([channel.number for channel in config.Channel], [1])
        self.assertEqual(config.Channel[0].Device, 1)
        self.assertEqual(config.UserTestChannels.AddChannel, [1])
        serialized = document.to_config().serialize_ini()
        self.assertNotIn("[Device2]", serialized)
        self.assertNotIn("[Channel2]", serialized)

    def test_removing_channel_removes_its_add_channel_entry(self) -> None:
        config = IrteconConfig.from_text(
            "[Channel1]\nName = first\n[Channel2]\nName = second\n"
            "[UserTestChannels]\nAddChannel1 = 1\nAddChannel2 = 2\n"
        )
        document = ConfigEditorDocument(config)

        document.remove_section("Channel1")

        self.assertEqual([channel.number for channel in config.Channel], [1])
        self.assertEqual(config.UserTestChannels.AddChannel, [1])

    def test_exported_fixture_configs_parse_with_all_values_preserved(self) -> None:
        parsed_count = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for path in sorted(CONFIGS_DIR.glob("*.ini")):
                try:
                    config = IrteconConfig.from_file(path)
                except MalformedIniError:
                    continue

                exported = ConfigEditorDocument(config).to_config()
                reparsed = IrteconConfig.from_text(exported.serialize_ini())
                self.assertEqual(set(reparsed.sections), set(config.sections), path.name)
                for section_name, section in config.sections.items():
                    self.assertEqual(reparsed.sections[section_name], section, f"{path.name}: [{section_name}]")
                parsed_count += 1

        self.assertGreater(parsed_count, 0)


class ConfigEditorWidgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_editor_uses_spin_combo_and_line_edit_for_typed_values(self) -> None:
        self.assertIsInstance(
            IrteconConfigEditor._create_value_editor(int | None, 2, lambda _value: None), QtWidgets.QSpinBox
        )
        self.assertIsInstance(
            IrteconConfigEditor._create_value_editor(float | None, 2.5, lambda _value: None), QtWidgets.QDoubleSpinBox
        )
        self.assertIsInstance(
            IrteconConfigEditor._create_value_editor(str | None, "name", lambda _value: None), QtWidgets.QLineEdit
        )

    def test_main_window_has_file_and_about_actions(self) -> None:
        window = IrteconConfigEditor(ConfigEditorDocument(IrteconConfig()))

        action_texts = [
            action.text() for toolbar in window.findChildren(QtWidgets.QToolBar) for action in toolbar.actions()
        ]

        self.assertIn("Open", action_texts)
        self.assertIn("Save As", action_texts)
        self.assertIn("Revert / Reload", action_texts)
        self.assertIn("About Qt", action_texts)
        window.close()

    def test_section_expansion_state_is_persisted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings_path = Path(directory) / "settings.ini"
            settings = QtCore.QSettings(str(settings_path), QtCore.QSettings.Format.IniFormat)
            config = IrteconConfig.from_text(
                "[Device1]\nName = first\n[Device2]\nName = second\n"
            )
            window = IrteconConfigEditor(ConfigEditorDocument(config), settings=settings)
            window._section_nodes["Device1"].setExpanded(False)
            window._section_nodes["Device2"].setExpanded(False)
            window._section_nodes["Device2"].setExpanded(True)
            window._refresh_tree()
            self.assertFalse(window._section_nodes["Device1"].isExpanded())
            self.assertTrue(window._section_nodes["Device2"].isExpanded())
            window.close()

            restored_settings = QtCore.QSettings(str(settings_path), QtCore.QSettings.Format.IniFormat)
            restored = IrteconConfigEditor(ConfigEditorDocument(config), settings=restored_settings)

            self.assertFalse(restored._section_nodes["Device1"].isExpanded())
            self.assertTrue(restored._section_nodes["Device2"].isExpanded())
            restored.close()

    def test_file_dialogs_use_and_update_last_config_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.ini"
            config_path.write_text("[Common]\nVersion = 2.5\n", encoding="utf-8")
            settings_path = Path(directory) / "settings.ini"
            settings = QtCore.QSettings(str(settings_path), QtCore.QSettings.Format.IniFormat)
            window = IrteconConfigEditor(ConfigEditorDocument(IrteconConfig()), settings=settings)

            with patch.object(
                QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(config_path), "INI files (*.ini)")
            ) as open_dialog:
                window.open_file()

            self.assertEqual(open_dialog.call_args.args[2], "")
            self.assertEqual(settings.value("last_config_directory"), str(config_path.parent.resolve()))

            window.close()
            restored_settings = QtCore.QSettings(str(settings_path), QtCore.QSettings.Format.IniFormat)
            new_window = IrteconConfigEditor(ConfigEditorDocument(IrteconConfig()), settings=restored_settings)
            with patch.object(
                QtWidgets.QFileDialog, "getSaveFileName", return_value=("", "")
            ) as save_dialog:
                new_window.save_as()

            self.assertEqual(save_dialog.call_args.args[2], str(config_path.parent.resolve()))
            new_window.close()


if __name__ == "__main__":
    unittest.main()
