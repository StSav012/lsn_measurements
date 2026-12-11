import re
import tempfile
import unittest
from dataclasses import fields, is_dataclass
from pathlib import Path
from unittest.mock import patch

from ic_config_parser import (
    AdvanceOffsetItem,
    ChannelItem,
    ChannelName,
    ChannelShortName,
    ChannelType,
    DependenceDirection,
    DeviceType,
    IntChannelItem,
    InternalParameterItem,
    IrteconConfig,
    MalformedIniError,
    RunApplicationItem,
    SequenceGapError,
    SourcePanelType,
    UserAddButton,
    UserButtonItem,
    UserObjectAlmaCartridgeStepItem,
    UserObjectsLoadSISItem,
    UserOptimizationCritAcceptItem,
    UserPresetChannelItem,
    UserPresetConstantItem,
    UserPresetItem,
    UserProcedureBeamPatternScanItem,
    UserProcedureFtsSpeedItem,
    UserProcedureIcItem,
    UserProcedureIcOptimizeItem,
    VirtualSourceItem,
)
from ic_config_parser.models import Common, NumberedValues, Options

CONFIGS_DIR = Path(__file__).parent / "irtecon_configs"
COMMENT_LINE = re.compile(r"^\s*(?:#|;|//)")

parse_ini_text = IrteconConfig.from_text
parse_ini_file = IrteconConfig.from_file


def _ignore_assignment_trailing_spaces(text: str) -> str:
    normalized_lines = []
    for line in text.splitlines(keepends=True):
        if "=" in line:
            content = line.rstrip("\r\n")
            line_ending = line[len(content) :]
            line = content.rstrip(" \t") + line_ending
        normalized_lines.append(line)
    return "".join(normalized_lines)


class IrteconConfigParserTest(unittest.TestCase):
    def test_section_fields_are_fixed_and_missing_sections_are_empty(self) -> None:
        config = parse_ini_text("[Common]\nVersion = 1.012\n")

        self.assertIsInstance(config, IrteconConfig)
        self.assertIsInstance(config.Common, Common)
        self.assertIsInstance(config.Options, Options)
        self.assertEqual(config.Common.Version, 1.012)
        self.assertIsNone(config.Options.Language)
        self.assertEqual(config.Channel, [])
        self.assertEqual(config.sections["Common"].Version, 1.012)

    def test_config_class_parses_text_and_files(self) -> None:
        config = IrteconConfig.from_text("[Common]\nVersion = 2.5\n")

        self.assertEqual(config.Common.Version, 2.5)
        self.assertEqual(config.serialize_ini(), "[Common]\nVersion = 2.5\n")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.ini"
            path.write_bytes("[Common]\nSampleName = тест\n".encode("cp1251"))

            file_config = IrteconConfig.from_file(path)

        self.assertEqual(file_config.Common.SampleName, "тест")
        self.assertEqual(file_config.source_encoding, "cp1251")

    def test_trailing_spaces_are_preserved_only_for_string_values(self) -> None:
        text = "[Common]\nVersion = 1.0   \nSampleName = sample   \n"

        config = parse_ini_text(text)

        self.assertEqual(config.Common.Version, 1.0)
        self.assertEqual(config.Common.SampleName, "sample   ")
        self.assertEqual(
            config.serialize_ini(),
            "[Common]\nVersion = 1.0\nSampleName = sample   \n",
        )

        config.Common.Version = 2.0
        self.assertEqual(
            config.serialize_ini(),
            "[Common]\nVersion = 2.0\nSampleName = sample   \n",
        )

    def test_labview_openvi_values_support_short_and_multiline_forms(self) -> None:
        short_value = "short.vi"
        long_value = "A" * 80 + "B" * 80 + "C" * 9
        text = (
            "[LabView]\n"
            f"OpenVI1 = {short_value}\n"
            f"OpenVI2 Line0001 = {long_value[:80]}\n"
            f"OpenVI2 Line0002 = {long_value[80:160]}\n"
            f"OpenVI2 Line0003 = {long_value[160:]}\n"
        )

        config = parse_ini_text(text)

        self.assertEqual(config.LabView.OpenVI, [short_value, long_value])
        self.assertEqual(config.serialize_ini(), text)

    def test_user_procedure_beam_pattern_scans_are_typed_items(self) -> None:
        text = (
            "[UserProcedure_BeamPattern]\n"
            "Scan1 = 7\n"
            "Scan1Points = 201\n"
            "Scan1Min = -20.0\n"
            "Scan1Max = 20.0\n"
            "Scan2 = 8\n"
            "Scan2Points = 101\n"
            "Visible = 1\n"
        )

        config = parse_ini_text(text)
        scans = config.UserProcedure_BeamPattern.Scan

        self.assertEqual(len(scans), 2)
        self.assertIsInstance(scans[0], UserProcedureBeamPatternScanItem)
        self.assertEqual(scans[0].Scan, 7)
        self.assertEqual(scans[0].Points, 201)
        self.assertEqual(scans[0].Min, -20.0)
        self.assertEqual(scans[0].Max, 20.0)
        self.assertEqual(scans[1].Scan, 8)
        self.assertEqual(scans[1].Points, 101)
        self.assertEqual(config.UserProcedure_BeamPattern.Visible, 1)
        self.assertEqual(config.serialize_ini(), text)

    def test_user_procedure_beam_pattern_scan_gaps_and_invalid_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            SequenceGapError,
            r"UserProcedure_BeamPattern\.Scan: missing \(2,\)",
        ):
            parse_ini_text("[UserProcedure_BeamPattern]\nScan1 = 7\nScan3 = 9\n")

        with self.assertRaisesRegex(
            MalformedIniError,
            r"UserProcedure_BeamPattern\.Scan1Points",
        ):
            parse_ini_text("[UserProcedure_BeamPattern]\nScan1Points = many\n")

    def test_user_optimization_criteria_are_typed_items(self) -> None:
        text = (
            "[UserOptimization1]\n"
            "CritAccept1Channel = 21\n"
            "CritAccept1UseMin = 1\n"
            "CritAccept1UseMax = 0\n"
            "CritAccept1Min = 0.1\n"
            "CritAccept1Max = 0.0\n"
            "CritAccept2Channel = 22\n"
            "CritAccept2UseMin = 1\n"
            "CritAccept2UseMax = 1\n"
            "CritAccept2Min = -0.1\n"
            "CritAccept2Max = 0.1\n"
            "CritAcceptAndOr = 1\n"
        )

        config = parse_ini_text(text)
        optimization = config.UserOptimization[0]
        criteria = optimization.CritAccept

        self.assertEqual(len(criteria), 2)
        self.assertIsInstance(criteria[0], UserOptimizationCritAcceptItem)
        self.assertEqual(criteria[0].Channel, 21)
        self.assertEqual(criteria[0].UseMin, 1)
        self.assertEqual(criteria[0].UseMax, 0)
        self.assertEqual(criteria[0].Min, 0.1)
        self.assertEqual(criteria[0].Max, 0.0)
        self.assertEqual(criteria[1].Channel, 22)
        self.assertEqual(criteria[1].Min, -0.1)
        self.assertEqual(criteria[1].Max, 0.1)
        self.assertEqual(optimization.CritAcceptAndOr, 1)
        self.assertEqual(config.serialize_ini(), text)

    def test_user_optimization_criterion_gaps_and_invalid_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            SequenceGapError,
            r"UserOptimization1\.CritAccept: missing \(2,\)",
        ):
            parse_ini_text("[UserOptimization1]\nCritAccept1Channel = 21\nCritAccept3Channel = 23\n")

        with self.assertRaisesRegex(
            MalformedIniError,
            r"UserOptimization1\.CritAccept1Max",
        ):
            parse_ini_text("[UserOptimization1]\nCritAccept1Max = high\n")

    def test_run_actions_load_graph_and_table_files_are_a_list(self) -> None:
        text = (
            '[RunActionsAtStart]\nLoadGraphAndTable1FromFile = "first.grd"\nLoadGraphAndTable2FromFile = "second.tbl"\n'
        )

        config = parse_ini_text(text)

        self.assertEqual(
            config.RunActionsAtStart.LoadGraphAndTable,
            ['"first.grd"', '"second.tbl"'],
        )
        self.assertEqual(config.serialize_ini(), text)

    def test_run_actions_load_graph_and_table_numbering_is_validated(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, r"RunActionsAtStart\.LoadGraphAndTable: missing \(2,\)"):
            parse_ini_text(
                "[RunActionsAtStart]\nLoadGraphAndTable1FromFile = first.grd\nLoadGraphAndTable3FromFile = third.grd\n"
            )

        with self.assertRaisesRegex(SequenceGapError, r"LoadGraphAndTable: invalid indices \(0,\)"):
            parse_ini_text("[RunActionsAtStart]\nLoadGraphAndTable0FromFile = first.grd\n")

    def test_short_device_comment_continuation_collapses_to_comment_key(self) -> None:
        config = parse_ini_text("[Device1]\nComment Line0001 = first\nComment Line0002 = second\n")

        self.assertEqual(config.Device[0].Comment, "firstsecond")
        self.assertEqual(config.serialize_ini(), "[Device1]\nComment = firstsecond\n")

    def test_all_string_parameters_support_continuation_and_long_value_serialization(self) -> None:
        value = "A" * 80 + "B" * 13
        text = f"[Device1]\nName Line0001 = {value[:80]}\nName Line0002 = {value[80:]}\n"

        config = parse_ini_text(text)

        self.assertEqual(config.Device[0].Name, value)
        config.Device[0].Name = "C" * 81
        self.assertEqual(
            config.serialize_ini(),
            f"[Device1]\nName Line0001 = {'C' * 80}\nName Line0002 = C\n",
        )

    def test_nested_string_fields_support_continuation(self) -> None:
        value = "A" * 80 + "B" * 13
        config = parse_ini_text(
            f"[RunApplication]\nRun1Command Line0001 = {value[:80]}\nRun1Command Line0002 = {value[80:]}\n"
        )

        self.assertEqual(config.RunApplication.Run[0].Command, value)

    def test_non_string_fields_cannot_use_continuation_keys(self) -> None:
        with self.assertRaisesRegex(MalformedIniError, "Unsupported key 'Address Line0001'"):
            parse_ini_text("[Device1]\nAddress Line0001 = 123\n")

    def test_labview_openvi_serialization_splits_long_values_at_80_characters(self) -> None:
        short_value = "short.vi"
        boundary_value = "Z" * 80
        long_value = "A" * 80 + "B" * 80 + "C" * 9
        config = IrteconConfig()
        config.LabView.OpenVI = [long_value, boundary_value, short_value]

        self.assertEqual(
            config.serialize_ini(),
            "[LabView]\n"
            f"OpenVI1 Line0001 = {long_value[:80]}\n"
            f"OpenVI1 Line0002 = {long_value[80:160]}\n"
            f"OpenVI1 Line0003 = {long_value[160:]}\n"
            f"OpenVI2 = {boundary_value}\n"
            f"OpenVI3 = {short_value}\n",
        )

    def test_labview_openvi_accepts_underscore_line_separator(self) -> None:
        value = "A" * 81
        text = f"[LabView]\nOpenVI1_Line0001 = {value[:80]}\nOpenVI1_Line0002 = {value[80:]}\n"

        config = parse_ini_text(text)

        self.assertEqual(config.LabView.OpenVI, [value])
        self.assertEqual(config.serialize_ini(), text)

    def test_labview_openvi_line_gaps_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, r"LabView\.OpenVI1\.Line: missing \(2,\)"):
            parse_ini_text(f"[LabView]\nOpenVI1 Line0001 = {'A' * 80}\nOpenVI1 Line0003 = C\n")
        with self.assertRaisesRegex(SequenceGapError, r"LabView\.OpenVI: missing \(2,\)"):
            parse_ini_text("[LabView]\nOpenVI1 = first.vi\nOpenVI3 Line0001 = second.vi\n")

    def test_labview_openvi_changed_long_value_uses_short_key(self) -> None:
        config = parse_ini_text(f"[LabView]\nOpenVI1 Line0001 = {'A' * 80}\nOpenVI1 Line0002 = {'B' * 20}\n")
        config.LabView.OpenVI[0] = "short.vi"

        self.assertEqual(config.serialize_ini(), "[LabView]\nOpenVI1 = short.vi\n")

    def test_section_keys_are_declared_dataclass_fields(self) -> None:
        field_names = {item.name for item in fields(Common)}

        self.assertIn("Version", field_names)
        self.assertEqual(Common(Version=1.012).Version, 1.012)
        with self.assertRaises(TypeError):
            Common(UnknownKey="not allowed")

        with self.assertRaisesRegex(MalformedIniError, "Unsupported key 'UnknownKey'"):
            parse_ini_text("[Common]\nUnknownKey = not allowed\n")

    def test_numbered_key_fields_are_declared_on_sequence_items(self) -> None:
        field_names = {item.name for item in fields(NumberedValues)}

        self.assertIn("Source", field_names)
        config = parse_ini_text("[UserCycleScheme1]\n1Source = 2\n")
        self.assertEqual(config.UserCycleScheme[0].numbered_values[0].Source, 2)

    def test_rs232_com_keys_are_parsed_as_typed_items(self) -> None:
        text = "[INTERFACE_RS232]\nCom1Port = 3\nCom1Time = 1.25\nCom2Port = 4\nCom2Time = 2.5\n"

        config = parse_ini_text(text)

        self.assertEqual(len(config.INTERFACE_RS232.Com), 2)
        self.assertIsInstance(config.INTERFACE_RS232.Com[0], config.INTERFACE_RS232.ComItem)
        self.assertEqual(config.INTERFACE_RS232.Com[0].Port, 3)
        self.assertEqual(config.INTERFACE_RS232.Com[0].Time, 1.25)
        self.assertEqual(config.INTERFACE_RS232.Com[1].Port, 4)
        self.assertEqual(config.INTERFACE_RS232.Com[1].Time, 2.5)
        self.assertEqual(config.serialize_ini(), text)

    def test_rs232_com_numbering_gaps_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, "INTERFACE_RS232.Com: missing \\(2,\\)"):
            parse_ini_text("[INTERFACE_RS232]\nCom1Port = 3\nCom3Port = 5\n")

    def test_rs232_com_values_must_match_their_declared_types(self) -> None:
        with self.assertRaisesRegex(MalformedIniError, r"INTERFACE_RS232\.Com1Port"):
            parse_ini_text("[INTERFACE_RS232]\nCom1Port = not-an-integer\n")

    def test_device_dio_ports_and_lines_are_typed_items(self) -> None:
        text = (
            "[Device1]\nDioPort0Lines = 8\nDioPort0Directions = 1\n"
            "DioPort0Handshakings = 0\nDioPort0Line0Direction = 1\n"
            "DioPort0Line2Direction = 0\nDioPort1Lines = 4\n"
            "DioPort1Line1Direction = 1\n"
        )

        config = parse_ini_text(text)
        device = config.Device[0]

        self.assertEqual(len(device.DioPort), 2)
        self.assertEqual(device.DioPort[0].Lines, 8)
        self.assertEqual(device.DioPort[0].Directions, 1)
        self.assertEqual(device.DioPort[0].Handshakings, 0)
        self.assertEqual(device.DioPort[0].Line[0].Direction, 1)
        self.assertIsNone(device.DioPort[0].Line[1].Direction)
        self.assertEqual(device.DioPort[0].Line[2].Direction, 0)
        self.assertEqual(device.DioPort[1].Line[1].Direction, 1)
        self.assertEqual(config.serialize_ini(), text)

    def test_device_dio_port_gaps_and_invalid_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, r"Device1\.DioPort: missing \(1,\)"):
            parse_ini_text("[Device1]\nDioPort0Lines = 8\nDioPort2Lines = 4\n")

        with self.assertRaisesRegex(MalformedIniError, r"Device1\.DioPort0Line0Direction"):
            parse_ini_text("[Device1]\nDioPort0Line0Direction = inward\n")

    def test_device_comment_lines_are_joined_into_one_string(self) -> None:
        first_line = "A" * 80
        second_line = "B" * 12
        text = f"[Device1]\nComment Line0001 = {first_line}\nComment Line0002 = {second_line}\n"

        config = parse_ini_text(text)

        self.assertEqual(config.Device[0].Comment, first_line + second_line)
        self.assertEqual(config.serialize_ini(), text)

        config.Device[0].Comment = "short comment"
        self.assertEqual(config.serialize_ini(), "[Device1]\nComment = short comment\n")

    def test_all_string_parameters_support_line_continuations(self) -> None:
        common_value = "C" * 81
        nested_value = "N" * 80 + "nested"
        text = (
            "[Common]\n"
            f"SampleName Line0001 = {common_value[:80]}\n"
            f"SampleName Line0002 = {common_value[80:]}\n"
            "[RunApplication]\n"
            f"Run1Name Line0001 = {nested_value[:80]}\n"
            f"Run1Name Line0002 = {nested_value[80:]}\n"
        )

        config = parse_ini_text(text)

        self.assertEqual(config.Common.SampleName, common_value)
        self.assertEqual(config.RunApplication.Run[0].Name, nested_value)
        self.assertEqual(config.serialize_ini(), text)

    def test_all_string_parameters_are_split_at_80_characters(self) -> None:
        value = "S" * 80 + "T"
        config = IrteconConfig()
        config.Common.SampleName = value

        self.assertEqual(
            config.serialize_ini(),
            f"[Common]\nSampleName Line0001 = {value[:80]}\nSampleName Line0002 = {value[80:]}\n",
        )

    def test_string_line_gaps_and_non_string_continuations_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, r"missing \(2,\)"):
            parse_ini_text("[Device1]\nComment Line0001 = First\nComment Line0003 = Third\n")

        with self.assertRaises(MalformedIniError):
            parse_ini_text("[Common]\nVersion Line0001 = 1\n")

    def test_advance_offsets_item_keys_are_parsed_as_typed_items(self) -> None:
        text = (
            "[AdvanceOffsets]\nItem1Name = Junction A\nItem1Scan = 1\n"
            "Item1ScanRange = 0.001\nItem1ScanPoints = 201\n"
            "Item1ChannelVoltage = 4\nItem1ChannelCurrent = 5\n"
            "Item2Name = Junction B\nItem2Scan = 2\n"
            "Item2ChannelVoltage = 6\nItem2ChannelCurrent = 7\n"
        )

        config = parse_ini_text(text)

        self.assertEqual(len(config.AdvanceOffsets.Item), 2)
        self.assertIsInstance(config.AdvanceOffsets.Item[0], AdvanceOffsetItem)
        self.assertEqual(config.AdvanceOffsets.Item[0].Name, "Junction A")
        self.assertEqual(config.AdvanceOffsets.Item[0].Scan, 1)
        self.assertEqual(config.AdvanceOffsets.Item[0].ScanRange, 0.001)
        self.assertEqual(config.AdvanceOffsets.Item[0].ScanPoints, 201)
        self.assertEqual(config.AdvanceOffsets.Item[0].ChannelVoltage, 4)
        self.assertEqual(config.AdvanceOffsets.Item[0].ChannelCurrent, 5)
        self.assertEqual(config.AdvanceOffsets.Item[1].Name, "Junction B")
        self.assertEqual(config.AdvanceOffsets.Item[1].Scan, 2)
        self.assertEqual(config.AdvanceOffsets.Item[1].ScanRange, None)
        self.assertEqual(config.serialize_ini(), text)

    def test_advance_offsets_item_numbering_gaps_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, "AdvanceOffsets.Item: missing \\(2,\\)"):
            parse_ini_text("[AdvanceOffsets]\nItem1Name = Junction A\nItem3Name = Junction C\n")

    def test_advance_offsets_item_values_must_match_their_declared_types(self) -> None:
        with self.assertRaisesRegex(MalformedIniError, r"AdvanceOffsets\.Item1ScanRange"):
            parse_ini_text("[AdvanceOffsets]\nItem1ScanRange = not-a-float\n")

    def test_channel_numbered_items_are_parsed_as_typed_items(self) -> None:
        text = (
            "[Device1]\nInternalParameter1Name = Mode\nInternalParameter1Data = automatic\n"
            "InternalParameter1Type = 2\nInternalParameter1Use = 1\n"
            "[Channel1]\nItem1Name = First\nItem1Value = 10\n"
            "Item2Name = Second\nItem2Value = 20\n"
            "InternalParameter1Name = Gain\nInternalParameter1Data = 1.5\n"
            "InternalParameter1Use = 1\nInternalParameter2Name = Offset\n"
            "InternalParameter2Data = 12\n"
        )

        config = parse_ini_text(text)

        self.assertIsInstance(config.Channel[0].Item[0], ChannelItem)
        self.assertEqual(config.Channel[0].Item[0].Name, "First")
        self.assertEqual(config.Channel[0].Item[0].Value, 10)
        self.assertEqual(config.Channel[0].Item[1].Name, "Second")
        self.assertEqual(config.Channel[0].Item[1].Value, 20)
        self.assertEqual(config.Channel[0].InternalParameter[0].Name, "Gain")
        self.assertIsInstance(config.Channel[0].InternalParameter[0], InternalParameterItem)
        self.assertEqual(config.Channel[0].InternalParameter[0].Data, 1.5)
        self.assertEqual(config.Channel[0].InternalParameter[0].Use, 1)
        self.assertEqual(config.Device[0].InternalParameter[0].Data, "automatic")
        self.assertEqual(config.Device[0].InternalParameter[0].Type, 2)
        self.assertEqual(config.Device[0].InternalParameter[0].Use, 1)
        self.assertIs(type(config.Channel[0].InternalParameter[0]), type(config.Device[0].InternalParameter[0]))
        self.assertEqual(config.serialize_ini(), text)

    def test_user_procedure_and_sis_keys_are_parsed_as_typed_items(self) -> None:
        text = (
            "[UserProcedure_Ic]\nItem1Name = SIS junction\nItem1InternalScan = 1\n"
            "Item1ExternalCycle = 3\nItem1AnalysedChannel = 7\nItem1ChannelX = 11\n"
            "Item1ChannelY = 8\nItem2Name = HM junction\nItem2InternalScan = 2\n"
            "[UserProcedure_IcOptimize]\nItem1Name = SIS optimize\nItem1ScanCL = 1\n"
            "Item1ScanCLmin = -0.002\nItem1ScanCLmax = 0.003\nItem1ScanCLpoints = 21\n"
            "Item1ScanIVC = 1\nItem1ScanIVCmin = -0.001\nItem1ScanIVCmax = 0.001\n"
            "Item1ScanIVCpoints = 31\nItem1GetCurrent = 1\nItem1GetMeasure = 2\n"
            "Item1GetVoltage = 3\nItem2Name = FFO optimize\nItem2ScanIVC = 1\n"
            "[UserObjectsLoad]\nSIS1_Current = 7\nSIS1_Graph = 2\nSIS1_Voltage = 6\n"
            "SIS1_WorkVoltage = 0.0025\nSIS2_Graph = 3\nSIS2_WorkVoltage = 0.004\n"
        )

        config = parse_ini_text(text)

        self.assertIsInstance(config.UserProcedure_Ic.Item[0], UserProcedureIcItem)
        self.assertEqual(config.UserProcedure_Ic.Item[0].Name, "SIS junction")
        self.assertEqual(config.UserProcedure_Ic.Item[0].AnalysedChannel, 7)
        self.assertEqual(config.UserProcedure_Ic.Item[0].InternalScan, 1)
        self.assertEqual(config.UserProcedure_Ic.Item[1].Name, "HM junction")
        self.assertIsInstance(config.UserProcedure_IcOptimize.Item[0], UserProcedureIcOptimizeItem)
        self.assertEqual(config.UserProcedure_IcOptimize.Item[0].ScanCLmin, -0.002)
        self.assertEqual(config.UserProcedure_IcOptimize.Item[0].ScanCLpoints, 21)
        self.assertEqual(config.UserProcedure_IcOptimize.Item[0].GetVoltage, 3)
        self.assertEqual(config.UserProcedure_IcOptimize.Item[1].Name, "FFO optimize")
        self.assertIsInstance(config.UserObjectsLoad.SIS[0], UserObjectsLoadSISItem)
        self.assertEqual(config.UserObjectsLoad.SIS[0].Current, 7)
        self.assertEqual(config.UserObjectsLoad.SIS[0].WorkVoltage, 0.0025)
        self.assertEqual(config.UserObjectsLoad.SIS[1].Graph, 3)
        self.assertEqual(config.UserObjectsLoad.SIS[1].WorkVoltage, 0.004)
        self.assertEqual(config.serialize_ini(), text)

    def test_user_procedure_fts_speeds_are_typed_items(self) -> None:
        text = "[UserProcedure_Fts]\nSpeed = 10\nSpeed1Name = 500\nSpeed1 = 500.\nSpeed2Name = 300\nSpeed2 = 300.\n"

        config = parse_ini_text(text)
        procedure = config.UserProcedure_Fts

        self.assertEqual(procedure.SpeedValue, 10)
        self.assertEqual(len(procedure.Speed), 2)
        self.assertIsInstance(procedure.Speed[0], UserProcedureFtsSpeedItem)
        self.assertEqual(
            [(item.Speed, item.Name) for item in procedure.Speed],
            [(500.0, 500), (300.0, 300)],
        )
        self.assertEqual(config.serialize_ini(), text)

    def test_user_procedure_fts_speed_gaps_and_invalid_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, r"UserProcedure_Fts\.Speed: missing \(2,\)"):
            parse_ini_text("[UserProcedure_Fts]\nSpeed1 = 500\nSpeed3 = 100\n")

        for text, key in (
            ("[UserProcedure_Fts]\nSpeed1 = too-fast\n", "Speed1"),
            ("[UserProcedure_Fts]\nSpeed1Name = unnamed\n", "Speed1Name"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(MalformedIniError, rf"UserProcedure_Fts\.{key}"):
                parse_ini_text(text)

    def test_user_procedure_and_sis_item_gaps_are_rejected(self) -> None:
        for text, message in (
            ("[UserProcedure_Ic]\nItem1Name = First\nItem3Name = Third\n", "UserProcedure_Ic.Item: missing \\(2,\\)"),
            (
                "[UserProcedure_IcOptimize]\nItem1Name = First\nItem3Name = Third\n",
                "UserProcedure_IcOptimize.Item: missing \\(2,\\)",
            ),
            ("[UserObjectsLoad]\nSIS1_Current = 1\nSIS3_Current = 3\n", "UserObjectsLoad.SIS: missing \\(2,\\)"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(SequenceGapError, message):
                parse_ini_text(text)

    def test_user_procedure_and_sis_item_values_must_match_declared_types(self) -> None:
        for text, message in (
            ("[UserProcedure_Ic]\nItem1ChannelX = invalid\n", r"UserProcedure_Ic\.Item1ChannelX"),
            (
                "[UserProcedure_IcOptimize]\nItem1ScanCLmax = invalid\n",
                r"UserProcedure_IcOptimize\.Item1ScanCLmax",
            ),
            ("[UserObjectsLoad]\nSIS1_WorkVoltage = invalid\n", r"UserObjectsLoad\.SIS1_WorkVoltage"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(MalformedIniError, message):
                parse_ini_text(text)

    def test_channel_numbered_item_gaps_are_rejected(self) -> None:
        for text, message in (
            ("[Channel1]\nItem1Name = First\nItem3Name = Third\n", "Channel1.Item: missing \\(2,\\)"),
            (
                "[Channel1]\nInternalParameter1Name = First\nInternalParameter3Name = Third\n",
                "Channel1.InternalParameter: missing \\(2,\\)",
            ),
            (
                "[Device1]\nInternalParameter1Name = First\nInternalParameter3Name = Third\n",
                "Device1.InternalParameter: missing \\(2,\\)",
            ),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(SequenceGapError, message):
                parse_ini_text(text)

    def test_channel_numbered_item_values_must_match_their_declared_types(self) -> None:
        for text, key in (
            ("[Channel1]\nItem1Value = not-an-integer\n", "Channel1.Item1Value"),
            ("[Device1]\nInternalParameter1Type = not-an-integer\n", "Device1.InternalParameter1Type"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(MalformedIniError, key):
                parse_ini_text(text)

    def test_user_test_channels_are_parsed_as_a_numbered_value_sequence(self) -> None:
        config = parse_ini_text("[UserTestChannels]\nAddChannel1 = 12\nAddChannel2 = 13\n")

        self.assertEqual(config.UserTestChannels.AddChannel, [12, 13])
        self.assertEqual(
            config.serialize_ini(),
            "[UserTestChannels]\nAddChannel1 = 12\nAddChannel2 = 13\n",
        )
        out_of_order = parse_ini_text("[UserTestChannels]\nAddChannel2 = 13\nAddChannel1 = 12\n")
        self.assertEqual(out_of_order.UserTestChannels.AddChannel, [12, 13])

        with self.assertRaisesRegex(SequenceGapError, "UserTestChannels.AddChannel: missing \\(2,\\)"):
            parse_ini_text("[UserTestChannels]\nAddChannel1 = 12\nAddChannel3 = 14\n")

    def test_trailing_numbered_keys_are_parsed_as_sequences(self) -> None:
        text = (
            "[UserSourceList]\nAddSource1 = 10\nAddSource2 = 11\n"
            "SourcePlace1 = 3\nSourcePlace2 = 4\n"
            "[UserLists]\nFile1 = a.lst\nFile2 = b.lst\nName1 = A\nName2 = B\n"
            "[UserFunctions]\nComment1 = first\nComment2 = second\n"
            "Name1 = fn1\nName2 = fn2\nText1 = x + 1\nText2 = x + 2\n"
            "[UserFastChannels]\nAddChannel1 = 4\nAddChannel2 = 5\n"
            "[UserChannelList]\nAddChannel1 = 6\nAddChannel2 = 7\n"
            "[SetInitinalStateOrder]\nAddChannel1 = 8\nAddChannel2 = 9\n"
            "[Scripts]\nAddScript1 = scriptA\nAddScript2 = scriptB\n"
            "Group1 = groupA\nGroup2 = groupB\nLib1 = libA\nLib2 = libB\n"
            "[Macros]\nAddMacro1 = macroA\nAddMacro2 = macroB\n"
            "[Email]\nToUser1 = userA\nToUser2 = userB\n"
            "[Comment]\nLine1 = lineA\nLine2 = lineB\n"
        )

        config = parse_ini_text(text)

        self.assertEqual(config.UserSourceList.AddSource, [10, 11])
        self.assertEqual(config.UserSourceList.SourcePlace, [3, 4])
        self.assertEqual(config.UserLists.File, ["a.lst", "b.lst"])
        self.assertEqual(config.UserLists.Name, ["A", "B"])
        self.assertEqual(
            [(item.Comment, item.Name, item.Text) for item in config.UserFunctions.Function],
            [("first", "fn1", "x + 1"), ("second", "fn2", "x + 2")],
        )
        self.assertEqual(config.UserFastChannels.AddChannel, [4, 5])
        self.assertEqual(config.UserChannelList.AddChannel, [6, 7])
        self.assertEqual(config.SetInitinalStateOrder.AddChannel, [8, 9])
        self.assertEqual(config.Scripts.AddScript, ["scriptA", "scriptB"])
        self.assertEqual(config.Scripts.Group, ["groupA", "groupB"])
        self.assertEqual(config.Scripts.Lib, ["libA", "libB"])
        self.assertEqual(config.Macros.AddMacro, ["macroA", "macroB"])
        self.assertEqual(config.Email.ToUser, ["userA", "userB"])
        self.assertEqual(config.Comment.Line, ["lineA", "lineB"])
        self.assertEqual(config.serialize_ini(), text)

        with self.assertRaisesRegex(SequenceGapError, "Email.ToUser: invalid indices \\(0,\\)"):
            parse_ini_text("[Email]\nToUser0 = All users in the list\n")

    def test_user_constants_and_functions_are_typed_items(self) -> None:
        text = (
            "[UserConstants]\nID1 = bandwidth\nName1 = Bandwidth\nValue1 = 5.5e9\n"
            "ID2 = resistance\nFormula2 = x * 2\n"
            "[UserFunctions]\nComment1 = first function\nName1 = fn1\nText1 = x + 1\n"
            "Name2 = fn2\nText2 = x * 2\n"
        )

        config = parse_ini_text(text)

        self.assertTrue(is_dataclass(config.UserConstants.Constant[0]))
        self.assertEqual(
            (
                config.UserConstants.Constant[0].ID,
                config.UserConstants.Constant[0].Name,
                config.UserConstants.Constant[0].Value,
                config.UserConstants.Constant[0].Formula,
            ),
            ("bandwidth", "Bandwidth", 5.5e9, None),
        )
        self.assertEqual(
            (
                config.UserConstants.Constant[1].ID,
                config.UserConstants.Constant[1].Name,
                config.UserConstants.Constant[1].Value,
                config.UserConstants.Constant[1].Formula,
            ),
            ("resistance", None, None, "x * 2"),
        )
        self.assertTrue(is_dataclass(config.UserFunctions.Function[0]))
        self.assertEqual(
            (
                config.UserFunctions.Function[0].Name,
                config.UserFunctions.Function[0].Text,
                config.UserFunctions.Function[0].Comment,
            ),
            ("fn1", "x + 1", "first function"),
        )
        self.assertEqual(
            (
                config.UserFunctions.Function[1].Name,
                config.UserFunctions.Function[1].Text,
                config.UserFunctions.Function[1].Comment,
            ),
            ("fn2", "x * 2", None),
        )
        self.assertEqual(config.serialize_ini(), text)

        with self.assertRaisesRegex(SequenceGapError, r"UserConstants\.Constant: missing \(2,\)"):
            parse_ini_text("[UserConstants]\nID1 = first\nValue3 = 3.0\n")
        with self.assertRaisesRegex(SequenceGapError, r"UserFunctions\.Function: missing \(2,\)"):
            parse_ini_text("[UserFunctions]\nName1 = first\nText3 = third\n")
        with self.assertRaisesRegex(MalformedIniError, r"UserConstants\.Value1"):
            parse_ini_text("[UserConstants]\nID1 = first\nValue1 = not-a-number\n")

    def test_user_presets_are_typed_nested_items(self) -> None:
        text = (
            "[UserPresets]\nIndexDefault = 1\nPS1Name = First preset\n"
            "PS1Channel1 = 3\nPS1Channel1SetMin = -0.005\n"
            "PS1Channel1SetMax = 0.005\nPS1Channel1SetPoints = 251\n"
            "PS1Channel2 = 5\nPS1Channel2RestMax = 0.007\n"
            "PS1Channel2JunctionWorkPoint = 0.0035\n"
            "PS1Constant1Name = V cold\nPS1Constant1Data = 0.0045\n"
            "PS1Constant2Name = V hot\nPS1Constant2Data = 0.007\n"
            "PS1BwoFile = calibration.bwo\nPS2Name = Second preset\n"
            "PS2RunScriptFile = startup.scr\n"
        )

        config = parse_ini_text(text)
        presets = config.UserPresets.PS

        self.assertEqual(len(presets), 2)
        self.assertIsInstance(presets[0], UserPresetItem)
        self.assertEqual(presets[0].Name, "First preset")
        self.assertEqual(len(presets[0].Channel), 2)
        self.assertIsInstance(presets[0].Channel[0], UserPresetChannelItem)
        self.assertEqual(
            (
                presets[0].Channel[0].Channel,
                presets[0].Channel[0].SetMin,
                presets[0].Channel[0].SetMax,
                presets[0].Channel[0].SetPoints,
            ),
            (3, -0.005, 0.005, 251),
        )
        self.assertEqual(
            (presets[0].Channel[1].Channel, presets[0].Channel[1].RestMax, presets[0].Channel[1].JunctionWorkPoint),
            (5, 0.007, 0.0035),
        )
        self.assertIsInstance(presets[0].Constant[0], UserPresetConstantItem)
        self.assertEqual(
            [(item.Name, item.Data) for item in presets[0].Constant],
            [("V cold", 0.0045), ("V hot", 0.007)],
        )
        self.assertEqual(presets[0].BwoFile, "calibration.bwo")
        self.assertEqual(presets[1].RunScriptFile, "startup.scr")
        self.assertEqual(config.serialize_ini(), text)

    def test_user_preset_sequences_and_values_are_validated(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, r"UserPresets\.PS: missing \(2,\)"):
            parse_ini_text("[UserPresets]\nPS1Name = first\nPS3Name = third\n")

        with self.assertRaisesRegex(SequenceGapError, r"UserPresets\.PS1\.Channel: missing \(2,\)"):
            parse_ini_text("[UserPresets]\nPS1Channel1 = 1\nPS1Channel3 = 3\n")

        with self.assertRaisesRegex(SequenceGapError, r"UserPresets\.PS1\.Constant: missing \(2,\)"):
            parse_ini_text("[UserPresets]\nPS1Constant1Name = first\nPS1Constant3Name = third\n")

        with self.assertRaisesRegex(MalformedIniError, r"UserPresets\.PS1Channel1SetMin"):
            parse_ini_text("[UserPresets]\nPS1Channel1SetMin = not-a-number\n")

    def test_user_table_columns_are_typed_items(self) -> None:
        text = (
            "[UserTable1]\nTitle = Table\nColumn1 = 7\nColumn1Format = 65522\n"
            "Column1Precision = 3\nColumn2 = 8\nColumn2Format = 65520\nColumn2Precision = 2\n"
        )

        config = parse_ini_text(text)
        table = config.UserTable[0]

        self.assertEqual(len(table.Column), 2)
        self.assertEqual(table.Column[0].Channel, 7)
        self.assertEqual(table.Column[0].Format, 65522)
        self.assertEqual(table.Column[0].Precision, 3)
        self.assertEqual(table.Column[1].Channel, 8)
        self.assertEqual(table.Column[1].Format, 65520)
        self.assertEqual(table.Column[1].Precision, 2)
        self.assertEqual(config.serialize_ini(), text)

    def test_user_object_and_channel_numbered_keys_are_typed_sequences(self) -> None:
        text = (
            "[UserObject_ApexReceiver]\nDevice_Switch1 = 6\nDevice_Switch2 = 7\n"
            "[UserObject_AlmaCartridge]\nChannelGetIF1 = 39\nChannelGetIF2 = 38\n"
            "Step1Vmin = 0.0022\nStep1Points = 61\nStep2Points = 51\nStep2Vmin = 0.0015\n"
            "[Channel1]\nDependence1 = MONOTONIC_UP\nDependence2 = MONOTONIC_LIN_UP\n"
            "DependenceType = MONOTONIC_DOWN\nNeedMeasure1 = 8\nNeedMeasure2 = 9\n"
            "VirtualSource1 = 3\nVirtualSource1Min = -0.01\nVirtualSource1Max = 0.01\n"
            "VirtualSource2 = 5\n"
        )

        config = parse_ini_text(text)
        apex_receiver = config.UserObject_ApexReceiver
        alma_cartridge = config.UserObject_AlmaCartridge
        channel = config.Channel[0]

        self.assertEqual(apex_receiver.Device_Switch, [6, 7])
        self.assertEqual(alma_cartridge.ChannelGetIF, [39, 38])
        self.assertEqual(
            [(item.Points, item.Vmin) for item in alma_cartridge.Step],
            [(61, 0.0022), (51, 0.0015)],
        )
        self.assertIsInstance(alma_cartridge.Step[0], UserObjectAlmaCartridgeStepItem)
        self.assertEqual(channel.Dependence, [DependenceDirection.MONOTONIC_UP, DependenceDirection.MONOTONIC_LIN_UP])
        self.assertEqual(channel.DependenceType, DependenceDirection.MONOTONIC_DOWN)
        self.assertEqual(channel.NeedMeasure, [8, 9])
        self.assertEqual(
            [(item.Channel, item.Min, item.Max) for item in channel.VirtualSource],
            [(3, -0.01, 0.01), (5, None, None)],
        )
        self.assertIsInstance(channel.VirtualSource[0], VirtualSourceItem)
        self.assertEqual(config.serialize_ini(), text)

    def test_user_object_and_channel_sequences_reject_gaps_and_invalid_values(self) -> None:
        malformed_sequences = (
            ("[UserObject_ApexReceiver]\nDevice_Switch1 = 1\nDevice_Switch3 = 3\n", "Device_Switch"),
            ("[UserObject_AlmaCartridge]\nChannelGetIF1 = 1\nChannelGetIF3 = 3\n", "ChannelGetIF"),
            ("[UserObject_AlmaCartridge]\nStep1Points = 1\nStep3Points = 3\n", "Step"),
            ("[Channel1]\nDependence1 = MONOTONIC_UP\nDependence3 = MONOTONIC_UP\n", "Dependence"),
            ("[Channel1]\nNeedMeasure1 = 1\nNeedMeasure3 = 3\n", "NeedMeasure"),
            ("[Channel1]\nVirtualSource1 = 1\nVirtualSource3 = 3\n", "VirtualSource"),
        )
        for text, sequence in malformed_sequences:
            with (
                self.subTest(sequence=sequence),
                self.assertRaisesRegex(
                    SequenceGapError,
                    rf"{sequence}: missing \(2,\)",
                ),
            ):
                parse_ini_text(text)

        for text, key in (
            ("[UserObject_ApexReceiver]\nDevice_Switch1 = channel\n", "Device_Switch1"),
            ("[UserObject_AlmaCartridge]\nStep1Points = many\n", "Step1Points"),
            ("[Channel1]\nDependence1 = NOT_A_DEPENDENCE\n", "Dependence1"),
            ("[Channel1]\nVirtualSource1Min = unknown\n", "VirtualSource1Min"),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(MalformedIniError, key):
                parse_ini_text(text)

    def test_user_table_column_gaps_and_invalid_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, "UserTable1.Column: missing \\(2,\\)"):
            parse_ini_text("[UserTable1]\nColumn1 = 7\nColumn3 = 9\n")

        with self.assertRaisesRegex(MalformedIniError, r"UserTable1\.Column1"):
            parse_ini_text("[UserTable1]\nColumn1 = channel\n")

    def test_unit_internal_channels_are_typed_items(self) -> None:
        text = (
            "[Unit1]\nIntChannel1 = 14\nIntChannel1Filter = 10\n"
            "IntChannel1HardMax = 3500.5\nIntChannel1HardMin = -1000.25\n"
            "IntChannel2 = 15\nIntChannel2HardMax = 3500\n"
        )

        config = parse_ini_text(text)
        unit = config.Unit[0]

        self.assertEqual(len(unit.IntChannel), 2)
        self.assertIsInstance(unit.IntChannel[0], IntChannelItem)
        self.assertEqual(unit.IntChannel[0].Channel, 14)
        self.assertEqual(unit.IntChannel[0].Filter, 10)
        self.assertEqual(unit.IntChannel[0].HardMax, 3500.5)
        self.assertEqual(unit.IntChannel[0].HardMin, -1000.25)
        self.assertEqual(unit.IntChannel[1].Channel, 15)
        self.assertEqual(unit.IntChannel[1].HardMax, 3500)
        self.assertEqual(config.serialize_ini(), text)

    def test_unit_internal_channel_gaps_and_invalid_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, "Unit1.IntChannel: missing \\(2,\\)"):
            parse_ini_text("[Unit1]\nIntChannel1 = 14\nIntChannel3 = 16\n")

        with self.assertRaisesRegex(MalformedIniError, r"Unit1\.IntChannel1Filter"):
            parse_ini_text("[Unit1]\nIntChannel1Filter = not-an-integer\n")

        with self.assertRaisesRegex(MalformedIniError, r"Unit1\.IntChannel1HardMax"):
            parse_ini_text("[Unit1]\nIntChannel1HardMax = not-a-number\n")

    def test_unit_internal_parameters_are_typed_items(self) -> None:
        text = "[Unit1]\nInternalParameter1Data = 10\nInternalParameter2Data = 20\n"

        config = parse_ini_text(text)
        unit = config.Unit[0]

        self.assertEqual(len(unit.InternalParameter), 2)
        self.assertIsInstance(unit.InternalParameter[0], InternalParameterItem)
        self.assertEqual(unit.InternalParameter[0].Data, 10)
        self.assertEqual(unit.InternalParameter[1].Data, 20)
        self.assertEqual(config.serialize_ini(), text)

    def test_unit_internal_parameter_gaps_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, "Unit1.InternalParameter: missing \\(2,\\)"):
            parse_ini_text("[Unit1]\nInternalParameter1Data = 10\nInternalParameter3Data = 30\n")

    def test_unit_monitor_and_range_keys_are_typed_items(self) -> None:
        text = (
            "[Unit1]\nMonitorI = 5\nMonitorV = 10\n"
            "MonitorI1Name = 1\nMonitorI1Scale = 1\nMonitorI2Name = 2\nMonitorI2Scale = 2\n"
            "MonitorV1Name = 1\nMonitorV1Scale = 1\n"
            "RangeI1Name = 0.2 mA\nRangeI1Scale = 0.0002\n"
            "RangeV1Name = 5 mV\nRangeV1Scale = 0.005\n"
            "Range1Name = 20 mA\nRange1Scale = 0.02\nRange1Gain = 10.0\n"
            "Range1MeasRes = 50.0\nRange1Filter = 7.0\n"
        )

        config = parse_ini_text(text)
        unit = config.Unit[0]

        self.assertEqual(unit.MonitorIValue, 5)
        self.assertEqual(unit.MonitorVValue, 10)
        self.assertEqual(len(unit.MonitorI), 2)
        self.assertTrue(is_dataclass(unit.MonitorI[0]))
        self.assertEqual((unit.MonitorI[1].Name, unit.MonitorI[1].Scale), (2, 2))
        self.assertEqual((unit.MonitorV[0].Name, unit.MonitorV[0].Scale), (1, 1))
        self.assertEqual((unit.RangeI[0].Name, unit.RangeI[0].Scale), ("0.2 mA", 0.0002))
        self.assertEqual((unit.RangeV[0].Name, unit.RangeV[0].Scale), ("5 mV", 0.005))
        self.assertEqual(
            (
                unit.Range[0].Name,
                unit.Range[0].Scale,
                unit.Range[0].Gain,
                unit.Range[0].MeasRes,
                unit.Range[0].Filter,
            ),
            ("20 mA", 0.02, 10.0, 50.0, 7.0),
        )
        self.assertEqual(config.serialize_ini(), text)

    def test_unit_monitor_and_range_item_gaps_are_rejected(self) -> None:
        for key in ("MonitorI", "MonitorV", "RangeI", "RangeV", "Range"):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(
                    SequenceGapError,
                    rf"Unit1\.{key}: missing \(2,\)",
                ),
            ):
                parse_ini_text(f"[Unit1]\n{key}1Name = 1\n{key}3Name = 3\n")

    def test_user_buttons_are_typed_sequences(self) -> None:
        text = (
            "[UserButtonsPanel]\n"
            "AddButton1 = APEX_RECEIVER\nAddButton2 = APEX_RECEIVER\n"
            "Button1 = 12\nButton1Label = SIS bias\n"
            "Button2 = OFFSETS\nButton2Label = Offsets\n"
        )

        config = parse_ini_text(text)
        panel = config.UserButtonsPanel

        self.assertEqual(panel.AddButton, [UserAddButton.APEX_RECEIVER] * 2)
        self.assertEqual(len(panel.Button), 2)
        self.assertIsInstance(panel.Button[0], UserButtonItem)
        self.assertEqual((panel.Button[0].Channel, panel.Button[0].Label), (12, "SIS bias"))
        self.assertEqual((panel.Button[1].Channel, panel.Button[1].Label), ("OFFSETS", "Offsets"))
        self.assertEqual(config.serialize_ini(), text)

    def test_run_application_entries_are_typed_items(self) -> None:
        text = (
            "[RunApplication]\n"
            "RunLabVIEW = 1\n"
            "Run1 = viewer.exe\nRun1Name = Viewer\n"
            "Run2Command = initialize.exe\nRun2VI = initialize.vi\n"
        )

        config = parse_ini_text(text)
        application = config.RunApplication

        self.assertEqual(application.RunLabVIEW, 1)
        self.assertEqual(len(application.Run), 2)
        self.assertIsInstance(application.Run[0], RunApplicationItem)
        self.assertEqual(
            (application.Run[0].Command, application.Run[0].Name, application.Run[0].VI),
            ("viewer.exe", "Viewer", None),
        )
        self.assertEqual(
            (application.Run[1].Command, application.Run[1].Name, application.Run[1].VI),
            ("initialize.exe", None, "initialize.vi"),
        )
        self.assertEqual(config.serialize_ini(), text)

        application.Run[1].Command = "updated.exe"
        self.assertEqual(
            config.serialize_ini(),
            text.replace("Run2Command = initialize.exe", "Run2Command = updated.exe"),
        )

    def test_run_application_sequence_gaps_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, r"RunApplication\.Run: missing \(2,\)"):
            parse_ini_text("[RunApplication]\nRun1 = first.exe\nRun3 = third.exe\n")

    def test_user_button_sequence_gaps_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, r"UserButtonsPanel\.AddButton: missing \(2,\)"):
            parse_ini_text("[UserButtonsPanel]\nAddButton1 = APEX_RECEIVER\nAddButton3 = APEX_RECEIVER\n")

        with self.assertRaisesRegex(SequenceGapError, r"UserButtonsPanel\.Button: missing \(2,\)"):
            parse_ini_text("[UserButtonsPanel]\nButton1 = 10\nButton3 = 30\n")

    def test_trailing_numbered_key_gaps_are_rejected(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, "UserFunctions.Function: missing \\(2,\\)"):
            parse_ini_text("[UserFunctions]\nComment1 = first\nComment3 = third\n")

    def test_numbered_sections_keys_and_enum_values_are_parsed(self) -> None:
        config = parse_ini_text(
            "[Device1]\nType = DEV_NI_DAQ_CARD\nInterface = INTERFACE_GPIB\n"
            "[Channel1]\nType = G_ADC\nSourcePanelType = SOURCE_A\nName = SR_ADC3\nShortName = IF_PM\n"
            "[UserCycleScheme1]\n1Source = 2\n2Source = 3\n"
        )

        self.assertEqual(config.Device[0].Type, DeviceType.DEV_NI_DAQ_CARD)
        self.assertEqual(config.Channel[0].Type, ChannelType.G_ADC)
        self.assertEqual(config.Channel[0].SourcePanelType, SourcePanelType.SOURCE_A)
        self.assertEqual(config.Channel[0].Name, ChannelName.SR_ADC3)
        self.assertEqual(config.Channel[0].ShortName, ChannelShortName.IF_PM)
        self.assertEqual(config.UserCycleScheme[0].numbered_values[1].Source, 3)

    def test_numeric_and_enum_fields_reject_values_of_the_wrong_type(self) -> None:
        config = parse_ini_text("[Common]\nVersion = 1.012\n[Device1]\nType = DEV_NI_DAQ_CARD\n")
        self.assertIsInstance(config.Common.Version, float)
        self.assertEqual(config.Device[0].Type, DeviceType.DEV_NI_DAQ_CARD)

        for text in (
            "[Common]\nVersion = not-a-number\n",
            "[Device1]\nType = NOT_A_DEVICE\n",
        ):
            with self.subTest(text=text), self.assertRaises(MalformedIniError):
                parse_ini_text(text)

    def test_need_install_only_accepts_zero_or_one(self) -> None:
        for value in (0, 1):
            with self.subTest(value=value):
                config = parse_ini_text(f"[Macros]\nNeedInstall = {value}\n")
                self.assertEqual(config.Macros.NeedInstall, value)

        with self.assertRaisesRegex(MalformedIniError, r"Macros\.NeedInstall"):
            parse_ini_text("[Macros]\nNeedInstall = 2\n")

    def test_duplicate_sections_warn_and_latest_section_wins(self) -> None:
        with self.assertWarnsRegex(UserWarning, r"duplicate section \[Common\]"):
            config = parse_ini_text("[Common]\nVersion = 1\n[Common]\nVersion = 2\n")

        self.assertEqual(config.Common.Version, 2.0)

        with self.assertWarnsRegex(UserWarning, r"duplicate section \[Common\]"):
            config = parse_ini_text("[Common]\nVersion = 1\n[Common]\n")

        self.assertIsNone(config.Common.Version)

    def test_duplicate_keys_warn_case_insensitively_and_latest_value_wins(self) -> None:
        with self.assertWarnsRegex(UserWarning, "duplicate key 'version'"):
            config = parse_ini_text("[Common]\nVersion = 1\nversion = 2\n")

        self.assertEqual(config.Common.Version, 2.0)

    def test_numbering_gaps_are_reported(self) -> None:
        with self.assertRaisesRegex(SequenceGapError, "missing \\(2,\\)"):
            parse_ini_text("[Channel1]\nType = G_ADC\n[Channel3]\nType = G_ADC\n")

        with self.assertRaisesRegex(SequenceGapError, "UserCycleScheme1.Source: missing \\(2,\\)"):
            parse_ini_text("[UserCycleScheme1]\n1Source = 2\n3Source = 3\n")

    def test_write_round_trip_preserves_content_and_drops_comment_lines(self) -> None:
        text = "# top comment\r\n[Common]\r\nVersion = 1.012\r\n# another comment\r\n"
        config = parse_ini_text(text)
        expected = "".join(line for line in text.splitlines(keepends=True) if not COMMENT_LINE.match(line))

        self.assertEqual(config.serialize_ini(), expected)
        self.assertEqual(config.serialize_ini(), expected)

    def test_write_ini_writes_the_serialized_document(self) -> None:
        config = parse_ini_text("[Common]\nVersion = 1.012\n")
        output_path = self.enterContext(patch("pathlib.Path.write_bytes"))
        config.write_ini("unused.ini")

        output_path.assert_called_once_with(b"[Common]\nVersion = 1.012\n")

        output_path.reset_mock()
        config.write_ini("unused.ini")

        output_path.assert_called_once_with(b"[Common]\nVersion = 1.012\n")

    def test_fixture_files_parse_or_are_rejected_as_malformed(self) -> None:
        parsed_count = 0
        rejected_count = 0
        for path in sorted(CONFIGS_DIR.glob("*.ini")):
            try:
                config = parse_ini_file(path)
            except MalformedIniError:
                rejected_count += 1
                continue

            parsed_count += 1
            original_text = path.read_bytes().decode(config.source_encoding)
            expected = "".join(line for line in original_text.splitlines(keepends=True) if not COMMENT_LINE.match(line))
            serialized = config.serialize_ini()
            self.assertEqual(
                _ignore_assignment_trailing_spaces(serialized),
                _ignore_assignment_trailing_spaces(expected),
                path.name,
            )
            self.assertEqual(
                _ignore_assignment_trailing_spaces(serialized).encode(config.source_encoding),
                _ignore_assignment_trailing_spaces(expected).encode(config.source_encoding),
                path.name,
            )

        self.assertGreater(parsed_count, 0)
        self.assertGreater(rejected_count, 0)


if __name__ == "__main__":
    unittest.main()
