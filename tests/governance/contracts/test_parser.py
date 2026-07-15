"""Tests for the ContractParser YAML → ECMContract parser."""

from __future__ import annotations

import textwrap

import pytest

from aeros.governance.contracts.parser import ContractParser, ParseError

FULL_YAML = textwrap.dedent("""\
    name: navigate
    version: "1.2.0"
    functional:
      skills: [navigate.go_to, navigate.follow_path]
      inputs:
        target: Position
        speed: float
      outputs:
        arrival_status: bool
    behavioral:
      preconditions:
        - "robot is powered on"
        - "navigation sensors available"
      postconditions:
        - "robot at target position"
      invariants:
        - "robot stays within operational zone"
    resources:
      cpu: medium
      memory_mb: 512
      sensors: [lidar, odometry]
      actuators: [base]
      network: false
    permissions:
      allowed_ops: [navigate.go_to, navigate.follow_path, navigate.stop]
      denied_ops: []
      risk_level: low
      zones: [kitchen, hallway, living_room]
    recovery:
      failure_modes: [path_blocked, localization_lost, low_battery]
      recovery_strategies: [replan_path, relocalize, return_to_charger]
      degradation_modes: [slow_navigation, manual_control]
    compatibility:
      compatible_range: ">=1.0.0, <2.0.0"
      breaking_changes: []
""")

MINIMAL_YAML = textwrap.dedent("""\
    name: minimal
    version: "0.1.0"
""")


class TestContractParserFull:
    def setup_method(self) -> None:
        self.parser = ContractParser()

    def test_parse_name_and_version(self) -> None:
        contract = self.parser.parse(FULL_YAML)
        assert contract.name == "navigate"
        assert contract.version == "1.2.0"

    def test_parse_functional_skills(self) -> None:
        contract = self.parser.parse(FULL_YAML)
        assert "navigate.go_to" in contract.functional.skills
        assert "navigate.follow_path" in contract.functional.skills
        # Skills must be a tuple, not a list
        assert isinstance(contract.functional.skills, tuple)

    def test_parse_functional_inputs_outputs(self) -> None:
        contract = self.parser.parse(FULL_YAML)
        assert contract.functional.inputs["target"] == "Position"
        assert contract.functional.inputs["speed"] == "float"
        assert contract.functional.outputs["arrival_status"] == "bool"

    def test_parse_behavioral(self) -> None:
        contract = self.parser.parse(FULL_YAML)
        assert "robot is powered on" in contract.behavioral.preconditions
        assert "robot at target position" in contract.behavioral.postconditions
        assert isinstance(contract.behavioral.invariants, tuple)

    def test_parse_resources(self) -> None:
        contract = self.parser.parse(FULL_YAML)
        assert contract.resources.cpu == "medium"
        assert contract.resources.memory_mb == 512
        assert "lidar" in contract.resources.sensors
        assert "odometry" in contract.resources.sensors
        assert "base" in contract.resources.actuators
        assert contract.resources.network is False

    def test_parse_permissions(self) -> None:
        contract = self.parser.parse(FULL_YAML)
        assert "navigate.go_to" in contract.permissions.allowed_ops
        assert contract.permissions.risk_level == "low"
        assert "kitchen" in contract.permissions.zones

    def test_parse_recovery(self) -> None:
        contract = self.parser.parse(FULL_YAML)
        assert "path_blocked" in contract.recovery.failure_modes
        assert "replan_path" in contract.recovery.recovery_strategies
        assert "slow_navigation" in contract.recovery.degradation_modes

    def test_parse_compatibility(self) -> None:
        contract = self.parser.parse(FULL_YAML)
        assert contract.compatibility.compatible_range == ">=1.0.0, <2.0.0"
        assert contract.compatibility.breaking_changes == ()

    def test_list_to_tuple_conversion(self) -> None:
        """All list fields in YAML must become tuples in the model."""
        contract = self.parser.parse(FULL_YAML)
        assert isinstance(contract.functional.skills, tuple)
        assert isinstance(contract.resources.sensors, tuple)
        assert isinstance(contract.permissions.allowed_ops, tuple)
        assert isinstance(contract.recovery.failure_modes, tuple)


class TestContractParserMinimal:
    def setup_method(self) -> None:
        self.parser = ContractParser()

    def test_minimal_contract_parsed(self) -> None:
        contract = self.parser.parse(MINIMAL_YAML)
        assert contract.name == "minimal"
        assert contract.version == "0.1.0"

    def test_minimal_contract_default_functional(self) -> None:
        contract = self.parser.parse(MINIMAL_YAML)
        assert contract.functional.skills == ()
        assert contract.functional.inputs == {}

    def test_minimal_contract_default_resources(self) -> None:
        contract = self.parser.parse(MINIMAL_YAML)
        assert contract.resources.cpu == "low"
        assert contract.resources.memory_mb == 256

    def test_minimal_contract_default_permissions(self) -> None:
        contract = self.parser.parse(MINIMAL_YAML)
        assert contract.permissions.risk_level == "low"


class TestContractParserErrors:
    def setup_method(self) -> None:
        self.parser = ContractParser()

    def test_missing_name_raises_parse_error(self) -> None:
        yaml_content = 'version: "1.0.0"\n'
        with pytest.raises(ParseError) as exc_info:
            self.parser.parse(yaml_content)
        assert "name" in str(exc_info.value).lower()

    def test_missing_version_raises_parse_error(self) -> None:
        yaml_content = "name: test\n"
        with pytest.raises(ParseError) as exc_info:
            self.parser.parse(yaml_content)
        assert "version" in str(exc_info.value).lower()

    def test_invalid_cpu_value_raises_parse_error(self) -> None:
        yaml_content = textwrap.dedent("""\
            name: test
            version: "1.0.0"
            resources:
              cpu: turbo
        """)
        with pytest.raises(ParseError) as exc_info:
            self.parser.parse(yaml_content)
        assert "cpu" in str(exc_info.value).lower()

    def test_invalid_risk_level_raises_parse_error(self) -> None:
        yaml_content = textwrap.dedent("""\
            name: test
            version: "1.0.0"
            permissions:
              risk_level: extreme
        """)
        with pytest.raises(ParseError):
            self.parser.parse(yaml_content)

    def test_non_mapping_top_level_raises_parse_error(self) -> None:
        with pytest.raises(ParseError):
            self.parser.parse("- item1\n- item2\n")

    def test_parse_error_has_field_path(self) -> None:
        yaml_content = 'version: "1.0.0"\n'
        with pytest.raises(ParseError) as exc_info:
            self.parser.parse(yaml_content)
        err = exc_info.value
        assert err.field_path != ""
