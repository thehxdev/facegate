import pytest

from facegate.cli import build_parser


def test_cli_register_arg_parsing():
    parser = build_parser()
    args = parser.parse_args(["register", "--name", "Hossein", "--camera", "1", "--samples", "3", "--headless", "--backend", "opencv", "--device", "cpu", "--model-name", "buffalo_34g", "--det-size", "1024x1024"])
    assert args.command == "register"
    assert args.name == "Hossein"
    assert args.camera == 1
    assert args.samples == 3
    assert args.headless is True
    assert args.backend == "opencv"
    assert args.device == "cpu"
    assert args.model_name == "buffalo_34g"
    assert args.det_size == (1024, 1024)


def test_cli_recognize_arg_parsing():
    parser = build_parser()
    args = parser.parse_args(["recognize", "--threshold", "0.42", "--camera", "0", "--once", "--headless", "--backend", "insightface", "--device", "gpu", "-m", "antelopev2", "--det-size", "1280"])
    assert args.command == "recognize"
    assert args.threshold == 0.42
    assert args.camera == 0
    assert args.once is True
    assert args.headless is True
    assert args.backend == "insightface"
    assert args.device == "gpu"
    assert args.model_name == "antelopev2"
    assert args.det_size == (1280, 1280)


def test_cli_recognize_tracking_delay_defaults_to_three_seconds():
    parser = build_parser()
    args = parser.parse_args(["recognize"])
    assert args.tracking_delay == pytest.approx(3.0)


def test_cli_recognize_tracking_delay_override():
    parser = build_parser()
    args = parser.parse_args(["recognize", "--tracking-delay", "0"])
    assert args.tracking_delay == 0.0


def test_cli_list_arg_parsing():
    parser = build_parser()
    args = parser.parse_args(["list", "--db", "custom.db"])
    assert args.command == "list"
    assert args.db == "custom.db"


def test_cli_register_missing_name_fails():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["register"])


def test_cli_default_model_is_strongest():
    parser = build_parser()
    reg_args = parser.parse_args(["register", "--name", "Hossein"])
    assert reg_args.model_name == "antelopev2_34g"

    rec_args = parser.parse_args(["recognize"])
    assert rec_args.model_name == "antelopev2_34g"


def test_cli_register_flip_and_mirror_flags():
    parser = build_parser()

    # Default is None
    args = parser.parse_args(["register", "--name", "Hossein"])
    assert args.flip is None
    assert args.mirror is False

    # Bare --flip defaults to horizontal
    args = parser.parse_args(["register", "--name", "Hossein", "--flip"])
    assert args.flip == "horizontal"

    # Specific --flip option
    args = parser.parse_args(["register", "--name", "Hossein", "--flip", "vertical"])
    assert args.flip == "vertical"

    # --mirror flag
    args = parser.parse_args(["register", "--name", "Hossein", "--mirror"])
    assert args.mirror is True


def test_cli_recognize_flip_and_mirror_flags():
    parser = build_parser()

    # Default is None
    args = parser.parse_args(["recognize"])
    assert args.flip is None
    assert args.mirror is False

    # Bare --flip defaults to horizontal
    args = parser.parse_args(["recognize", "--flip"])
    assert args.flip == "horizontal"

    # --mirror flag
    args = parser.parse_args(["recognize", "--mirror"])
    assert args.mirror is True


def test_cli_models_commands():
    parser = build_parser()

    # models command (defaults to list)
    args1 = parser.parse_args(["models"])
    assert args1.command == "models"
    assert getattr(args1, "action", None) is None

    # models list command
    args2 = parser.parse_args(["models", "list"])
    assert args2.command == "models"
    assert args2.action == "list"

    # Redundant flags and subcommands should now be rejected
    with pytest.raises(SystemExit):
        parser.parse_args(["--list-models"])

    with pytest.raises(SystemExit):
        parser.parse_args(["list", "--models"])

    with pytest.raises(SystemExit):
        parser.parse_args(["list-models"])


def test_cli_main_list_models_output(capsys):
    from facegate.cli import main

    # Bare models command
    exit_code = main(["models"])
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "buffalo_l" in captured
    assert "SCRFD" in captured or "ArcFace" in captured

    # models list command
    exit_code_list = main(["models", "list"])
    assert exit_code_list == 0
    captured_list = capsys.readouterr().out
    assert "antelopev2_34g" in captured_list


def test_cli_models_install_and_delete_parsing():
    parser = build_parser()
    args_install = parser.parse_args(["models", "install", "buffalo_34g"])
    assert args_install.command == "models"
    assert args_install.action == "install"
    assert args_install.name == "buffalo_34g"

    args_delete = parser.parse_args(["models", "delete", "buffalo_34g"])
    assert args_delete.command == "models"
    assert args_delete.action == "delete"
    assert args_delete.name == "buffalo_34g"


def test_cli_main_models_install_and_delete_execution(tmp_path, monkeypatch, capsys):
    from pathlib import Path
    from facegate import cli

    # Mock install_model and delete_model
    def mock_install(name: str, root_dir=None, force=False):
        return Path("/tmp/mock_installed")

    def mock_delete(name: str, root_dir=None):
        return name == "existing_model"

    monkeypatch.setattr(cli, "install_model", mock_install)
    monkeypatch.setattr(cli, "delete_model", mock_delete)

    # Test install
    assert cli.main(["models", "install", "antelopev2_34g"]) == 0
    captured = capsys.readouterr().out
    assert "installed successfully" in captured

    # Test delete existing
    assert cli.main(["models", "delete", "existing_model"]) == 0
    captured = capsys.readouterr().out
    assert "deleted successfully" in captured

    # Test delete missing
    assert cli.main(["models", "delete", "missing_model"]) == 1
    captured_err = capsys.readouterr().err
    assert "not found" in captured_err
