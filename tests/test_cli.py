import pytest

from facegate.cli import build_parser


def test_cli_register_arg_parsing():
    parser = build_parser()
    args = parser.parse_args(["register", "--name", "Hossein", "--camera", "1", "--samples", "3", "--headless", "--backend", "opencv", "--device", "cpu"])
    assert args.command == "register"
    assert args.name == "Hossein"
    assert args.camera == 1
    assert args.samples == 3
    assert args.headless is True
    assert args.backend == "opencv"
    assert args.device == "cpu"


def test_cli_recognize_arg_parsing():
    parser = build_parser()
    args = parser.parse_args(["recognize", "--threshold", "0.42", "--camera", "0", "--once", "--headless", "--backend", "insightface", "--device", "gpu"])
    assert args.command == "recognize"
    assert args.threshold == 0.42
    assert args.camera == 0
    assert args.once is True
    assert args.headless is True
    assert args.backend == "insightface"
    assert args.device == "gpu"


def test_cli_list_arg_parsing():
    parser = build_parser()
    args = parser.parse_args(["list", "--db", "custom.db"])
    assert args.command == "list"
    assert args.db == "custom.db"


def test_cli_register_missing_name_fails():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["register"])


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
