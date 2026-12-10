"""Command-line interface for FaceGate.

Subcommands:
  register    enroll a face from a camera/stream
  recognize   run the recognition loop (preview or headless)
  dashboard   run the local web dashboard
  list        list enrolled identities
  delete      delete an identity
  models      list / install / delete model packs
"""

import argparse
import sys
from typing import Optional, Sequence

from facegate.capture import VideoCaptureStream, parse_camera_source
from facegate.database import FaceDatabase
from facegate.engine import DEFAULT_MODEL_NAME, FaceEngine
from facegate.model_manager import (
    delete_model,
    get_model_catalog,
    install_model,
)
from facegate.service import FaceGateService
from facegate.tracking import DEFAULT_TRACKING_DELAY


def _parse_det_size(val: str) -> tuple[int, int]:
    """Parse detection input resolution (e.g. '640', '640x640', '1024,1024')."""
    val = val.strip().lower()
    if "x" in val:
        w, h = val.split("x", 1)
        return int(w), int(h)
    if "," in val:
        w, h = val.split(",", 1)
        return int(w), int(h)
    dim = int(val)
    return dim, dim


def print_available_models() -> int:
    """Print the model-pack catalog and whether each pack is installed."""
    catalog = get_model_catalog()
    print("=" * 105)
    print(f"{'MODEL PACK':<16} | {'BACKEND':<12} | {'DETECTION':<24} | {'RECOGNITION':<26} | {'STATUS'}")
    print("=" * 105)
    for model in catalog:
        status = "Installed" if model["installed"] else "Not installed (uv run facegate models install <pack>)"
        print(
            f"{model['name']:<16} | {model['backend']:<12} | {model['detector']:<24} | "
            f"{model['recognizer']:<26} | {status}"
        )
    print("=" * 105)
    print("Usage:")
    print('  uv run facegate register --name "<NAME>" --model-name <MODEL_PACK>')
    print("  uv run facegate recognize --model-name <MODEL_PACK>")
    print("=" * 105)
    return 0


def _add_capture_options(parser: argparse.ArgumentParser) -> None:
    """Options shared by register and recognize."""
    parser.add_argument(
        "-c",
        "--camera",
        type=parse_camera_source,
        default=0,
        help="Camera index (e.g. 0, 1), video path or stream URL (default: 0).",
    )
    parser.add_argument(
        "-d",
        "--db",
        type=str,
        default="facegate.db",
        help="Path to SQLite database file (default: facegate.db).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.80,
        help="Minimum face detection confidence threshold (default: 0.80).",
    )
    parser.add_argument(
        "--backend",
        choices=["insightface", "opencv"],
        default="insightface",
        help="Recognition engine backend (default: insightface).",
    )
    parser.add_argument(
        "-m",
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"InsightFace model pack name (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--det-size",
        type=_parse_det_size,
        default=(640, 640),
        help="Face detection input resolution (e.g. 640, 1024, 640x640) (default: 640x640).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Inference hardware device ('auto', 'cpu', 'gpu') (default: auto).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying the GUI preview window.",
    )
    parser.add_argument(
        "--flip",
        nargs="?",
        const="horizontal",
        choices=["horizontal", "vertical", "both"],
        default=None,
        help="Flip frames ('horizontal', 'vertical', 'both'); bare --flip means horizontal.",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror the stream. Shortcut for '--flip horizontal'.",
    )
    parser.add_argument(
        "--reconnect",
        type=int,
        default=None,
        help="Reconnect attempts if the stream drops (default: 5 for network URLs, 0 for devices).",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=1.0,
        help="Seconds to wait between reconnect attempts (default: 1.0).",
    )


def _add_db_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-d",
        "--db",
        type=str,
        default="facegate.db",
        help="Path to SQLite database file (default: facegate.db).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="facegate",
        description="Facial recognition with a PIR-gated Pi camera, SQLite identities and a live dashboard.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    reg_parser = subparsers.add_parser(
        "register",
        help="Enroll a user by capturing facial embeddings from a camera/stream.",
    )
    reg_parser.add_argument(
        "-n",
        "--name",
        type=str,
        required=True,
        help="Full name or label of the individual to enroll.",
    )
    reg_parser.add_argument(
        "-s",
        "--samples",
        type=int,
        default=5,
        help="Number of clear face samples to collect (default: 5).",
    )
    _add_capture_options(reg_parser)

    rec_parser = subparsers.add_parser(
        "recognize",
        help="Stream frames and recognize enrolled faces in real-time.",
    )
    _add_capture_options(rec_parser)
    rec_parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=None,
        help="Cosine similarity threshold (default: the engine's calibrated value).",
    )
    rec_parser.add_argument(
        "--once",
        action="store_true",
        help="Exit immediately upon the first successful identification.",
    )
    rec_parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process before stopping (default: unlimited).",
    )
    rec_parser.add_argument(
        "--tracking-delay",
        type=float,
        default=DEFAULT_TRACKING_DELAY,
        help="Seconds each subject is tracked before detection starts (default: 3.0, 0 disables).",
    )

    list_parser = subparsers.add_parser(
        "list",
        help="List all enrolled identities stored in the database.",
    )
    _add_db_option(list_parser)

    del_parser = subparsers.add_parser(
        "delete",
        help="Delete an enrolled identity by ID.",
    )
    del_parser.add_argument(
        "--id",
        type=str,
        required=True,
        help="Unique ID of the identity record to delete.",
    )
    _add_db_option(del_parser)

    models_parser = subparsers.add_parser(
        "models",
        help="Manage model packs (list, install, delete).",
    )
    models_sub = models_parser.add_subparsers(dest="action", required=False)
    models_sub.add_parser("list", help="List available and installed model packs.")

    install_parser = models_sub.add_parser("install", help="Download and install a model pack.")
    install_parser.add_argument(
        "name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        nargs="?",
        help=f"Model pack to install (default: {DEFAULT_MODEL_NAME}; or buffalo_34g, "
        "antelopev2, buffalo_l, opencv, all).",
    )
    install_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Force re-download even if already installed.",
    )

    del_model_parser = models_sub.add_parser("delete", help="Delete an installed model pack.")
    del_model_parser.add_argument(
        "name",
        type=str,
        help="Model pack name to delete (e.g. buffalo_34g, antelopev2, antelopev2_34g, opencv).",
    )

    from facegate.dashboard import add_arguments as add_dashboard_arguments

    dash_parser = subparsers.add_parser(
        "dashboard",
        help="Run the local web dashboard (live annotated stream + identity management).",
    )
    add_dashboard_arguments(dash_parser)

    return parser


def _run_models(args: argparse.Namespace) -> int:
    action = getattr(args, "action", None)
    if action is None or action == "list":
        return print_available_models()

    if action == "install":
        target = getattr(args, "name", None) or DEFAULT_MODEL_NAME
        print(f"[+] Installing model '{target}'...")
        try:
            installed_path = install_model(target, force=getattr(args, "force", False))
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Failed to install model '{target}': {exc}", file=sys.stderr)
            return 1
        print(f"[SUCCESS] Model '{target}' installed successfully to {installed_path}")
        return 0

    if action == "delete":
        target = args.name
        print(f"[+] Deleting model '{target}'...")
        try:
            deleted = delete_model(target)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Failed to delete model '{target}': {exc}", file=sys.stderr)
            return 1
        if deleted:
            print(f"[SUCCESS] Model '{target}' deleted successfully.")
            return 0
        print(f"[WARN] Model '{target}' was not found on disk.", file=sys.stderr)
        return 1

    return 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Main CLI entrypoint."""
    args = build_parser().parse_args(argv)

    if args.command == "models":
        return _run_models(args)

    if args.command == "dashboard":
        from facegate.dashboard import run as run_dashboard

        return run_dashboard(args)

    db = FaceDatabase(args.db)
    try:
        if args.command == "list":
            identities = db.list_identities()
            print(f"Database: {db.db_path} ({len(identities)} identities)")
            if not identities:
                print("No identities currently enrolled.")
                return 0

            print("-" * 75)
            print(f"{'ID':<38} | {'NAME':<20} | {'ENROLLED AT':<20}")
            print("-" * 75)
            for item in identities:
                print(f"{item.id:<38} | {item.name:<20} | {item.created_at[:19]:<20}")
            print("-" * 75)
            return 0

        if args.command == "delete":
            if db.delete_identity(args.id):
                print(f"[SUCCESS] Deleted identity {args.id} from {db.db_path}")
                return 0
            print(f"[ERROR] Identity {args.id} not found in {db.db_path}", file=sys.stderr)
            return 1

        try:
            engine = FaceEngine(
                backend=args.backend,
                model_name=args.model_name,
                device=args.device,
                min_confidence=args.min_confidence,
                det_size=args.det_size,
            )
        except RuntimeError as exc:
            print(f"[ERROR] Could not initialize the face engine: {exc}", file=sys.stderr)
            return 2

        service = FaceGateService(db=db, engine=engine)
        flip_arg = "horizontal" if args.mirror and not args.flip else args.flip

        try:
            with VideoCaptureStream(
                device_index=args.camera,
                flip_mode=flip_arg,
                reconnect_attempts=args.reconnect,
                reconnect_delay=args.reconnect_delay,
            ) as stream:
                if args.command == "register":
                    service.register(
                        name=args.name,
                        stream=stream,
                        samples_needed=args.samples,
                        show_preview=not args.headless,
                    )
                    return 0

                threshold = args.threshold if args.threshold is not None else engine.default_threshold
                matches = service.recognize(
                    stream=stream,
                    threshold=threshold,
                    show_preview=not args.headless,
                    once=args.once,
                    max_frames=args.max_frames,
                    tracking_delay=args.tracking_delay,
                )
                return 0 if matches > 0 else 1

        except RuntimeError as exc:
            print(f"[ERROR] Camera/Stream error: {exc}", file=sys.stderr)
            return 2

    except KeyboardInterrupt:
        print("\n[*] Operation aborted by user.")
        return 130
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
