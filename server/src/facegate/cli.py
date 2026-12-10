import argparse
import sys
from typing import Optional, Sequence

from facegate.capture import VideoCaptureStream
from facegate.database import FaceDatabase
from facegate.engine import DEFAULT_MODEL_NAME, FaceEngine
from facegate.model_manager import (
    delete_model,
    get_model_catalog,
    install_model,
)
from facegate.service import FaceGateService
from facegate.tracking import DEFAULT_TRACKING_DELAY


def _parse_camera_arg(val: str) -> int | str:
    """Parse camera argument as integer index if possible, otherwise string path."""
    try:
        return int(val)
    except ValueError:
        return val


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
    """Print formatted overview table of available model packs and their installation status."""
    catalog = get_model_catalog()
    print("=" * 105)
    print(f"{'MODEL PACK':<16} | {'BACKEND':<12} | {'DETECTION':<24} | {'RECOGNITION':<26} | {'STATUS'}")
    print("=" * 105)
    for m in catalog:
        status = "Installed" if m["installed"] else "Not Installed (run ./tools/download_heavy_models.sh)"
        print(
            f"{m['name']:<16} | {m['backend']:<12} | {m['detector']:<24} | "
            f"{m['recognizer']:<26} | {status}"
        )
    print("=" * 105)
    print("Usage:")
    print("  uv run facegate register --name \"<NAME>\" --model-name <MODEL_PACK>")
    print("  uv run facegate recognize --model-name <MODEL_PACK>")
    print("=" * 105)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct command-line argument parser for FaceGate."""
    parser = argparse.ArgumentParser(
        prog="facegate",
        description="High-performance facial recognition system with SQLite persistence.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Register subcommand
    reg_parser = subparsers.add_parser(
        "register",
        help="Enroll a user by capturing facial embeddings from webcam.",
    )
    reg_parser.add_argument(
        "-n",
        "--name",
        type=str,
        required=True,
        help="Full name or label of the individual to enroll.",
    )
    reg_parser.add_argument(
        "-c",
        "--camera",
        type=_parse_camera_arg,
        default=0,
        help="Camera index (e.g. 0, 1) or video source path (default: 0).",
    )
    reg_parser.add_argument(
        "-d",
        "--db",
        type=str,
        default="facegate.db",
        help="Path to SQLite database file (default: facegate.db).",
    )
    reg_parser.add_argument(
        "-s",
        "--samples",
        type=int,
        default=5,
        help="Number of clear face samples to collect for stable enrollment (default: 5).",
    )
    reg_parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.80,
        help="Minimum face detection confidence threshold (default: 0.80).",
    )
    reg_parser.add_argument(
        "--backend",
        choices=["insightface", "opencv"],
        default="insightface",
        help="Recognition engine backend (default: insightface).",
    )
    reg_parser.add_argument(
        "-m",
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"InsightFace model pack name (default: {DEFAULT_MODEL_NAME}, e.g. antelopev2, buffalo_34g, buffalo_l).",
    )
    reg_parser.add_argument(
        "--det-size",
        type=_parse_det_size,
        default=(640, 640),
        help="Face detection input resolution (e.g. 640, 1024, 640x640) (default: 640x640).",
    )
    reg_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Inference hardware device ('auto', 'cpu', 'gpu') (default: auto).",
    )
    reg_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying GUI preview window.",
    )
    reg_parser.add_argument(
        "--flip",
        nargs="?",
        const="horizontal",
        choices=["horizontal", "vertical", "both"],
        default=None,
        help="Flip video stream frames ('horizontal', 'vertical', 'both'). Defaults to 'horizontal' if flag is present.",
    )
    reg_parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror (flip horizontally) the webcam stream. Shortcut for '--flip horizontal'.",
    )
    reg_parser.add_argument(
        "--reconnect",
        type=int,
        default=None,
        help="Reconnect attempts if the stream drops (default: 5 for network URLs, 0 for local devices).",
    )
    reg_parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=1.0,
        help="Seconds to wait between reconnect attempts (default: 1.0).",
    )

    # 2. Recognize subcommand
    rec_parser = subparsers.add_parser(
        "recognize",
        help="Stream frames from webcam and recognize enrolled faces in real-time.",
    )
    rec_parser.add_argument(
        "-c",
        "--camera",
        type=_parse_camera_arg,
        default=0,
        help="Camera index (e.g. 0, 1) or video source path (default: 0).",
    )
    rec_parser.add_argument(
        "-d",
        "--db",
        type=str,
        default="facegate.db",
        help="Path to SQLite database file (default: facegate.db).",
    )
    rec_parser.add_argument(
        "-t",
        "--threshold",
        type=float,
        default=None,
        help="Cosine similarity threshold for a match (default: 0.45 for insightface, 0.363 for opencv).",
    )
    rec_parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.80,
        help="Minimum face detection confidence threshold (default: 0.80).",
    )
    rec_parser.add_argument(
        "--backend",
        choices=["insightface", "opencv"],
        default="insightface",
        help="Recognition engine backend (default: insightface).",
    )
    rec_parser.add_argument(
        "-m",
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"InsightFace model pack name (default: {DEFAULT_MODEL_NAME}, e.g. antelopev2, buffalo_34g, buffalo_l).",
    )
    rec_parser.add_argument(
        "--det-size",
        type=_parse_det_size,
        default=(640, 640),
        help="Face detection input resolution (e.g. 640, 1024, 640x640) (default: 640x640).",
    )
    rec_parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Inference hardware device ('auto', 'cpu', 'gpu') (default: auto).",
    )
    rec_parser.add_argument(
        "--once",
        action="store_true",
        help="Exit immediately upon first successful identification.",
    )
    rec_parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum frames to process before stopping (default: unlimited).",
    )
    rec_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying GUI preview window.",
    )
    rec_parser.add_argument(
        "--flip",
        nargs="?",
        const="horizontal",
        choices=["horizontal", "vertical", "both"],
        default=None,
        help="Flip video stream frames ('horizontal', 'vertical', 'both'). Defaults to 'horizontal' if flag is present.",
    )
    rec_parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror (flip horizontally) the webcam stream. Shortcut for '--flip horizontal'.",
    )
    rec_parser.add_argument(
        "--reconnect",
        type=int,
        default=None,
        help="Reconnect attempts if the stream drops (default: 5 for network URLs, 0 for local devices).",
    )
    rec_parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=1.0,
        help="Seconds to wait between reconnect attempts (default: 1.0).",
    )
    rec_parser.add_argument(
        "--tracking-delay",
        type=float,
        default=DEFAULT_TRACKING_DELAY,
        help="Seconds each subject is tracked before detection starts (default: 3.0, 0 disables).",
    )

    # 3. List subcommand
    list_parser = subparsers.add_parser(
        "list",
        help="List all enrolled identities stored in database.",
    )
    list_parser.add_argument(
        "-d",
        "--db",
        type=str,
        default="facegate.db",
        help="Path to SQLite database file (default: facegate.db).",
    )

    # 4. Models subcommand with actions: list, install, delete
    models_parser = subparsers.add_parser(
        "models",
        help="Manage face detection and recognition model packs (list, install, delete).",
    )
    models_sub = models_parser.add_subparsers(dest="action", required=False)

    # models list
    models_sub.add_parser("list", help="List available and installed model packs.")

    # models install
    install_parser = models_sub.add_parser("install", help="Download and install a model pack.")
    install_parser.add_argument(
        "name",
        type=str,
        default="antelopev2_34g",
        nargs="?",
        help="Model pack name to install (default: antelopev2_34g, e.g. buffalo_34g, antelopev2, buffalo_l, opencv, all).",
    )
    install_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Force re-download even if already installed.",
    )

    # models delete
    del_model_parser = models_sub.add_parser(
        "delete",
        help="Delete an installed model pack from disk.",
    )
    del_model_parser.add_argument(
        "name",
        type=str,
        help="Model pack name to delete (e.g. buffalo_34g, antelopev2, antelopev2_34g, opencv).",
    )

    # 5. Delete subcommand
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
    del_parser.add_argument(
        "-d",
        "--db",
        type=str,
        default="facegate.db",
        help="Path to SQLite database file (default: facegate.db).",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Main CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        action = getattr(args, "action", None)
        if action is None or action == "list":
            return print_available_models()
        elif action == "install":
            target = getattr(args, "name", None) or DEFAULT_MODEL_NAME
            print(f"[+] Installing model '{target}'...")
            try:
                installed_path = install_model(target, force=getattr(args, "force", False))
                print(f"[SUCCESS] Model '{target}' installed successfully to {installed_path}")
                return 0
            except Exception as e:
                print(f"[ERROR] Failed to install model '{target}': {e}", file=sys.stderr)
                return 1
        elif action == "delete":
            target = args.name
            print(f"[+] Deleting model '{target}'...")
            try:
                deleted = delete_model(target)
                if deleted:
                    print(f"[SUCCESS] Model '{target}' deleted successfully.")
                    return 0
                else:
                    print(f"[WARN] Model '{target}' was not found on disk.", file=sys.stderr)
                    return 1
            except Exception as e:
                print(f"[ERROR] Failed to delete model '{target}': {e}", file=sys.stderr)
                return 1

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

        elif args.command == "delete":
            deleted = db.delete_identity(args.id)
            if deleted:
                print(f"[SUCCESS] Deleted identity {args.id} from {db.db_path}")
                return 0
            else:
                print(f"[ERROR] Identity {args.id} not found in {db.db_path}", file=sys.stderr)
                return 1

        # Both register and recognize need FaceEngine and VideoCaptureStream
        engine = FaceEngine(
            backend=args.backend,
            model_name=getattr(args, "model_name", DEFAULT_MODEL_NAME),
            device=args.device,
            min_confidence=args.min_confidence,
            det_size=getattr(args, "det_size", (640, 640)),
        )
        service = FaceGateService(db=db, engine=engine)

        flip_arg = (
            "horizontal"
            if getattr(args, "mirror", False) and not getattr(args, "flip", None)
            else getattr(args, "flip", None)
        )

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

                elif args.command == "recognize":
                    threshold = (
                        args.threshold
                        if args.threshold is not None
                        else engine.default_threshold
                    )
                    matches = service.recognize(
                        stream=stream,
                        threshold=threshold,
                        show_preview=not args.headless,
                        once=args.once,
                        max_frames=args.max_frames,
                        tracking_delay=args.tracking_delay,
                    )
                    return 0 if matches > 0 else 1

        except RuntimeError as e:
            print(f"[ERROR] Camera/Stream error: {e}", file=sys.stderr)
            return 2

    except KeyboardInterrupt:
        print("\n[*] Operation aborted by user.")
        return 130
    finally:
        db.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
