import argparse
import sys
from typing import Optional, Sequence

from facegate.capture import VideoCaptureStream
from facegate.database import FaceDatabase
from facegate.engine import FaceEngine
from facegate.service import FaceGateService


def _parse_camera_arg(val: str) -> int | str:
    """Parse camera argument as integer index if possible, otherwise string path."""
    try:
        return int(val)
    except ValueError:
        return val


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

    # 4. Delete subcommand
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
            device=args.device,
            min_confidence=args.min_confidence,
        )
        service = FaceGateService(db=db, engine=engine)

        flip_arg = (
            "horizontal"
            if getattr(args, "mirror", False) and not getattr(args, "flip", None)
            else getattr(args, "flip", None)
        )

        try:
            with VideoCaptureStream(
                device_index=args.camera, flip_mode=flip_arg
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
