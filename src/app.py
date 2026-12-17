"""Launch the offline dashboard or its optional Tk interface."""
import argparse
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def build_window(bundle):
    if __package__:
        from .classic import build_window as build
    else:
        from classic import build_window as build
    return build(bundle)


def notify(message):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, message, "SurgeScope", 0x30)
    else:
        print(message, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classic", "--native", action="store_true")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    if not args.classic:
        try:
            if __package__:
                from .dashboard import run
            else:
                from dashboard import run
        except ImportError as exc:
            notify(f"{exc}\nInstall requirements.txt for the full dashboard. Opening classic mode.")
        else:
            return run(args.reports)
    import joblib
    window, _, _ = build_window(joblib.load(args.reports / "model.joblib"))
    window.mainloop()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        traceback.print_exc()
        notify(f"تعذّر تشغيل التطبيق. راجع ملفات النموذج والمكتبات.\n"
               f"Check the model, reports and requirements.txt.\n{type(exc).__name__}: {exc}")
        sys.exit(1)
