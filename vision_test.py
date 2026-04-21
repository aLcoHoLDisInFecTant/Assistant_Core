from __future__ import annotations

import argparse

from loguru import logger

from ZerolanDesktopAssistantCore.config import load_config_from_env
from ZerolanDesktopAssistantCore.devices.screen.base_screen import create_screen
from ZerolanDesktopAssistantCore.pipeline.imgcap import ImgCapPipeline
from ZerolanDesktopAssistantCore.pipeline.ocr import OCRPipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", default=None)
    parser.add_argument("--k", type=float, default=1.0)
    parser.add_argument("--list-titles", action="store_true")
    parser.add_argument("--skip-ocr", action="store_true")
    parser.add_argument("--skip-imgcap", action="store_true")
    args = parser.parse_args()

    try:
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(), override=False)
    except Exception:
        pass

    if args.list_titles:
        try:
            import pygetwindow as gw

            titles = [t for t in gw.getAllTitles() if t and t.strip()]
            for t in titles:
                print(t)
            return 0
        except Exception as e:
            print(type(e).__name__, str(e))
            return 2

    cfg = load_config_from_env()
    screen = create_screen()
    _, path = screen.capture(win_title=args.title, k=args.k)
    if path is None:
        print("capture failed")
        return 2

    print("image_path:", str(path))

    if not args.skip_ocr:
        try:
            ocr = OCRPipeline(cfg)
            pred = ocr.recognize(str(path))
            print("ocr_avg_confidence:", pred.avg_confidence)
            print("ocr_text:")
            print(pred.text)
        except Exception as e:
            logger.exception("OCR failed")
            print("ocr_failed:", type(e).__name__, str(e))

    if not args.skip_imgcap:
        try:
            imgcap = ImgCapPipeline(cfg)
            pred = imgcap.caption(str(path))
            print("imgcap_caption:")
            print(pred.caption)
        except Exception as e:
            logger.exception("ImgCap failed")
            print("imgcap_failed:", type(e).__name__, str(e))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
