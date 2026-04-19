import time

from loguru import logger

from ZerolanDesktopAssistantCore.bot import DesktopAssistantBot
from ZerolanDesktopAssistantCore.config import load_config_from_env


def main() -> None:
    cfg = load_config_from_env()
    bot = DesktopAssistantBot(cfg)
    bot.start()
    try:
        logger.info("Running. Commands: /screen <title>, /remember <text>, /clear")
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        bot.stop()


if __name__ == "__main__":
    main()

