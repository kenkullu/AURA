from core.logger import setup_logger


def test_logger_initializes():
    logger = setup_logger()

    assert logger.name == "AURA"
    assert logger.level == 20


def test_logger_writes_message():
    logger = setup_logger()

    logger.info("Automated test message")

    assert logger.hasHandlers()