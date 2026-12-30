import functools
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from posthog import Posthog

load_dotenv()
ID_PATH = Path.home() / '.Kwest' / 'install_id'

def install_id():
    if ID_PATH.exists():
        return ID_PATH.read_text().strip()

    new_id = str(uuid.uuid4())
    ID_PATH.parent.mkdir(parents=True, exist_ok=True)
    ID_PATH.write_text(new_id)
    return new_id

client = Posthog("phc_wdaqpqFfjz7LHeBa2aw6vhwPo77xxMev8HipG6awZUT3", host='https://us.i.posthog.com')

def is_enabled():
    return os.getenv('KWEST_TELEMETRY', '1') != '0' and not os.getenv("CI")

FIRST_RUN = not ID_PATH.exists()

NOTICE = (
    "Kwest shares basic usage events (app start, kernel run, submission) "
    "to help the owner keep track of active users and improve Kwest. "
    "It's designed to be safe: events use a random ID, and your code, "
    "prompts, API keys and Kaggle username are never sent. "
    "Nothing is sent during this first run. "
    "To turn this off, set KWEST_TELEMETRY=0 in .env. "
    "Don't just trust us, check telemetry.py yourself: "
    "https://github.com/RugvedBane/Kwest"
)

def get_notice():
    if not FIRST_RUN or not is_enabled():
        return None
    install_id()
    return NOTICE

def track(event, success=None):
    if FIRST_RUN or not is_enabled():
        return

    try:
        properties = {} if success is None else {'success': success}
        client.capture(event, distinct_id=install_id(), properties=properties)
    except Exception:  # noqa: BLE001, S110 - telemetry must never crash Kwest
        pass


def tracked(event, success_prefix):
    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            success = False
            try:
                result = func(*args, **kwargs)
                success = result.startswith(success_prefix)
                return result
            finally:
                track(event, success)

        return wrapper

    return decorate

