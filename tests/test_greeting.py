from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent.greeting import greeting, main
from robot_agent.identity import UserProfile, resolve_user
from robot_agent.interrupt import Interrupted
from robot_agent.storage import connect


class GreetingTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.path = root / "test.sqlite3"
        self.store = self.enterContext(closing(connect(self.path)))
        self.now = datetime(2026, 12, 25, 12, tzinfo=UTC)

    def person(self, name):
        return UserProfile(self.store.create_user(name), name)

    def wake(self, person, *, request="", **delta):
        return greeting(
            self.store,
            person,
            request=request,
            now=self.now + timedelta(**delta),
        )

    def test_short_return_later_today_and_another_day_after_restart(self):
        person = self.person("Юра")
        self.assertEqual(self.wake(person), "Привіт, Юра!")
        self.assertEqual(self.wake(person, seconds=50), "Слухаю.")
        self.assertEqual(self.wake(person, minutes=10), "Я тут. Слухаю.")
        self.assertEqual(self.wake(person, hours=2), "Знову привіт, Юра!")
        self.store.close()
        self.store = self.enterContext(closing(connect(self.path)))
        self.assertEqual(self.wake(person, days=1), "Привіт, Юра! Як справи?")

    def test_one_breath_request_records_only_its_owners_wake(self):
        owner = self.person("Марія")
        other = self.person("Ірина")
        self.assertEqual(self.wake(owner, request="Котра година?"), "")
        self.assertEqual(self.wake(other, seconds=10), "Привіт, Ірина!")
        self.assertEqual(self.wake(owner, seconds=15), "Слухаю.")

    def test_fallback_names_and_untrusted_text_stay_out_of_speech(self):
        for name in (resolve_user().display_name, "Стоп!", "<speak>", "id-123"):
            with self.subTest(name=name):
                self.assertEqual(self.wake(self.person(name)), "Привіт!")

    def change(self, owner, responses, *flags):
        with (
            patch("builtins.input", side_effect=responses),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            return main(["--db", str(self.path), "--user-id", owner, *flags])

    def test_custom_address_is_confirmed_per_profile_and_clearable(self):
        profile = resolve_user()
        owner = profile.user_id
        session = self.store.ensure_session(owner, profile.display_name)
        self.assertEqual(self.change(owner, ["Юро", "YES"]), 0)
        self.assertEqual(self.wake(profile), "Привіт, Юро!")
        self.assertEqual(self.wake(self.person("Оля")), "Привіт, Оля!")
        self.assertEqual(self.change(owner, ["YES"], "--clear"), 0)
        self.assertEqual(self.wake(profile, hours=3), "Знову привіт!")
        self.assertEqual(self.store.user_display_name(owner), profile.display_name)
        self.assertEqual(self.store.list_sessions(owner)[0][0], session)

    def test_declined_invalid_or_unknown_target_cannot_change_address(self):
        person = self.person("Марія")
        self.assertEqual(self.change(person.user_id, ["Ірино", "NO"]), 1)
        self.assertEqual(self.change(person.user_id, ["Робот, стоп!"]), 1)
        self.assertEqual(self.change("missing", []), 1)
        self.assertEqual(self.wake(person), "Привіт, Марія!")

    def test_lost_identity_rolls_back_the_wake_before_any_greeting(self):
        person = self.person("Ірина")
        self.store.check_access = Mock(side_effect=[None, Interrupted])
        with self.assertRaises(Interrupted):
            self.wake(person)
        self.store.check_access = None
        self.assertEqual(self.wake(person, seconds=10), "Привіт, Ірина!")
