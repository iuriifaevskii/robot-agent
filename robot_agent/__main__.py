import argparse

from robot_agent.cli import main

parser = argparse.ArgumentParser(description="Personal text and voice agent")
parser.add_argument(
    "--voice", action="store_true", help="talk using local Whisper and Piper"
)
parser.add_argument(
    "--registered",
    action="store_true",
    help="hands-free voice with local face verification after wake",
)
parser.add_argument(
    "--pi",
    action="store_true",
    help="use AGENT_MODE from the Pi launcher, defaulting to voice",
)
args = parser.parse_args()
main(voice=args.voice, registered=args.registered, pi=args.pi)
