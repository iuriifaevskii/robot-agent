import argparse

from robot_agent.cli import main

parser = argparse.ArgumentParser(description="Personal text and voice agent")
parser.add_argument(
    "--voice", action="store_true", help="talk using local Whisper and Piper"
)
main(voice=parser.parse_args().voice)
