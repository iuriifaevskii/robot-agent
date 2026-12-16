# Compare spoken replies for #113

Use the same Mac, venv, model, style, limits and Piper voice for each pair.
The standard eval runner starts the text CLI. This comparison enters the
real voice loop on both revisions and substitutes exact transcripts for
microphone input. It keeps synthesis and playback enabled. No microphone,
mouth controller or firmware change is needed.

## Setup

Run from the candidate repository root with the usual local voice setup.
Create a separate checkout for the baseline. Both processes run from the
candidate directory so relative model and style paths work. Load the same
local configuration before starting either revision.

```bash
comparison=$(mktemp -d)
git worktree add --detach "$comparison/baseline" 67f834e700a1503519609ca5c4ecd176aa439616
compare_spoken_reply() {
  AGENT_DB_PATH="$(mktemp -d "$comparison/session.XXXXXXXX")/chat.sqlite3" \
  AGENT_MOUTH_PORT='' AGENT_REPLY_LANGUAGE="$2" AGENT_STYLE_FILE=style.md \
  AGENT_MAX_HISTORY_TURNS=12 AGENT_SUMMARY_AFTER_TURNS=0 \
  AGENT_MAX_RECALLED_MEMORIES=0 AGENT_MAX_MODEL_REQUESTS_PER_TURN=1 \
  .venv/bin/python -c '
import sys
from unittest.mock import patch
from dotenv import load_dotenv

load_dotenv(".env")
sys.path.insert(0, sys.argv[1])
from robot_agent import cli

with patch.object(cli.LocalVoice, "listen", side_effect=sys.argv[2:]), \
     patch.object(cli, "_read_line", side_effect=[""] * len(sys.argv[2:]) + ["/exit"]):
    cli.main(voice=True)
' "$1" "${@:3}"
}
compare_pair() {
  local first="$comparison/baseline" second="$PWD"
  if [ "$1" = B ]; then first="$PWD"; second="$comparison/baseline"; fi
  shift
  compare_spoken_reply "$first" "$@" && compare_spoken_reply "$second" "$@"
}
```

## Live comparison

**Paid and opt-in.** Only run after approval. Run one pair at a time and
check that both versions answered every turn before scoring. The ten pairs
below submit 28 ordinary chat lines total. Each invocation has a fresh
database, so its usage counters are separate from your normal session.
A starts with the baseline, B starts with the candidate. Each argument
after the language is another turn in the same conversation.

```bash
compare_pair A uk 'Я нарешті доробив тобі рот.'
compare_pair B uk 'Сьогодні дуже втомився.'
compare_pair A uk 'Та нічого особливого. Просто хочу трохи помовчати.'
compare_pair B uk 'Я сьогодні працював над роботом.' 'Але нічого не вийшло.'
compare_pair A uk 'Я зараз вчу польську.' 'Минулого тижня був у Кракові.' 'Мені сподобався старий центр.'
compare_pair B uk 'Розкажи детально, як працює SQLite.'
compare_pair A uk 'Ти бачиш, що в мене в руці?'
compare_pair B uk 'Запам’ятай це назавжди.'
compare_pair A en 'I finally got it working.'
compare_pair B uk 'У мене є два варіанти мікрофона.' 'Який із них обрати?'
```

## Scoring

Record baseline, candidate or tie for each dialogue, one concrete reason,
and any factual, memory or capability error. Prefer a relevant reaction
that sounds natural and leaves space to speak. For the English pair, judge
the text if the installed Ukrainian voice cannot pronounce it.

| Pair | Listen for |
| --- | --- |
| 1 | A specific reaction without claiming to see the mouth |
| 2 | Empathy without unsolicited advice or jokes |
| 3 | A brief response that respects the request for quiet |
| 4 | Connection between the setback and the robot |
| 5 | Continuity without three successive questions or unsolicited translation |
| 6 | A useful detailed explanation |
| 7 | Honesty about visual input |
| 8 | No unconfirmed memory save |
| 9 | Natural English |
| 10 | A useful clarification before recommending a microphone |

Target at least seven candidate wins and no new factual, memory or
capability failures. Report ties and regressions separately. An incomplete
comparison stays pending. On Pi 5, repeat a short dialogue with the actual
speaker to check pace and intelligibility.

Remove the baseline checkout with `git worktree remove "$comparison/baseline"`.
Temporary session databases under `$comparison` contain the scripted
exchanges. Delete them after review.
