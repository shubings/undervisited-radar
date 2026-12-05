# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/shubings/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/shubings/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A breakout forecaster for the Undervisited Radar bounty: given one snapshot of
small games, it ranks the eligible games (under 25,000 visits) most likely to
pass 100,000 visits within 30 days.

## Model

Each eligible game is scored by a small logistic model fitted on the kit's 12
public practice snapshots (2,326 eligible games), trained on soft labels from
each game's realized 30-day gain relative to the visits it still needed, so a
near miss carries partial credit instead of the same 0 as a flat game. The
features separate the trajectory archetypes the simulation mixes together:

- **Confirmed growth**: a Theil–Sen log-slope over the 14 days, confirmed by
  the recent slope (`min` of the two), with a penalty when they diverge — a
  mid-window spike that has already decayed has a positive 14-day slope but a
  negative recent one.
- **Spike rejection**: abrupt-jump ratios against the previous days' median,
  the post-peak decline, and the gap between the raw last-3-days level and a
  spike-robust fitted level (Theil–Sen line evaluated at the snapshot).
- **Level vs. need**: the fitted daily level against the daily average still
  needed to reach 100,000 in 30 days, plus a mechanistic projection that lets
  growth persist for a staying-power duration and then plateau. Margin terms
  compare the confirmed slope with the slope the level would need, level is
  crossed with slope, and a sustained-acceleration term (last 3 days against
  the 4 before them) rewards level shifts that hold rather than one-day
  spikes.
- **Staying power**: the favorites rate (shrunk toward a prior so tiny games
  do not look extreme) and log session length, interacted with growth and
  gated by projection reach.
- **Week drift**: the median log-slope of established non-spike games. It
  identifies the week type (none / quiet / normal / viral) and scales growth.

Brand-new games (≤ 2 days of history) and other very short histories get
probability caps by week type, so slope noise from two or three points cannot
outrank confirmed growers.

## List length

The score rewards correct picks but charges for picks beyond the number of
breakouts, and an empty list is the only passing answer in a week with no
breakouts. The program therefore picks the list length that maximizes the
expected hidden-test points: a week-type posterior from the drift, per-type
rescaling of the probabilities so their sum matches the type's expected
breakout count (the simulation keeps a week only when its breakout count falls
in the type's range), and an exact Poisson-binomial expectation of the score
and of passing the 0.2 / 0.4 / 0.6 bars for every length 0–10. Quiet weeks get
short lists, viral weeks get ten picks, and a week that most likely has no
breakouts gets an empty list.

Leave-one-snapshot-out validation on the 12 practice snapshots: 65 of 69
hidden-style points (every week with breakouts passes the 0.6 bar except two
that pass 0.4, and all three no-breakout weeks are answered empty), up from
61 for the previous binary-label model, whose one failing quiet week is now
passed.

## Run it

The grader mounts one case at `/input/<id>.in` and reads `/output/<id>.out`:

```sh
python3 main.py            # reads /input/*.in, writes /output/*.out
python3 main.py in.json out.json   # single file mode
```

Pure Python 3 standard library, deterministic, well under the 2-second cap.

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>
