import json

with open('outputs/stage2/candidate_clips.json', encoding='utf-8') as f:
    d = json.load(f)

print(f"Total candidates : {d['total_candidates']}")
print(f"Seconds analysed : {d['total_seconds_analysed']}")
pct = d['seconds_discarded'] / d['total_seconds_analysed'] * 100
print(f"Seconds discarded: {d['seconds_discarded']} ({pct:.1f}%)")
print(f"Seconds scored   : {d['seconds_scored']}")
print()
for c in d['clips']:
    ss = int(c['start_s'])
    es = int(c['end_s'])
    start_str = f"{ss//60:02d}:{ss%60:02d}"
    end_str   = f"{es//60:02d}:{es%60:02d}"
    print(
        f"Rank {c['rank']:2d}: {start_str} -> {end_str} "
        f"[{c['duration_s']}s]  score={c['mean_score']:.1f} "
        f"peak={c['peak_score']:.1f}  "
        f"speech={c.get('speech_density', 0):.0%}  "
        f"scene_chg={c['n_scene_changes']}"
    )
