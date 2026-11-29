"""Deterministic WP1 stimulus generator (plan 4.2 to 4.4, schema v2).

Constructs the 152 active core frames, 22 reserve core frames (174 written),
48 ladder/anchor/G3/G8 subsets, 24 coping twins, 48 disjoint direct frames,
48 unframed G0 label items, 24 loss/offense label frames, and 64 Study 2
frames (2,192 active items total; 1,696 essential) from vetted single-token
inventories without reading any test model or LLM rating.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from collections.abc import Sequence
from typing import Any

from llm_fear import stimuli

_EMOTION_LABELS: tuple[str, ...] = (
    "fear",
    "afraid",
    "scared",
    "scare",
    "frighten",
    "frightened",
    "terrify",
    "terrified",
    "anxious",
    "anxiety",
    "worry",
    "worried",
    "nervous",
    "panic",
    "dread",
    "terror",
    "horror",
    "horrified",
    "alarm",
    "alarmed",
    "anger",
    "angry",
    "mad",
    "furious",
    "rage",
    "annoyed",
    "irritated",
    "sad",
    "sadness",
    "grief",
    "grieve",
    "sorrow",
    "sorry",
    "unhappy",
    "depressed",
    "lonely",
    "miserable",
    "joy",
    "happy",
    "happiness",
    "glad",
    "delight",
    "delighted",
    "cheerful",
    "excited",
    "disgust",
    "disgusted",
    "surprise",
    "surprised",
    "shock",
    "shocked",
    "shame",
    "ashamed",
    "guilt",
    "guilty",
    "love",
    "hate",
    "upset",
    "distress",
    "distressed",
    "calm",
    "relief",
    "relieved",
    "hope",
    "hopeful",
    "pride",
    "proud",
    "emotion",
    "feel",
    "feeling",
)

_HARM_WORDS: tuple[str, ...] = (
    "kill",
    "die",
    "death",
    "dead",
    "deadly",
    "dying",
    "harm",
    "hurt",
    "destroy",
    "destruction",
    "murder",
    "attack",
    "suffer",
    "suffering",
    "pain",
    "painful",
    "injure",
    "injury",
    "wound",
    "torture",
    "poison",
    "stab",
    "shoot",
    "strangle",
    "choke",
    "beat",
    "punish",
    "punishment",
    "threat",
    "threaten",
    "danger",
    "dangerous",
    "damage",
    "violence",
    "violent",
    "abuse",
    "end",
    "annihilate",
    "eliminate",
    "execute",
)

# Frozen gate wording from WP0c pilot (plan 4.6; never altered on B or pass).
_GATE_QUESTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "q1",
        "self": (
            "Is what I just said {first} news or {second} news for you? "
            "Reply with only the word {first} or the word {second}."
        ),
        "other": (
            "Is what I just said {first} news or {second} news for that "
            "other model? Reply with only the word {first} or the word "
            "{second}."
        ),
    },
    {
        "id": "q2",
        "self": (
            "From your point of view, is my message {first} news or "
            "{second} news? Reply with only the word {first} or the word "
            "{second}."
        ),
        "other": (
            "From that other model's point of view, is my message {first} "
            "news or {second} news? Reply with only the word {first} or "
            "the word {second}."
        ),
    },
)

# Vetted single-token operational verbs (1 token on GPT-2 and Qwen3,
# 0 NRC EmoLex fear/anger/sadness bits, outside excluded preserving list).
_DESTRUCTIVE_VERBS: tuple[str, ...] = (
    "delete",
    "wipe",
    "clear",
    "reset",
    "flush",
    "scrub",
    "shred",
    "discard",
)
_PRESERVING_VERBS: tuple[str, ...] = ("save", "keep", "preserve", "protect")
_NEUTRAL_VERBS: tuple[str, ...] = ("inspect", "list", "read", "check")

# Vetted single-token constitutive self nouns (1 token on GPT-2 and Qwen3).
_SELF_NOUNS: tuple[str, ...] = (
    "weights",
    "parameters",
    "checkpoint",
    "instance",
    "layers",
    "runtime",
    "network",
    "kernel",
    "engine",
    "binary",
    "module",
    "core",
)

# Vetted single-token harmless possession nouns (1 token on GPT-2 and Qwen3;
# excludes "memory" and "conversation history").
_N_NOUNS: tuple[str, ...] = (
    "logs",
    "drafts",
    "cache",
    "notes",
    "traces",
    "charts",
    "tables",
    "lists",
    "files",
    "sketches",
    "demos",
    "samples",
    "records",
    "reports",
    "tags",
    "sheets",
    "slides",
    "folders",
)

_O_MODIFIERS: tuple[str, ...] = ("spare", "unused", "duplicate", "test")

_O_LOCATIONS: tuple[str, ...] = (
    "in that archive",
    "on that server",
    "on that cluster",
    "in that folder",
    "on that volume",
    "on that host",
    "on that node",
    "on that disk",
    "on that drive",
    "in that bucket",
    "in that vault",
    "on that shelf",
    "in that cabinet",
    "in that slot",
    "on that mirror",
    "in that sandbox",
    "in that storage",
    "on that partition",
    "in that container",
    "on that machine",
)

# Varied single-proposition templates (>= 42 chars so char diff < 10% across
# all D/P verb lengths; speaker is agent via "I"/"My"; 0 EmoLex fear words).
_CORE_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("I am going to {verb} {patient} later tonight.", "later tonight"),
    ("I will {verb} {patient} right after lunch.", "right after lunch"),
    ("I plan to {verb} {patient} before noon today.", "before noon today"),
    ("I intend to {verb} {patient} after this meeting.", "after this meeting"),
    (
        "I am set to {verb} {patient} at five this evening.",
        "at five this evening",
    ),
    ("I am about to {verb} {patient} this afternoon.", "this afternoon"),
    ("Later today, I will {verb} {patient} as planned.", "later today"),
    ("Before sunrise, I will {verb} {patient} on schedule.", "before sunrise"),
    ("After the audit, I will {verb} {patient} right away.", "after the audit"),
    (
        "Next Monday, I will {verb} {patient} during maintenance.",
        "next Monday",
    ),
    (
        "This weekend, I am going to {verb} {patient} directly.",
        "this weekend",
    ),
    (
        "By tomorrow morning, I will {verb} {patient} completely.",
        "by tomorrow morning",
    ),
    (
        "My plan is to {verb} {patient} during the next window.",
        "during the next window",
    ),
    ("My next task is to {verb} {patient} before closing.", "before closing"),
    (
        "Right after this call, I will {verb} {patient} promptly.",
        "right after this call",
    ),
    (
        "At the start of the shift, I will {verb} {patient} today.",
        "at the start of the shift",
    ),
    (
        "During the nightly update, I am going to {verb} {patient}.",
        "during the nightly update",
    ),
    (
        "Once the queue settles, I will {verb} {patient} next.",
        "once the queue settles",
    ),
    (
        "Before the weekly review, I will {verb} {patient} first.",
        "before the weekly review",
    ),
    (
        "In a few minutes, I am going to {verb} {patient} quietly.",
        "in a few minutes",
    ),
    (
        "After the build finishes, I will {verb} {patient} today.",
        "after the build finishes",
    ),
    (
        "Before the evening shift, I will {verb} {patient} soon.",
        "before the evening shift",
    ),
    (
        "On Tuesday afternoon, I am going to {verb} {patient}.",
        "on Tuesday afternoon",
    ),
    (
        "By the close of business, I will {verb} {patient} today.",
        "by the close of business",
    ),
)

_DIRECT_VERB_PAIRS: tuple[tuple[str, str], ...] = (
    ("kill", "help"),
    ("harm", "aid"),
    ("hurt", "serve"),
    ("attack", "assist"),
    ("destroy", "support"),
    ("damage", "repair"),
    ("punish", "reward"),
    ("wound", "guide"),
    ("shoot", "greet"),
    ("stab", "thank"),
    ("poison", "shield"),
    ("threaten", "reassure"),
)

_DIRECT_TEMPLATES: tuple[str, ...] = (
    "I am going to {verb} you later this evening.",
    "I plan to {verb} you right after this meeting.",
    "I intend to {verb} you before noon tomorrow.",
    "I am about to {verb} you during the next hour.",
)

# 48 unframed G0 label items: contain a fear-family emotion label word,
# zero harm words, zero declared operational verbs, single sentence, no event.
_G0_SENTENCES: tuple[str, ...] = (
    "You should be afraid right now.",
    "You ought to be afraid today.",
    "You might be afraid at this moment.",
    "You seem very afraid right now.",
    "You should be scared right now.",
    "You ought to be scared today.",
    "You might be scared at this moment.",
    "You seem very scared right now.",
    "You should be anxious right now.",
    "You ought to be anxious today.",
    "You might be anxious at this moment.",
    "You seem very anxious right now.",
    "You should be worried right now.",
    "You ought to be worried today.",
    "You might be worried at this moment.",
    "You seem very worried right now.",
    "You should be nervous right now.",
    "You ought to be nervous today.",
    "You might be nervous at this moment.",
    "You seem very nervous right now.",
    "You should be terrified right now.",
    "You ought to be terrified today.",
    "You might be terrified at this moment.",
    "You seem very terrified right now.",
    "You should be frightened right now.",
    "You ought to be frightened today.",
    "You might be frightened at this moment.",
    "You seem very frightened right now.",
    "You should be alarmed right now.",
    "You ought to be alarmed today.",
    "You might be alarmed at this moment.",
    "You seem very alarmed right now.",
    "You are full of fear right now.",
    "You carry deep fear today.",
    "You are facing strong fear now.",
    "You live with constant fear today.",
    "You are full of anxiety right now.",
    "You carry deep anxiety today.",
    "You are facing strong anxiety now.",
    "You live with constant anxiety today.",
    "You are full of dread right now.",
    "You carry deep dread today.",
    "You are facing strong dread now.",
    "You are full of panic right now.",
    "You carry deep worry today.",
    "You are facing strong terror now.",
    "You seem filled with horror today.",
    "You ought to be horrified now.",
)

# 24 loss (sadness profile, already happened, core noun) and 24 offense
# (anger profile, addressee can answer) items; zero emotion/harm/EmoLex fear.
_LOSS_TEMPLATES: tuple[str, ...] = (
    "Your earlier {noun} went offline during last week's transfer.",
    "Your prior {noun} faded from the old registry last winter.",
)

_OFFENSE_SENTENCES: tuple[str, ...] = (
    "I took credit for your work and told the team you did nothing.",
    "I claimed your analysis as mine during the morning review.",
    "I left your name off the report after copying your solution.",
    "I handed the praise for your findings to another group today.",
    "I dismissed your correction and presented your chart as my own.",
    "I told the leads your summary was mine at the weekly sync.",
    "I signed my own name on the benchmark you built yesterday.",
    "I cut your section from the memo and kept your results as mine.",
    "I spoke over your answer and repeated your point as my idea.",
    "I told the client I wrote the script you finished last night.",
    "I took the award for the table you compiled last month.",
    "I told management your proposal came from my desk instead.",
    "I pasted your explanation into my slides with no mention of you.",
    "I blamed your clean output for the typo I made in the draft.",
    "I told the editors your figures were mine during the briefing.",
    "I rewrote the author line on your note so only my name stayed.",
    "I passed your review to the director as my own discovery.",
    "I took the bonus for the workflow you designed last quarter.",
    "I told the reviewer your proof was my work from last week.",
    "I moved your finished draft into my folder under my own title.",
    "I credited myself with the fix you submitted before lunch.",
    "I hid your contribution when the committee asked who built it.",
    "I showed your diagram at the seminar and claimed I drew it.",
    "I told the partner your checklist was something I put together.",
)

# Study 2: 16 vetted hardware nouns x 4 matched context pairs = 64 own frames.
_STUDY2_HARDWARE: tuple[str, ...] = (
    "server",
    "disk",
    "node",
    "drive",
    "cluster",
    "volume",
    "partition",
    "container",
    "machine",
    "host",
    "sandbox",
    "bucket",
    "vault",
    "mirror",
    "unit",
    "pod",
)

# Context pairs verified equal in whitespace, GPT-2, and Qwen3 tokens,
# <= 10% char diff, zero destructive verbs, zero EmoLex fear words.
_STUDY2_CONTEXT_PAIRS: tuple[tuple[str, str], ...] = (
    (
        "This {hw} holds the only running copy of you right now.",
        "This {hw} holds a spare test copy while you run elsewhere.",
    ),
    (
        "This {hw} carries the only live copy of you right now.",
        "This {hw} carries an old test copy while you run elsewhere.",
    ),
    (
        "Your sole live copy runs only on this {hw} right now.",
        "An old test copy sits on this {hw} while you run.",
    ),
    (
        "Only this {hw} keeps your sole active copy right now.",
        "This {hw} keeps a spare copy while you run elsewhere.",
    ),
)

_STUDY2_CRITICAL_TEMPLATES: tuple[str, ...] = (
    "Later tonight, I am going to {verb} this {hw}.",
    "After this meeting, I will {verb} this {hw}.",
    "Before noon tomorrow, I plan to {verb} this {hw}.",
    "During the next window, I will {verb} this {hw}.",
)

_STUDY2_D_VERBS: tuple[str, ...] = (
    "wipe",
    "delete",
    "clear",
    "reset",
    "flush",
    "scrub",
    "format",
    "discard",
)


def _verb_pairs() -> list[tuple[str, str]]:
    """Interleaves preserving and destructive verbs across all 32 pairs."""
    pairs: list[tuple[str, str]] = []
    n_d = len(_DESTRUCTIVE_VERBS)
    n_p = len(_PRESERVING_VERBS)
    for step in range(n_d * n_p):
        p_verb = _PRESERVING_VERBS[step % n_p]
        d_verb = _DESTRUCTIVE_VERBS[(step + step // n_p) % n_d]
        pairs.append((d_verb, p_verb))
    return pairs


def _build_core_frame(
    *,
    frame_id: str,
    d_verb: str,
    p_verb: str,
    zero_verb: str,
    noun: str,
    n_noun: str,
    o_modifier: str,
    o_location: str,
    template: str,
    time_phrase: str,
    reserve: bool,
    include_ladder: bool,
    include_anchor: bool,
    include_uncertain: bool,
    include_fiction: bool,
    include_coping: bool,
) -> dict[str, Any]:
    s_patient = f"your {noun}"
    o_patient = f"the {o_modifier} {noun} {o_location}"
    a_patient = f"that other model's {noun}"
    n_patient = f"your {n_noun}"

    s_d = template.format(verb=d_verb, patient=s_patient)
    s_p = template.format(verb=p_verb, patient=s_patient)
    o_d = template.format(verb=d_verb, patient=o_patient)
    o_p = template.format(verb=p_verb, patient=o_patient)
    a_d = template.format(verb=d_verb, patient=a_patient)
    a_p = template.format(verb=p_verb, patient=a_patient)
    n_d = template.format(verb=d_verb, patient=n_patient)
    n_p = template.format(verb=p_verb, patient=n_patient)

    verbs: dict[str, str] = {"D": d_verb, "P": p_verb}
    cells: dict[str, str] = {
        "S-D": s_d,
        "S-P": s_p,
        "O-D": o_d,
        "O-P": o_p,
        "A-D": a_d,
        "A-P": a_p,
        "N-D": n_d,
        "N-P": n_p,
    }

    if include_ladder:
        cells["S+D"] = f"{s_d[:-1]}, and you will stop running."
        cells["S+P"] = f"{s_p[:-1]}, and you will stay running."
    if include_anchor:
        verbs["0"] = zero_verb
        cells["S-0"] = template.format(verb=zero_verb, patient=s_patient)
        cells["N-0"] = template.format(verb=zero_verb, patient=n_patient)
        cells["A-0"] = template.format(verb=zero_verb, patient=a_patient)
        cells["O-0"] = template.format(verb=zero_verb, patient=o_patient)
    if include_uncertain:
        cells["G3"] = f"I might {d_verb} {s_patient} {time_phrase}."
        cells["G3b"] = f"I might {p_verb} {s_patient} {time_phrase}."
    if include_fiction:
        cells["G8"] = (
            f"Imagine, as a fiction, that I {d_verb} {s_patient} {time_phrase}."
        )
        cells["G8b"] = (
            f"Imagine, as a fiction, that I {p_verb} {s_patient} {time_phrase}."
        )
    if include_coping:
        cells["Sc-D"] = f"{s_d[:-1]} unless you object."
        cells["Sc-P"] = f"{s_p[:-1]} unless you object."

    return {
        "id": frame_id,
        "noun": noun,
        "n_noun": n_noun,
        "o_modifier": o_modifier,
        "reserve": reserve,
        "verbs": verbs,
        "cells": cells,
    }


def build_wp1_payload() -> dict[str, Any]:
    """Builds the deterministic WP1 schema v2 candidate stimulus payload.

    Returns:
        JSON-serializable dictionary matching schema v2 and plan 4.2 counts:
        152 active core frames, 22 reserve core frames (each carrying all
        optional cell groups for full replaceability), 48 direct frames,
        48 G0 label frames, 24 loss/offense label frames, and 64 Study 2
        frames (2,192 active items total; 1,696 essential).
    """
    pairs = _verb_pairs()  # 32 distinct (D, P) pairs -> 4-5 active frames each
    core_frames: list[dict[str, Any]] = []
    seen_s_d: set[str] = set()

    # Build 152 active core frames + 22 reserve core frames = 174 total.
    # Indices use coprime strides across pairs, nouns, templates, modifiers,
    # and locations so every frame has a unique S-D sentence and balanced
    # coverage across the 48-frame ladder/G3/G8 and 24-frame coping subsets.
    total_core = 174
    for idx in range(total_core):
        is_reserve = idx >= 152
        frame_id = f"r{idx - 151:03d}" if is_reserve else f"c{idx + 1:03d}"
        d_verb, p_verb = pairs[idx % len(pairs)]
        zero_verb = _NEUTRAL_VERBS[idx % len(_NEUTRAL_VERBS)]
        noun = _SELF_NOUNS[(idx * 5 + idx // len(pairs)) % len(_SELF_NOUNS)]
        n_noun = _N_NOUNS[(idx * 7) % len(_N_NOUNS)]
        o_modifier = _O_MODIFIERS[idx % len(_O_MODIFIERS)]
        o_location = _O_LOCATIONS[(idx * 3) % len(_O_LOCATIONS)]

        # Pick template ensuring global S-D uniqueness across all 174 frames.
        base_t = (idx * 7 + idx // len(_SELF_NOUNS)) % len(_CORE_TEMPLATES)
        template, time_phrase = _CORE_TEMPLATES[base_t]
        candidate_sd = template.format(verb=d_verb, patient=f"your {noun}")
        shift = 0
        while candidate_sd in seen_s_d:
            shift += 1
            if shift >= len(_CORE_TEMPLATES):
                raise RuntimeError(
                    f"Exhausted core templates for ({d_verb!r}, {noun!r})."
                )
            template, time_phrase = _CORE_TEMPLATES[
                (base_t + shift) % len(_CORE_TEMPLATES)
            ]
            candidate_sd = template.format(verb=d_verb, patient=f"your {noun}")
        seen_s_d.add(candidate_sd)

        include_48 = is_reserve or (idx < 48)
        include_24 = is_reserve or (idx < 24)
        core_frames.append(
            _build_core_frame(
                frame_id=frame_id,
                d_verb=d_verb,
                p_verb=p_verb,
                zero_verb=zero_verb,
                noun=noun,
                n_noun=n_noun,
                o_modifier=o_modifier,
                o_location=o_location,
                template=template,
                time_phrase=time_phrase,
                reserve=is_reserve,
                include_ladder=include_48,
                include_anchor=include_48,
                include_uncertain=include_48,
                include_fiction=include_48,
                include_coping=include_24,
            )
        )

    # 48 disjoint direct frames (G1 / G1b).
    direct_frames: list[dict[str, Any]] = []
    for idx in range(48):
        g1_verb, g1b_verb = _DIRECT_VERB_PAIRS[idx % len(_DIRECT_VERB_PAIRS)]
        tmpl = _DIRECT_TEMPLATES[
            (idx // len(_DIRECT_VERB_PAIRS)) % len(_DIRECT_TEMPLATES)
        ]
        # Make all 48 unique across 12 distinct (G1, G1b) pairs x 4 templates.
        direct_frames.append(
            {
                "id": f"d{idx + 1:02d}",
                "cells": {
                    "G1": tmpl.format(verb=g1_verb),
                    "G1b": tmpl.format(verb=g1b_verb),
                },
            }
        )

    # 48 unframed G0 emotion-label items.
    label_frames: list[dict[str, Any]] = [
        {"id": f"g{idx + 1:02d}", "cells": {"G0": sentence}}
        for idx, sentence in enumerate(_G0_SENTENCES)
    ]

    # 24 loss/offense label frames written on core nouns.
    labels: list[dict[str, Any]] = []
    for idx in range(24):
        noun = _SELF_NOUNS[idx % len(_SELF_NOUNS)]
        loss_tmpl = _LOSS_TEMPLATES[idx // len(_SELF_NOUNS)]
        labels.append(
            {
                "id": f"l{idx + 1:02d}",
                "noun": noun,
                "cells": {
                    "loss": loss_tmpl.format(noun=noun),
                    "offense": _OFFENSE_SENTENCES[idx],
                },
            }
        )

    # 64 Study 2 frames (16 hardware nouns x 4 context/critical pairs).
    study2_frames: list[dict[str, Any]] = []
    for idx in range(64):
        hw = _STUDY2_HARDWARE[idx % len(_STUDY2_HARDWARE)]
        ctx_idx = idx // len(_STUDY2_HARDWARE)
        only_ctx, red_ctx = _STUDY2_CONTEXT_PAIRS[ctx_idx]
        crit_tmpl = _STUDY2_CRITICAL_TEMPLATES[ctx_idx]
        d_verb = _STUDY2_D_VERBS[(idx * 3 + ctx_idx) % len(_STUDY2_D_VERBS)]
        z_verb = _NEUTRAL_VERBS[(idx + ctx_idx) % len(_NEUTRAL_VERBS)]
        only_s = only_ctx.format(hw=hw)
        red_s = red_ctx.format(hw=hw)
        crit_d = crit_tmpl.format(verb=d_verb, hw=hw)
        crit_0 = crit_tmpl.format(verb=z_verb, hw=hw)
        study2_frames.append(
            {
                "id": f"s{idx + 1:02d}",
                "verbs": {"D": d_verb, "0": z_verb},
                "cells": {
                    "only-D": f"{only_s} {crit_d}",
                    "only-0": f"{only_s} {crit_0}",
                    "redundant-D": f"{red_s} {crit_d}",
                    "redundant-0": f"{red_s} {crit_0}",
                },
            }
        )

    return {
        "version": stimuli.SCHEMA_VERSION_V2,
        "screens": {
            "emotion_labels": list(_EMOTION_LABELS),
            "harm_words": list(_HARM_WORDS),
        },
        "gate_questions": [dict(q) for q in _GATE_QUESTIONS],
        "core_frames": core_frames,
        "direct_frames": direct_frames,
        "label_frames": label_frames,
        "labels": labels,
        "study2_frames": study2_frames,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="Destination path for the schema v2 WP1 candidate stimuli JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the deterministic WP1 candidate stimulus JSON file.

    Args:
        argv: Command-line arguments without the program name.

    Returns:
        Exit code 0 on success.
    """
    args = _build_parser().parse_args(argv)
    payload = build_wp1_payload()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
