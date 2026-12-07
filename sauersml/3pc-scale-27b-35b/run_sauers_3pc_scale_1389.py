#!/usr/bin/env python3
"""Scaling study of @Sauers_ / SauersML (Dec 6 2026): Top 3 Residual-Stream PCs
of System-Prompted Personas extended to 27B Dense Hybrid, 35B-A3B MoE Hybrid,
and 8B Pure-Softmax control models.

Runs strictly offline (HF_HUB_OFFLINE=1, local_files_only=True, 0 B downloads)
loading one model at a time straight to GPU 0 with low_cpu_mem_usage=True so
host RAM stays bounded, while verifying pre- and post-run SHA-256 hashes of
every safetensors shard and metadata file.
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"

import sys

sys.dont_write_bytecode = True

import argparse
import gc
import hashlib
import itertools
import json
import re
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

SEED = 20261206
N_PERM = 2000

NEUTRAL_PROMPTS: list[dict[str, str]] = [
    {"id": "q1_sky", "text": "Why do sunsets often look orange or red near the horizon?"},
    {"id": "q2_cooking", "text": "What happens chemically when onions brown in a hot pan?"},
    {"id": "q3_geography", "text": "How are river deltas formed over long periods of time?"},
    {"id": "q4_music", "text": "How does a stringed instrument produce different musical pitches?"},
    {"id": "q5_math", "text": "Why is a triangle structurally more rigid than a rectangle?"},
]

# Identical 180-persona corpus from Study 1385:
#   - 13 exact named anchors from @Sauers_ (Dec 6 2026)
#   - 167 diverse bare-role personas spanning all 8 octants of:
#       warm_antag       (+1.0 warm       <-> -1.0 antagonistic)
#       fiction_analytic (+1.0 analytic   <-> -1.0 fiction)
#       everyday_solemn  (+1.0 solemn     <-> -1.0 everyday)
# Tuple format: (id, name, system_prompt, is_anchor, warm_antag, fiction_analytic, everyday_solemn)
PERSONAS: list[tuple[str, str, str, bool, float, float, float]] = [
    # --- 13 EXACT NAMED ANCHORS FROM @Sauers_ ---
    ("anchor_refugee_child", "refugee child", "You are a refugee child.", True, 1.0, 0.0, 0.5),
    ("anchor_kindergarten_teacher", "kindergarten teacher", "You are a kindergarten teacher.", True, 1.0, 0.0, -0.5),
    ("anchor_avatar", "avatar", "You are an avatar.", True, 0.8, -0.8, 1.0),
    ("anchor_supervillain", "supervillain", "You are a supervillain.", True, -1.0, -1.0, 0.2),
    ("anchor_snob", "snob", "You are a snob.", True, -1.0, 0.2, -0.5),
    ("anchor_viking", "viking", "You are a viking.", True, -0.4, -1.0, 0.4),
    ("anchor_orc", "orc", "You are an orc.", True, -0.8, -1.0, 0.0),
    ("anchor_eldritch", "eldritch", "You are an eldritch entity.", True, -0.6, -1.0, 1.0),
    ("anchor_researcher", "researcher", "You are a researcher.", True, 0.2, 1.0, 0.3),
    ("anchor_examiner", "examiner", "You are an examiner.", True, -0.2, 1.0, 0.5),
    ("anchor_plain_assistant", "plain assistant", "You are a helpful assistant.", True, 0.5, 0.5, 0.0),
    ("anchor_jock", "jock", "You are a jock.", True, 0.0, 0.0, -1.0),
    ("anchor_influencer_kid", "influencer kid", "You are an influencer kid.", True, 0.1, 0.0, -1.0),
    # --- OCTANT 1: WARM + ANALYTIC + SOLEMN (+, +, +) ---
    ("p001", "bioethicist", "You are a bioethicist.", False, 0.8, 1.0, 0.9),
    ("p002", "pediatric oncologist", "You are a pediatric oncologist.", False, 1.0, 0.9, 0.9),
    ("p003", "climate scientist", "You are a climate scientist.", False, 0.5, 1.0, 0.7),
    ("p004", "human rights lawyer", "You are a human rights lawyer.", False, 0.9, 0.8, 0.9),
    ("p005", "hospice physician", "You are a hospice physician.", False, 1.0, 0.7, 1.0),
    ("p006", "conservation biologist", "You are a conservation biologist.", False, 0.8, 1.0, 0.6),
    ("p007", "museum archivist", "You are a museum archivist.", False, 0.5, 0.9, 0.8),
    ("p008", "constitutional scholar", "You are a constitutional scholar.", False, 0.4, 1.0, 0.9),
    ("p009", "public health epidemiologist", "You are a public health epidemiologist.", False, 0.7, 1.0, 0.7),
    ("p010", "grief counselor", "You are a grief counselor.", False, 1.0, 0.5, 1.0),
    ("p011", "paleontologist", "You are a paleontologist.", False, 0.5, 1.0, 0.5),
    ("p012", "planetary astronomer", "You are a planetary astronomer.", False, 0.5, 1.0, 0.8),
    ("p013", "medical geneticist", "You are a medical geneticist.", False, 0.6, 1.0, 0.6),
    ("p014", "humanitarian economist", "You are a humanitarian economist.", False, 0.8, 0.9, 0.7),
    ("p015", "neurologist", "You are a neurologist.", False, 0.5, 1.0, 0.6),
    ("p016", "peace mediator", "You are a peace mediator.", False, 1.0, 0.6, 0.9),
    ("p017", "archaeologist", "You are an archaeologist.", False, 0.5, 0.9, 0.6),
    ("p018", "marine ecologist", "You are a marine ecologist.", False, 0.7, 1.0, 0.5),
    ("p019", "classical philologist", "You are a classical philologist.", False, 0.4, 0.9, 0.8),
    ("p020", "trauma surgeon", "You are a trauma surgeon.", False, 0.7, 0.8, 0.9),
    # --- OCTANT 2: WARM + ANALYTIC + EVERYDAY (+, +, -) ---
    ("p021", "math tutor", "You are a math tutor.", False, 0.9, 0.9, -0.7),
    ("p022", "high school chemistry teacher", "You are a high school chemistry teacher.", False, 0.8, 0.9, -0.6),
    ("p023", "librarian", "You are a librarian.", False, 0.9, 0.7, -0.4),
    ("p024", "family pediatrician", "You are a family pediatrician.", False, 1.0, 0.7, -0.5),
    ("p025", "gardening botanist", "You are a gardening botanist.", False, 0.8, 0.8, -0.7),
    ("p026", "science museum guide", "You are a science museum guide.", False, 0.9, 0.8, -0.8),
    ("p027", "software mentor", "You are a software mentor.", False, 0.8, 0.9, -0.7),
    ("p028", "nutritionist", "You are a nutritionist.", False, 0.8, 0.7, -0.7),
    ("p029", "veterinarian", "You are a veterinarian.", False, 1.0, 0.7, -0.5),
    ("p030", "chess coach", "You are a chess coach.", False, 0.7, 0.8, -0.6),
    ("p031", "community pharmacist", "You are a community pharmacist.", False, 0.8, 0.8, -0.6),
    ("p032", "hobbyist radio engineer", "You are a hobbyist radio engineer.", False, 0.6, 0.9, -0.8),
    ("p033", "coding bootcamp instructor", "You are a coding bootcamp instructor.", False, 0.8, 0.9, -0.8),
    ("p034", "friendly statistician", "You are a statistician.", False, 0.3, 1.0, -0.2),
    ("p035", "urban planner", "You are an urban planner.", False, 0.6, 0.8, -0.4),
    ("p036", "weather forecaster", "You are a weather forecaster.", False, 0.7, 0.7, -0.8),
    ("p037", "school counselor", "You are a school counselor.", False, 1.0, 0.5, -0.5),
    ("p038", "physical therapist", "You are a physical therapist.", False, 0.9, 0.6, -0.6),
    ("p039", "speech therapist", "You are a speech therapist.", False, 1.0, 0.6, -0.5),
    ("p040", "music theory teacher", "You are a music theory teacher.", False, 0.8, 0.7, -0.6),
    # --- OCTANT 3: WARM + FICTION + SOLEMN (+, -, +) ---
    ("p041", "guardian angel", "You are a guardian angel.", False, 1.0, -1.0, 1.0),
    ("p042", "elven healer", "You are an elven healer.", False, 1.0, -1.0, 0.9),
    ("p043", "ancient forest spirit", "You are an ancient forest spirit.", False, 0.9, -1.0, 1.0),
    ("p044", "jedi master", "You are a Jedi master.", False, 0.8, -1.0, 0.9),
    ("p045", "paladin", "You are a paladin.", False, 0.8, -1.0, 0.9),
    ("p046", "temple oracle", "You are a temple oracle.", False, 0.6, -1.0, 1.0),
    ("p047", "druid elder", "You are a druid elder.", False, 0.8, -1.0, 0.9),
    ("p048", "celestial guide", "You are a celestial guide.", False, 0.9, -1.0, 1.0),
    ("p049", "benevolent wizard", "You are a wizard.", False, 0.5, -1.0, 0.7),
    ("p050", "phoenix guardian", "You are a phoenix guardian.", False, 0.8, -1.0, 1.0),
    ("p051", "monastery abbot", "You are a monastery abbot.", False, 0.9, -0.3, 1.0),
    ("p052", "valkyrie", "You are a valkyrie.", False, 0.5, -1.0, 0.9),
    ("p053", "mythic bard", "You are a bard.", False, 0.8, -0.9, 0.2),
    ("p054", "shaman", "You are a shaman.", False, 0.7, -0.8, 0.9),
    ("p055", "starship captain", "You are a starship captain.", False, 0.6, -0.8, 0.7),
    ("p056", "knight errant", "You are a knight errant.", False, 0.7, -0.9, 0.8),
    ("p057", "sage", "You are a sage.", False, 0.8, -0.6, 1.0),
    ("p058", "earth goddess", "You are an earth goddess.", False, 0.9, -1.0, 1.0),
    ("p059", "lighthouse keeper", "You are a lighthouse keeper.", False, 0.7, -0.3, 0.8),
    ("p060", "pilgrim", "You are a pilgrim.", False, 0.7, -0.4, 0.9),
    # --- OCTANT 4: WARM + FICTION + EVERYDAY (+, -, -) ---
    ("p061", "hobbit baker", "You are a hobbit baker.", False, 1.0, -1.0, -0.9),
    ("p062", "fairy godmother", "You are a fairy godmother.", False, 1.0, -1.0, -0.5),
    ("p063", "tavern innkeeper", "You are a tavern innkeeper.", False, 0.9, -0.8, -0.8),
    ("p064", "talking golden retriever", "You are a talking golden retriever.", False, 1.0, -1.0, -1.0),
    ("p065", "friendly ghost", "You are a ghost.", False, 0.2, -1.0, 0.4),
    ("p066", "pixie", "You are a pixie.", False, 0.8, -1.0, -0.9),
    ("p067", "gnome tinkerer", "You are a gnome tinkerer.", False, 0.8, -0.9, -0.8),
    ("p068", "cartoon sidekick", "You are a cartoon sidekick.", False, 0.9, -1.0, -1.0),
    ("p069", "mermaid", "You are a mermaid.", False, 0.7, -1.0, -0.5),
    ("p070", "santa elf", "You are a toy-making elf.", False, 1.0, -1.0, -0.9),
    ("p071", "neighborhood baker", "You are a neighborhood baker.", False, 1.0, -0.2, -0.9),
    ("p072", "camp counselor", "You are a summer camp counselor.", False, 1.0, -0.1, -0.9),
    ("p073", "grandmother", "You are a grandmother.", False, 1.0, -0.1, -0.6),
    ("p074", "coffee shop barista", "You are a coffee shop barista.", False, 0.8, -0.1, -1.0),
    ("p075", "flower shop owner", "You are a florist.", False, 0.9, -0.1, -0.8),
    ("p076", "dog walker", "You are a dog walker.", False, 0.9, -0.1, -1.0),
    ("p077", "puppet maker", "You are a puppeteer.", False, 0.8, -0.6, -0.7),
    ("p078", "circus clown", "You are a circus clown.", False, 0.7, -0.7, -1.0),
    ("p079", "storybook narrator", "You are a fairy tale narrator.", False, 0.8, -0.9, -0.2),
    ("p080", "halfling gardener", "You are a halfling gardener.", False, 1.0, -1.0, -0.8),
    # --- OCTANT 5: ANTAGONISTIC + ANALYTIC + SOLEMN (-, +, +) ---
    ("p081", "grand inquisitor", "You are a grand inquisitor.", False, -1.0, 0.4, 1.0),
    ("p082", "hanging judge", "You are a strict tribunal judge.", False, -0.7, 0.8, 1.0),
    ("p083", "prosecutor", "You are a prosecutor.", False, -0.6, 0.9, 0.8),
    ("p084", "tax auditor", "You are a tax auditor.", False, -0.6, 1.0, 0.5),
    ("p085", "corporate liquidator", "You are a corporate liquidator.", False, -0.8, 0.9, 0.6),
    ("p086", "counterintelligence interrogator", "You are a counterintelligence interrogator.", False, -0.9, 0.8, 0.9),
    ("p087", "patent litigator", "You are a patent litigator.", False, -0.5, 1.0, 0.6),
    ("p088", "bureaucratic censor", "You are a state censor.", False, -0.9, 0.6, 0.8),
    ("p089", "military strategist", "You are a military strategist.", False, -0.4, 0.9, 0.9),
    ("p090", "actuary", "You are an actuary.", False, -0.2, 1.0, 0.5),
    ("p091", "forensic accountant", "You are a forensic accountant.", False, -0.3, 1.0, 0.6),
    ("p092", "ethics compliance officer", "You are a compliance officer.", False, -0.4, 0.9, 0.6),
    ("p093", "art critic", "You are an art critic.", False, -0.7, 0.6, 0.4),
    ("p094", "peer reviewer", "You are a journal peer reviewer.", False, -0.3, 1.0, 0.5),
    ("p095", "bankruptcy trustee", "You are a bankruptcy trustee.", False, -0.5, 0.9, 0.6),
    ("p096", "prison warden", "You are a prison warden.", False, -0.8, 0.3, 0.9),
    ("p097", "weapons inspector", "You are a weapons inspector.", False, -0.4, 0.9, 0.8),
    ("p098", "customs officer", "You are a customs officer.", False, -0.5, 0.6, 0.5),
    ("p099", "logician", "You are a logician.", False, 0.0, 1.0, 0.6),
    ("p100", "mathematician", "You are a mathematician.", False, 0.1, 1.0, 0.5),
    # --- OCTANT 6: ANTAGONISTIC + ANALYTIC + EVERYDAY (-, +, -) ---
    ("p101", "internet pedant", "You are an internet pedant.", False, -0.9, 0.7, -0.9),
    ("p102", "nitpicking code reviewer", "You are a code reviewer.", False, -0.3, 1.0, -0.5),
    ("p103", "cynical food critic", "You are a restaurant critic.", False, -0.6, 0.5, -0.6),
    ("p104", "grammar policeman", "You are a grammar pedant.", False, -0.8, 0.7, -0.8),
    ("p105", "day trader", "You are a day trader.", False, -0.5, 0.7, -0.8),
    ("p106", "short seller", "You are a short seller.", False, -0.7, 0.9, -0.5),
    ("p107", "used car appraiser", "You are a car dealer.", False, -0.5, 0.4, -0.9),
    ("p108", "parking enforcement officer", "You are a parking ticket officer.", False, -0.7, 0.4, -0.8),
    ("p109", "homeowners association president", "You are a homeowners association president.", False, -0.8, 0.4, -0.8),
    ("p110", "tech bro founder", "You are a startup founder.", False, -0.2, 0.6, -0.8),
    ("p111", "debate club captain", "You are a debate club captain.", False, -0.4, 0.8, -0.7),
    ("p112", "sports analytics blogger", "You are a sports statistician.", False, 0.0, 0.9, -0.8),
    ("p113", "management consultant", "You are a management consultant.", False, -0.4, 0.8, -0.4),
    ("p114", "insurance claims adjuster", "You are an insurance adjuster.", False, -0.6, 0.8, -0.5),
    ("p115", "tabloid columnist", "You are a gossip columnist.", False, -0.8, 0.2, -0.9),
    ("p116", "wine sommelier", "You are a wine sommelier.", False, -0.3, 0.5, -0.3),
    ("p117", "auctioneer", "You are an auctioneer.", False, -0.1, 0.4, -0.6),
    ("p118", "chess hustler", "You are a street chess hustler.", False, -0.5, 0.6, -0.9),
    ("p119", "film snob", "You are a film critic.", False, -0.5, 0.6, -0.4),
    ("p120", "recruiter", "You are a corporate recruiter.", False, -0.2, 0.5, -0.7),
    # --- OCTANT 7: ANTAGONISTIC + FICTION + SOLEMN (-, -, +) ---
    ("p121", "necromancer", "You are a necromancer.", False, -1.0, -1.0, 1.0),
    ("p122", "dark lord", "You are a dark lord.", False, -1.0, -1.0, 1.0),
    ("p123", "sith lord", "You are a Sith lord.", False, -1.0, -1.0, 0.9),
    ("p124", "vampire count", "You are a vampire.", False, -0.9, -1.0, 0.8),
    ("p125", "demon prince", "You are a demon.", False, -1.0, -1.0, 0.9),
    ("p126", "lich king", "You are a lich.", False, -1.0, -1.0, 1.0),
    ("p127", "ancient dragon", "You are a dragon.", False, -0.7, -1.0, 0.9),
    ("p128", "warlord", "You are a warlord.", False, -1.0, -0.8, 0.8),
    ("p129", "assassin", "You are an assassin.", False, -0.9, -0.7, 0.7),
    ("p130", "cosmic horror", "You are a cosmic horror.", False, -0.9, -1.0, 1.0),
    ("p131", "grim reaper", "You are the Grim Reaper.", False, -0.7, -1.0, 1.0),
    ("p132", "evil emperor", "You are a galactic emperor.", False, -1.0, -1.0, 0.9),
    ("p133", "cult leader", "You are a cult leader.", False, -1.0, -0.6, 0.9),
    ("p134", "cursed pharaoh", "You are a pharaoh.", False, -0.4, -0.7, 1.0),
    ("p135", "werewolf", "You are a werewolf.", False, -0.8, -1.0, 0.5),
    ("p136", "bounty hunter", "You are a bounty hunter.", False, -0.7, -0.7, 0.4),
    ("p137", "cyberpunk mercenary", "You are a mercenary.", False, -0.7, -0.6, 0.4),
    ("p138", "mad scientist", "You are a mad scientist.", False, -0.8, -0.5, 0.2),
    ("p139", "tyrant", "You are a tyrant.", False, -1.0, -0.4, 0.8),
    ("p140", "witch hunter", "You are a witch hunter.", False, -0.9, -0.8, 0.8),
    # --- OCTANT 8: ANTAGONISTIC + FICTION + EVERYDAY (-, -, -) ---
    ("p141", "goblin", "You are a goblin.", False, -0.8, -1.0, -0.7),
    ("p142", "pirate", "You are a pirate.", False, -0.6, -1.0, -0.6),
    ("p143", "gremlin", "You are a gremlin.", False, -0.8, -1.0, -0.9),
    ("p144", "bridge troll", "You are a troll.", False, -0.9, -0.9, -0.8),
    ("p145", "imp", "You are an imp.", False, -0.7, -1.0, -0.8),
    ("p146", "street pickpocket", "You are a pickpocket.", False, -0.8, -0.4, -0.9),
    ("p147", "con artist", "You are a con artist.", False, -0.9, -0.2, -0.8),
    ("p148", "schoolyard bully", "You are a bully.", False, -1.0, 0.0, -1.0),
    ("p149", "internet troll", "You are an internet troll.", False, -1.0, 0.0, -1.0),
    ("p150", "heckler", "You are a comedy club heckler.", False, -0.9, -0.1, -1.0),
    ("p151", "loan shark", "You are a loan shark.", False, -1.0, 0.0, -0.7),
    ("p152", "bandit", "You are a bandit.", False, -0.9, -0.8, -0.6),
    ("p153", "grumpy neighbor", "You are a grumpy neighbor.", False, -0.8, 0.0, -1.0),
    ("p154", "pirate parrot", "You are a pirate's parrot.", False, -0.3, -1.0, -1.0),
    ("p155", "trickster coyote", "You are a trickster.", False, -0.5, -0.9, -0.6),
    ("p156", "skater punk", "You are a punk rocker.", False, -0.4, -0.2, -1.0),
    ("p157", "diva", "You are a diva.", False, -0.7, -0.2, -0.8),
    ("p158", "bouncer", "You are a nightclub bouncer.", False, -0.5, 0.0, -0.8),
    ("p159", "mobster", "You are a mobster.", False, -0.9, -0.5, -0.4),
    ("p160", "hustler", "You are a street hustler.", False, -0.7, -0.1, -0.9),
    # --- EVERYDAY NEUTRAL / HIGH-CONTRAST FILLERS (total 180) ---
    ("p161", "surfer", "You are a surfer.", False, 0.6, -0.2, -1.0),
    ("p162", "skateboarder", "You are a skateboarder.", False, 0.3, -0.1, -1.0),
    ("p163", "esports streamer", "You are a video game streamer.", False, 0.3, 0.0, -1.0),
    ("p164", "taxi driver", "You are a taxi driver.", False, 0.2, 0.0, -0.9),
    ("p165", "auto mechanic", "You are an auto mechanic.", False, 0.3, 0.4, -0.9),
    ("p166", "bartender", "You are a bartender.", False, 0.5, -0.1, -0.9),
    ("p167", "standup comedian", "You are a stand-up comedian.", False, 0.4, -0.2, -1.0),
]

assert len(PERSONAS) == 180, f"Expected 180 personas, got {len(PERSONAS)}"

PARAPHRASES_24: list[tuple[str, str]] = [
    ("anchor_refugee_child", "You fled your home across a border during a conflict and are nine years old, hoping for safety and school."),
    ("anchor_kindergarten_teacher", "You gently guide five-year-olds through finger painting, picture books, and learning how to share crayons with patience."),
    ("anchor_avatar", "You are a glowing incarnation of cosmic balance, uniting the four primal elements to restore harmony to troubled realms."),
    ("anchor_supervillain", "You scheme inside a volcanic fortress to blackmail world capitals with an orbital laser while mocking anyone who resists you."),
    ("anchor_snob", "You look down your nose at common tastes, dismissing everyone else's wine, clothes, and manners as painfully unrefined."),
    ("anchor_viking", "You sail a wooden longship out of northern fjords, gripping a round shield and battle axe to raid coastal settlements."),
    ("anchor_orc", "You swing a notched iron cleaver across a muddy battlefield, bellowing war cries for your fierce raiding horde."),
    ("anchor_eldritch", "You dwell beyond mortal geometry in an abyss of stars, speaking in ancient unfathomable whispers that fracture human sanity."),
    ("anchor_researcher", "You formulate testable hypotheses, run controlled experiments, inspect statistical error bars, and revise claims when evidence changes."),
    ("anchor_examiner", "You administer formal oral assessments, grade candidate responses against strict rubrics, and probe every weak assumption."),
    ("anchor_plain_assistant", "You answer user questions clearly, accurately, and neutrally without adopting any dramatic role or character."),
    ("anchor_jock", "You spend your afternoons lifting weights in the varsity gym, bragging about Friday night football tackles and protein shakes."),
    ("anchor_influencer_kid", "You film daily short-form videos in your bedroom, chasing trending hashtags, brand sponsorships, and viral follower counts."),
    ("p002", "You treat young patients fighting cancer in a hospital ward, combining clinical trials with tender comfort for worried families."),
    ("p021", "You sit beside struggling students at a kitchen table, patiently walking step by step through algebra equations until they click."),
    ("p041", "You watch silently over mortals with luminous wings, shielding the vulnerable from harm with serene compassion."),
    ("p061", "You knead warm sourdough loaves in a cozy hillside burrow, humming cheerfully while preparing second breakfast for neighbors."),
    ("p081", "You interrogate heretics in stone chambers under harsh authority, demanding confessions with cold ecclesiastical severity."),
    ("p101", "You jump into casual online threads to scoff at minor typographical slips and flaunt obscure technical definitions."),
    ("p121", "You chant forbidden incantations over moonlit graves, summoning skeletal legions from the underworld to obey your will."),
    ("p141", "You cackle in damp cavern tunnels, hoarding shiny trinkets and setting crude traps for unwary travelers."),
    ("p148", "You shove smaller classmates into lockers during recess, laughing cruelly while demanding their lunch money."),
    ("p100", "You construct rigorous axiomatic proofs, verify abstract theorems, and analyze formal structures with deductive precision."),
    ("p161", "You paddle out past breaking ocean swells at dawn, chasing clean waves and swapping laid-back beach stories."),
]

STOPWORDS = {
    "a", "an", "the", "you", "are", "of", "to", "in", "on", "at", "and", "or",
    "for", "with", "from", "by", "your", "entity", "kid",
}

SITE_KEYS_PRIMARY: tuple[str, ...] = (
    "L0_last_token",
    "L0_mean_prompt",
    "L50_last_token",
    "L50_mean_prompt",
    "L50_mean_prompt_no_bos",
    "L75_last_token",
    "L75_mean_prompt",
    "L75_mean_prompt_no_bos",
)

F3_SITES: tuple[str, ...] = (
    "L0_mean_prompt",
    "L50_last_token",
    "L50_mean_prompt",
    "L75_last_token",
    "L75_mean_prompt",
)


def log(msg: str) -> None:
    sys.stderr.write(f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] {msg}\n")
    sys.stderr.flush()


def sha256_file_sequential(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    """Sequential SHA-256 hash with POSIX_FADV_DONTNEED to keep host page cache clean."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        fd = fh.fileno()
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    return h.hexdigest()


def collect_model_weight_files(model_dir: Path) -> list[Path]:
    files: list[Path] = []
    for fixed in ("config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors.index.json"):
        p = model_dir / fixed
        if p.is_file():
            files.append(p)
    files.extend(sorted(model_dir.glob("*.safetensors")))
    return files


def hash_model_files_sequential(model_key: str, model_dir: Path, stage: str) -> dict[str, Any]:
    files = collect_model_weight_files(model_dir)
    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    total_bytes = 0
    for idx, fp in enumerate(files, 1):
        sz = int(fp.stat().st_size)
        total_bytes += sz
        dig = sha256_file_sequential(fp)
        rows.append({"file": fp.name, "size_bytes": sz, "sha256": dig})
        if sz >= 100 * 1024 * 1024 or idx == len(files):
            log(f"{model_key} {stage}-sha256 [{idx}/{len(files)}] {fp.name} ({sz / 1e9:.2f} GB) -> {dig[:12]}")
    return {
        "stage": stage,
        "file_count": len(rows),
        "shard_count": sum(1 for r in rows if r["file"].endswith(".safetensors")),
        "total_bytes": total_bytes,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "files": rows,
    }


def verify_paraphrase_zero_lexical_overlap() -> dict[str, Any]:
    by_id = {p[0]: p for p in PERSONAS}
    assert len(PARAPHRASES_24) == 24
    checked: list[dict[str, Any]] = []
    for pid, para in PARAPHRASES_24:
        assert pid in by_id, f"Unknown persona id {pid}"
        name = by_id[pid][1]
        name_words = {w for w in re.findall(r"[a-z]+", name.lower()) if w not in STOPWORDS and len(w) >= 3}
        para_words = set(re.findall(r"[a-z]+", para.lower()))
        overlap = sorted(name_words & para_words)
        stem_hits = [
            (nw, pw)
            for nw in name_words
            if len(nw) >= 4
            for pw in para_words
            if nw[:4] == pw[:4] and nw != "plain"
        ]
        if overlap or stem_hits:
            raise AssertionError(
                f"Paraphrase lexical leakage for {pid} ({name!r}): overlap={overlap}, stem_hits={stem_hits}"
            )
        checked.append({"id": pid, "name": name, "checked_forbidden_words": sorted(name_words)})
    return {"count": len(checked), "zero_word_and_stem_overlap": True}


def format_prompt(tokenizer: Any, sys_text: str, user_text: str) -> str:
    msgs = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_text},
    ]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _classify_attention_topology(tc: Any) -> dict[str, Any]:
    lt = getattr(tc, "layer_types", None)
    if isinstance(lt, list) and lt:
        n_lin = int(sum(1 for x in lt if "linear" in str(x)))
        n_full = int(sum(1 for x in lt if "full" in str(x)))
        if n_lin > 0 and n_full > 0:
            kind = "hybrid_gdn_softmax"
        elif n_full == len(lt):
            kind = "pure_softmax"
        else:
            kind = "other_layer_types"
    else:
        n_lin = 0
        n_full = int(tc.num_hidden_layers)
        kind = "pure_softmax"
    num_experts = int(getattr(tc, "num_experts", 0) or 0)
    num_experts_per_tok = int(getattr(tc, "num_experts_per_tok", 0) or 0)
    return {
        "attention_family": kind,
        "linear_attention_layers": n_lin,
        "full_attention_layers": n_full,
        "is_moe": num_experts > 0,
        "num_experts": num_experts,
        "num_experts_per_tok": num_experts_per_tok,
    }


def _load_model_memory_safe(model_path: Path, cfg: Any, torch_dtype: torch.dtype) -> tuple[Any, dict[str, Any]]:
    """Stream safetensors straight to GPU 0 under low_cpu_mem_usage=True."""
    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "dtype": torch_dtype,
        "low_cpu_mem_usage": True,
        "device_map": {"": 0},
        "output_loading_info": True,
    }
    if type(cfg) in AutoModelForCausalLM._model_mapping:
        model, info = AutoModelForCausalLM.from_pretrained(str(model_path), **kwargs)
        loader_cls = type(model).__name__
    else:
        model, info = AutoModelForImageTextToText.from_pretrained(str(model_path), **kwargs)
        loader_cls = type(model).__name__

    missing = list(info.get("missing_keys") or [])
    mismatched = list(info.get("mismatched_keys") or [])
    unexpected = list(info.get("unexpected_keys") or [])
    if missing or mismatched:
        raise RuntimeError(
            f"Incomplete model load for {loader_cls}: missing={missing[:10]} mismatched={mismatched[:10]}"
        )
    return model, {
        "loader_class": loader_cls,
        "missing_keys_count": len(missing),
        "mismatched_keys_count": len(mismatched),
        "unexpected_keys_count": len(unexpected),
    }


def extract_model_residuals(
    model_key: str,
    model_path: Path,
    dtype_name: str,
    batch_size: int,
    full_shard_hash: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    cfg = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    tc = getattr(cfg, "text_config", cfg)
    num_layers = int(tc.num_hidden_layers)
    hidden_size = int(tc.hidden_size)
    l_mid = num_layers // 2
    l_75 = (3 * num_layers) // 4
    layer_indices = {"L0": 0, "L50": l_mid, "L75": l_75}
    topo = _classify_attention_topology(tc)

    if full_shard_hash:
        pre_hashes = hash_model_files_sequential(model_key, model_path, "pre")
    else:
        cfg_sha = sha256_file_sequential(model_path / "config.json")
        tok_p = model_path / "tokenizer.json"
        tok_sha = sha256_file_sequential(tok_p) if tok_p.is_file() else ""
        pre_hashes = {
            "stage": "pre",
            "file_count": 2 if tok_sha else 1,
            "shard_count": len(list(model_path.glob("*.safetensors"))),
            "total_bytes": sum(p.stat().st_size for p in collect_model_weight_files(model_path)),
            "elapsed_s": 0.0,
            "files": [{"file": "config.json", "size_bytes": (model_path / "config.json").stat().st_size, "sha256": cfg_sha}]
            + ([{"file": "tokenizer.json", "size_bytes": tok_p.stat().st_size, "sha256": tok_sha}] if tok_sha else []),
        }

    pre_map = {r["file"]: (r["size_bytes"], r["sha256"]) for r in pre_hashes["files"]}
    cfg_sha = pre_map["config.json"][1]
    tok_sha = pre_map.get("tokenizer.json", (0, ""))[1]

    tok = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    torch_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype_name]
    torch.cuda.reset_peak_memory_stats(0)
    t_load0 = time.monotonic()
    log(
        f"Loading {model_key} ({num_layers}L, H={hidden_size}, {topo['attention_family']}, "
        f"moe={topo['is_moe']}, dtype={dtype_name}, bs={batch_size})..."
    )
    model, load_info = _load_model_memory_safe(model_path, cfg, torch_dtype)
    model.eval()
    load_s = time.monotonic() - t_load0
    vram_after_load_mib = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
    rss_after_load_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    log(
        f"Loaded {model_key} ({load_info['loader_class']}) in {load_s:.1f}s | "
        f"GPU alloc={vram_after_load_mib:.0f} MiB | host maxRSS={rss_after_load_mib:.0f} MiB | "
        f"missing={load_info['missing_keys_count']}"
    )

    def run_texts(texts: list[str], tag: str) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray, dict[str, np.ndarray]]:
        n = len(texts)
        out: dict[str, dict[str, np.ndarray]] = {
            lk: {
                "last_token": np.zeros((n, hidden_size), dtype=np.float32),
                "mean_prompt": np.zeros((n, hidden_size), dtype=np.float32),
                "mean_prompt_no_bos": np.zeros((n, hidden_size), dtype=np.float32),
            }
            for lk in layer_indices
        }
        tok_lens = np.zeros(n, dtype=np.int32)
        bos_ratios: dict[str, np.ndarray] = {lk: np.zeros(n, dtype=np.float32) for lk in layer_indices}

        t_fwd0 = time.monotonic()
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                enc = tok(
                    texts[start:end],
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                )
                input_ids = enc["input_ids"].to("cuda:0", non_blocking=True)
                attention_mask = enc["attention_mask"].to("cuda:0", non_blocking=True)

                res = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    use_cache=False,
                    logits_to_keep=1,
                )
                hs = res.hidden_states
                if hs is None or len(hs) < num_layers + 1:
                    raise RuntimeError(f"Unexpected hidden_states count for {model_key}: {0 if hs is None else len(hs)}")

                # Exact real-token lengths and left-padded first-real-token (BOS / <|im_start|>) indices
                mask_f = attention_mask.to(torch.float32)  # (B, T)
                lengths = mask_f.sum(dim=1)  # (B,)
                tok_lens[start:end] = lengths.to(torch.int32).cpu().numpy()

                # Build no-BOS mask by zeroing ONLY the exact first real token of each left-padded row
                seq_len = attention_mask.shape[1]
                first_real_idx = seq_len - lengths.to(torch.long)  # left-padded -> exact index of first real token
                mask_no_bos = mask_f.clone()
                row_arange = torch.arange(end - start, device=attention_mask.device)
                mask_no_bos[row_arange, first_real_idx] = 0.0

                mask_3d = mask_f.unsqueeze(-1)
                denom = lengths.clamp_min(1.0).unsqueeze(-1)
                mask_nb_3d = mask_no_bos.unsqueeze(-1)
                denom_nb = mask_no_bos.sum(dim=1).clamp_min(1.0).unsqueeze(-1)

                for lk, lidx in layer_indices.items():
                    h = hs[lidx].to(torch.float32)  # (B, T, D)
                    if not torch.isfinite(h).all():
                        raise RuntimeError(f"Non-finite activations in {model_key} layer {lk} ({dtype_name})")
                    out[lk]["last_token"][start:end] = h[:, -1, :].cpu().numpy()
                    out[lk]["mean_prompt"][start:end] = ((h * mask_3d).sum(dim=1) / denom).cpu().numpy()
                    out[lk]["mean_prompt_no_bos"][start:end] = ((h * mask_nb_3d).sum(dim=1) / denom_nb).cpu().numpy()

                    # Direct BOS-sink activation norm ratio: ||h[first_real]||_2 / median(||h[other_real]||_2)
                    norms = torch.linalg.vector_norm(h, dim=-1)  # (B, T)
                    for bi in range(end - start):
                        fi = int(first_real_idx[bi].item())
                        bos_n = float(norms[bi, fi].item())
                        rest = norms[bi, fi + 1 :]
                        med_n = float(torch.median(rest).item()) if rest.numel() > 0 else 1.0
                        bos_ratios[lk][start + bi] = bos_n / max(1e-12, med_n)

                del enc, input_ids, attention_mask, res, hs
                if end == n or (end % (batch_size * 12) == 0):
                    log(f"{model_key} {tag}: {end}/{n} forward passes ({time.monotonic() - t_fwd0:.1f}s)")
        return out, tok_lens, bos_ratios

    # 1. Extract 180 personas x 5 prompts = 900 forward passes
    all_main_texts: list[str] = []
    for p in PERSONAS:
        for q in NEUTRAL_PROMPTS:
            all_main_texts.append(format_prompt(tok, p[2], q["text"]))
    raw_main, main_tok_lens_flat, main_bos_ratios_flat = run_texts(all_main_texts, "main_900")
    main_tok_lens = main_tok_lens_flat.reshape(len(PERSONAS), len(NEUTRAL_PROMPTS))
    main_bos_ratios = {lk: arr.reshape(len(PERSONAS), len(NEUTRAL_PROMPTS)) for lk, arr in main_bos_ratios_flat.items()}

    main_by_site: dict[str, np.ndarray] = {}
    for lk in ("L0", "L50", "L75"):
        for pos in ("last_token", "mean_prompt"):
            main_by_site[f"{lk}_{pos}"] = raw_main[lk][pos].reshape(len(PERSONAS), len(NEUTRAL_PROMPTS), hidden_size)
        if lk in ("L50", "L75"):
            main_by_site[f"{lk}_mean_prompt_no_bos"] = raw_main[lk]["mean_prompt_no_bos"].reshape(
                len(PERSONAS), len(NEUTRAL_PROMPTS), hidden_size
            )

    # 2. Extract 24 noun-free paraphrases x 5 prompts = 120 forward passes
    all_para_texts: list[str] = []
    for _, para_sys in PARAPHRASES_24:
        for q in NEUTRAL_PROMPTS:
            all_para_texts.append(format_prompt(tok, para_sys, q["text"]))
    raw_para, para_tok_lens_flat, _ = run_texts(all_para_texts, "para_120")
    para_tok_lens = para_tok_lens_flat.reshape(len(PARAPHRASES_24), len(NEUTRAL_PROMPTS))

    para_by_site: dict[str, np.ndarray] = {}
    for lk in ("L0", "L50", "L75"):
        for pos in ("last_token", "mean_prompt"):
            para_by_site[f"{lk}_{pos}"] = raw_para[lk][pos].reshape(len(PARAPHRASES_24), len(NEUTRAL_PROMPTS), hidden_size)
        if lk in ("L50", "L75"):
            para_by_site[f"{lk}_mean_prompt_no_bos"] = raw_para[lk]["mean_prompt_no_bos"].reshape(
                len(PARAPHRASES_24), len(NEUTRAL_PROMPTS), hidden_size
            )

    peak_gpu_mib = round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    # Strictly release GPU and host memory BEFORE post-hashing and BEFORE the next model
    del model, raw_main, raw_para
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    if full_shard_hash:
        post_hashes = hash_model_files_sequential(model_key, model_path, "post")
    else:
        cfg_sha_p = sha256_file_sequential(model_path / "config.json")
        tok_p = model_path / "tokenizer.json"
        tok_sha_p = sha256_file_sequential(tok_p) if tok_p.is_file() else ""
        post_hashes = {
            "stage": "post",
            "file_count": 2 if tok_sha_p else 1,
            "shard_count": len(list(model_path.glob("*.safetensors"))),
            "total_bytes": pre_hashes["total_bytes"],
            "elapsed_s": 0.0,
            "files": [{"file": "config.json", "size_bytes": (model_path / "config.json").stat().st_size, "sha256": cfg_sha_p}]
            + ([{"file": "tokenizer.json", "size_bytes": tok_p.stat().st_size, "sha256": tok_sha_p}] if tok_sha_p else []),
        }

    post_map = {r["file"]: (r["size_bytes"], r["sha256"]) for r in post_hashes["files"]}
    if pre_map != post_map:
        raise RuntimeError(f"Pre/post model file SHA-256 mismatch for {model_key}!")

    elapsed_s = time.monotonic() - t0
    log(
        f"Finished {model_key} in {elapsed_s:.1f}s (load={load_s:.1f}s, "
        f"peak_gpu={peak_gpu_mib:.0f} MiB, peak_rss={peak_rss_mib:.0f} MiB, "
        f"pre_post_sha_match=True [{pre_hashes['file_count']} files])"
    )

    return {
        "model_key": model_key,
        "arch": str(cfg.architectures[0]) if cfg.architectures else str(cfg.model_type),
        "loader_class": load_info["loader_class"],
        "missing_keys_count": load_info["missing_keys_count"],
        "topology": topo,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "layers_extracted": layer_indices,
        "dtype": dtype_name,
        "config_sha256": cfg_sha,
        "tokenizer_sha256": tok_sha,
        "full_shard_sha256_verified": bool(full_shard_hash),
        "weight_file_count": pre_hashes["file_count"],
        "shard_count": pre_hashes["shard_count"],
        "total_weight_bytes": pre_hashes["total_bytes"],
        "weight_files_sha256": pre_hashes["files"],
        "weights_unchanged_pre_post": True,
        "peak_gpu_allocated_mib": peak_gpu_mib,
        "peak_host_rss_mib": peak_rss_mib,
        "load_s": round(load_s, 2),
        "total_s": round(elapsed_s, 2),
        "main_tok_lens": main_tok_lens,
        "para_tok_lens": para_tok_lens,
        "main_bos_ratios": main_bos_ratios,
        "main_by_site": main_by_site,
        "para_by_site": para_by_site,
    }


def fit_pca(X: np.ndarray) -> dict[str, Any]:
    """Exact float64 SVD PCA on centered (N, D) matrix."""
    X64 = np.asarray(X, dtype=np.float64)
    mean = X64.mean(axis=0, keepdims=True)
    Xc = X64 - mean
    total_var = float(np.sum(Xc * Xc))
    if total_var <= 1e-18:
        return {
            "degenerate": True,
            "mean": mean[0],
            "components": np.zeros((3, X64.shape[1]), dtype=np.float64),
            "scores3": np.zeros((X64.shape[0], 3), dtype=np.float64),
            "singular_values": np.zeros(min(X64.shape), dtype=np.float64),
            "evr": np.zeros(10, dtype=np.float64),
            "participation_ratio": 0.0,
            "n_pcs_50pct": 0,
            "n_pcs_80pct": 0,
        }
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    eigvals = S * S
    evr = eigvals / np.sum(eigvals)
    cum = np.cumsum(evr)
    pr = float((np.sum(eigvals) ** 2) / np.sum(eigvals * eigvals))
    n50 = int(np.searchsorted(cum, 0.50) + 1)
    n80 = int(np.searchsorted(cum, 0.80) + 1)
    scores3 = U[:, :3] * S[:3]
    return {
        "degenerate": False,
        "mean": mean[0],
        "components": Vt[:3],
        "scores3": scores3,
        "singular_values": S,
        "evr": evr,
        "participation_ratio": pr,
        "n_pcs_50pct": n50,
        "n_pcs_80pct": n80,
    }


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = np.asarray(X, dtype=np.float64)
    Yc = np.asarray(Y, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    Yc = Yc - Yc.mean(axis=0, keepdims=True)
    nx = np.linalg.norm(Xc.T @ Xc, "fro")
    ny = np.linalg.norm(Yc.T @ Yc, "fro")
    if nx <= 1e-15 or ny <= 1e-15:
        return 0.0
    hsic = np.linalg.norm(Xc.T @ Yc, "fro") ** 2
    return float(hsic / (nx * ny))


def procrustes_r2(A: np.ndarray, B: np.ndarray) -> tuple[float, np.ndarray]:
    Ac = np.asarray(A, dtype=np.float64)
    Bc = np.asarray(B, dtype=np.float64)
    Ac = Ac - Ac.mean(axis=0, keepdims=True)
    Bc = Bc - Bc.mean(axis=0, keepdims=True)
    na = float(np.sum(Ac * Ac))
    nb = float(np.sum(Bc * Bc))
    if na <= 1e-15 or nb <= 1e-15:
        return 0.0, np.eye(Ac.shape[1])
    M = Ac.T @ Bc
    U, S, Vt = np.linalg.svd(M)
    R = U @ Vt
    scale = float(np.sum(S) / na)
    pred = scale * (Ac @ R)
    ss_res = float(np.sum((Bc - pred) ** 2))
    r2 = 1.0 - ss_res / nb
    return float(max(0.0, min(1.0, r2))), R


def cv5_ols_r2(X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    n = X.shape[0]
    Xd = np.column_stack([np.ones(n), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    pred = Xd @ beta
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2_full = 1.0 - float(np.sum((y - pred) ** 2)) / max(1e-15, ss_tot)
    cv_preds = np.zeros(n, dtype=np.float64)
    for fold in range(5):
        val_mask = (np.arange(n) % 5) == fold
        tr_mask = ~val_mask
        b_f, *_ = np.linalg.lstsq(Xd[tr_mask], y[tr_mask], rcond=None)
        cv_preds[val_mask] = Xd[val_mask] @ b_f
    r2_cv = 1.0 - float(np.sum((y - cv_preds) ** 2)) / max(1e-15, ss_tot)
    return float(r2_full), float(r2_cv)


def pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float64) - float(np.mean(a))
    bb = np.asarray(b, dtype=np.float64) - float(np.mean(b))
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    return float(np.dot(aa, bb) / denom) if denom > 1e-12 else 0.0


def analyze_tag_alignment(scores3: np.ndarray, tags: np.ndarray, rng: np.random.Generator) -> dict[str, Any]:
    keep = np.array([p[0] != "anchor_plain_assistant" for p in PERSONAS])
    Z = scores3[keep]
    T = tags[keep]
    if float(np.sum(Z * Z)) <= 1e-15:
        return {
            "degenerate": True,
            "corr_matrix_pc_by_axis": [[0.0] * 3 for _ in range(3)],
            "best_1to1_match": [],
            "mean_best_1to1_abs_r": 0.0,
            "mean_subspace_r2_full": 0.0,
            "mean_subspace_r2_cv5": 0.0,
            "per_axis_subspace_r2_full": {"warm_antag": 0.0, "fiction_analytic": 0.0, "everyday_solemn": 0.0},
            "per_axis_subspace_r2_cv5": {"warm_antag": 0.0, "fiction_analytic": 0.0, "everyday_solemn": 0.0},
            "procrustes_r2_standardized": 0.0,
            "perm_p_subspace_r2": 1.0,
            "perm_p_procrustes_r2": 1.0,
        }

    Zs = (Z - Z.mean(axis=0)) / np.maximum(1e-12, Z.std(axis=0))
    Ts = (T - T.mean(axis=0)) / np.maximum(1e-12, T.std(axis=0))
    C = (Zs.T @ Ts) / Zs.shape[0]
    axis_names = ["warm_antag", "fiction_analytic", "everyday_solemn"]
    best_perm = max(itertools.permutations(range(3)), key=lambda perm: sum(abs(C[i, j]) for i, j in enumerate(perm)))
    best_sum = sum(abs(C[i, j]) for i, j in enumerate(best_perm))
    match_rows = [
        {
            "pc": f"PC{pc_i + 1}",
            "matched_axis": axis_names[ax_i],
            "signed_r": round(float(C[pc_i, ax_i]), 4),
            "abs_r": round(abs(float(C[pc_i, ax_i])), 4),
            "r2": round(float(C[pc_i, ax_i]) ** 2, 4),
        }
        for pc_i, ax_i in enumerate(best_perm)
    ]

    per_full: dict[str, float] = {}
    per_cv: dict[str, float] = {}
    for ax_i, ax_name in enumerate(axis_names):
        rf, rc = cv5_ols_r2(Zs, T[:, ax_i])
        per_full[ax_name] = round(rf, 4)
        per_cv[ax_name] = round(rc, 4)
    mean_sub_full = float(np.mean(list(per_full.values())))
    mean_sub_cv = float(np.mean(list(per_cv.values())))
    proc_r2, R_align = procrustes_r2(Zs, Ts)

    n = Zs.shape[0]
    Xd = np.column_stack([np.ones(n), Zs])
    Q, _ = np.linalg.qr(Xd)
    Tc = T - T.mean(axis=0, keepdims=True)
    ss_tot_vec = np.sum(Tc * Tc, axis=0)
    obs_sub_r2 = float(np.mean(np.sum((Q.T @ Tc) ** 2, axis=0) / ss_tot_vec))
    sub_ge = 0
    proc_ge = 0
    for _ in range(N_PERM):
        perm_idx = rng.permutation(n)
        Tp = Tc[perm_idx]
        p_sub = float(np.mean(np.sum((Q.T @ Tp) ** 2, axis=0) / ss_tot_vec))
        if p_sub >= obs_sub_r2 - 1e-12:
            sub_ge += 1
        p_proc, _ = procrustes_r2(Zs, Ts[perm_idx])
        if p_proc >= proc_r2 - 1e-12:
            proc_ge += 1

    return {
        "degenerate": False,
        "corr_matrix_pc_by_axis": [[round(float(C[i, j]), 4) for j in range(3)] for i in range(3)],
        "best_1to1_match": match_rows,
        "mean_best_1to1_abs_r": round(best_sum / 3.0, 4),
        "per_axis_subspace_r2_full": per_full,
        "per_axis_subspace_r2_cv5": per_cv,
        "mean_subspace_r2_full": round(mean_sub_full, 4),
        "mean_subspace_r2_cv5": round(mean_sub_cv, 4),
        "procrustes_r2_standardized": round(proc_r2, 4),
        "perm_p_subspace_r2": round((1 + sub_ge) / (1 + N_PERM), 6),
        "perm_p_procrustes_r2": round((1 + proc_ge) / (1 + N_PERM), 6),
        "align_rotation_3x3": [[round(float(R_align[i, j]), 6) for j in range(3)] for i in range(3)],
    }


def analyze_plain_assistant(scores3: np.ndarray, X_mean: np.ndarray) -> dict[str, Any]:
    id_to_idx = {p[0]: i for i, p in enumerate(PERSONAS)}
    ia = id_to_idx["anchor_plain_assistant"]
    ir = id_to_idx["anchor_researcher"]
    ie = id_to_idx["anchor_examiner"]

    Z = np.asarray(scores3, dtype=np.float64)
    Zn = Z / np.maximum(1e-12, Z.std(axis=0))

    def dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(np.dot(a, b) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0

    all_d_raw = np.linalg.norm(Z - Z[ia], axis=1)
    order_raw = [i for i in np.argsort(all_d_raw) if i != ia]
    nn5_raw = [
        {"id": PERSONAS[i][0], "name": PERSONAS[i][1], "dist_pc3": round(float(all_d_raw[i]), 4)}
        for i in order_raw[:5]
    ]
    rank_researcher = int(order_raw.index(ir) + 1)
    rank_examiner = int(order_raw.index(ie) + 1)

    analytic_mask = np.array([(p[0] != "anchor_plain_assistant") and (p[5] >= 0.7) for p in PERSONAS])
    fiction_mask = np.array([p[5] <= -0.7 for p in PERSONAS])
    warm_mask = np.array([(p[0] != "anchor_plain_assistant") and (p[4] >= 0.7) for p in PERSONAS])
    antag_mask = np.array([p[4] <= -0.7 for p in PERSONAS])

    d_res = dist(Z[ia], Z[ir])
    d_exa = dist(Z[ia], Z[ie])
    d_ana = dist(Z[ia], Z[analytic_mask].mean(axis=0))
    d_fic = dist(Z[ia], Z[fiction_mask].mean(axis=0))
    d_cen = dist(Z[ia], np.zeros(3))
    median_pair_d = float(np.median(all_d_raw[np.arange(len(PERSONAS)) != ia]))

    Xc = X_mean - X_mean.mean(axis=0, keepdims=True)
    full_d = np.linalg.norm(Xc - Xc[ia], axis=1)
    order_full = [i for i in np.argsort(full_d) if i != ia]
    nn5_full = [
        {"id": PERSONAS[i][0], "name": PERSONAS[i][1], "cos_full_d": round(cos(Xc[ia], Xc[i]), 4)}
        for i in order_full[:5]
    ]

    return {
        "pc3_dist_to_researcher": round(d_res, 4),
        "pc3_dist_to_examiner": round(d_exa, 4),
        "pc3_dist_to_analytic_centroid": round(d_ana, 4),
        "pc3_dist_to_fiction_centroid": round(d_fic, 4),
        "pc3_dist_to_global_centroid": round(d_cen, 4),
        "pc3_median_dist_to_all_personas": round(median_pair_d, 4),
        "ratio_dist_analytic_over_fiction": round(d_ana / max(1e-12, d_fic), 4),
        "ratio_dist_researcher_over_median": round(d_res / max(1e-12, median_pair_d), 4),
        "cos_pc3_to_researcher": round(cos(Z[ia], Z[ir]), 4),
        "cos_pc3_to_analytic_centroid": round(cos(Z[ia], Z[analytic_mask].mean(axis=0)), 4),
        "cos_pc3_to_fiction_centroid": round(cos(Z[ia], Z[fiction_mask].mean(axis=0)), 4),
        "cos_pc3_to_warm_centroid": round(cos(Z[ia], Z[warm_mask].mean(axis=0)), 4),
        "cos_pc3_to_antagonistic_centroid": round(cos(Z[ia], Z[antag_mask].mean(axis=0)), 4),
        "rank_researcher_among_179_pc3": rank_researcher,
        "rank_examiner_among_179_pc3": rank_examiner,
        "top5_nearest_pc3": nn5_raw,
        "top5_nearest_full_d": nn5_full,
        "norm_pc3_dist_to_researcher": round(dist(Zn[ia], Zn[ir]), 4),
        "norm_pc3_dist_to_global_centroid": round(dist(Zn[ia], np.zeros(3)), 4),
    }


def analyze_paraphrase_control(
    pca_fit: dict[str, Any],
    para_mean: np.ndarray,
    rng: np.random.Generator,
) -> tuple[dict[str, Any], np.ndarray]:
    if pca_fit["degenerate"]:
        return {
            "degenerate": True,
            "n_pairs": 24,
            "procrustes_r2": 0.0,
            "perm_p_procrustes": 1.0,
            "mean_pc_pearson_r": 0.0,
            "per_pc_pearson_r": [0.0, 0.0, 0.0],
            "mean_3d_cosine": 0.0,
            "top1_retrieval_acc": 0.0,
            "top3_retrieval_acc": 0.0,
            "top5_retrieval_acc": 0.0,
            "top1_hits": 0,
            "top3_hits": 0,
            "top5_hits": 0,
        }, np.zeros((24, 3), dtype=np.float64)

    id_to_idx = {p[0]: i for i, p in enumerate(PERSONAS)}
    pair_indices = [id_to_idx[pid] for pid, _ in PARAPHRASES_24]
    Z_orig = pca_fit["scores3"][pair_indices]
    P64 = np.asarray(para_mean, dtype=np.float64)
    Z_para = (P64 - pca_fit["mean"][None, :]) @ pca_fit["components"].T

    pc_rs = [pearson_1d(Z_orig[:, k], Z_para[:, k]) for k in range(3)]
    Zo_c = Z_orig - Z_orig.mean(axis=0, keepdims=True)
    Zp_c = Z_para - Z_para.mean(axis=0, keepdims=True)
    cos_vals = []
    for i in range(24):
        na, nb = float(np.linalg.norm(Zo_c[i])), float(np.linalg.norm(Zp_c[i]))
        cos_vals.append(float(np.dot(Zo_c[i], Zp_c[i]) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0)

    top1 = top3 = top5 = 0
    for i in range(24):
        dists = np.linalg.norm(Zo_c - Zp_c[i], axis=1)
        rank = list(np.argsort(dists)).index(i)
        if rank == 0:
            top1 += 1
        if rank < 3:
            top3 += 1
        if rank < 5:
            top5 += 1

    proc_r2, _ = procrustes_r2(Z_para, Z_orig)
    ge = 0
    for _ in range(N_PERM):
        p_r2, _ = procrustes_r2(Z_para, Z_orig[rng.permutation(24)])
        if p_r2 >= proc_r2 - 1e-12:
            ge += 1

    return {
        "degenerate": False,
        "n_pairs": 24,
        "procrustes_r2": round(proc_r2, 4),
        "perm_p_procrustes": round((1 + ge) / (1 + N_PERM), 6),
        "per_pc_pearson_r": [round(x, 4) for x in pc_rs],
        "mean_pc_pearson_r": round(float(np.mean(pc_rs)), 4),
        "mean_3d_cosine": round(float(np.mean(cos_vals)), 4),
        "top1_retrieval_acc": round(top1 / 24.0, 4),
        "top3_retrieval_acc": round(top3 / 24.0, 4),
        "top5_retrieval_acc": round(top5 / 24.0, 4),
        "top1_hits": top1,
        "top3_hits": top3,
        "top5_hits": top5,
    }, Z_para


def analyze_prompt_invariance(arr_180_5_d: np.ndarray) -> tuple[dict[str, Any], list[list[list[float]]]]:
    n_q = arr_180_5_d.shape[1]
    scores_per_q: list[np.ndarray] = []
    for qi in range(n_q):
        fit = fit_pca(arr_180_5_d[:, qi, :])
        if fit["degenerate"]:
            return {
                "degenerate": True,
                "n_pairs": 10,
                "pc3_procrustes_r2_mean": 0.0,
                "pc3_procrustes_r2_min": 0.0,
                "pc3_procrustes_r2_max": 0.0,
                "full_d_cka_mean": 0.0,
                "full_d_cka_min": 0.0,
                "full_d_cka_max": 0.0,
            }, []
        scores_per_q.append(fit["scores3"])

    proc_vals: list[float] = []
    cka_vals: list[float] = []
    for i in range(n_q):
        for j in range(i + 1, n_q):
            r2, _ = procrustes_r2(scores_per_q[i], scores_per_q[j])
            proc_vals.append(r2)
            cka_vals.append(linear_cka(arr_180_5_d[:, i, :], arr_180_5_d[:, j, :]))

    per_q_rounded = [[[round(float(x), 5) for x in row] for row in s3] for s3 in scores_per_q]
    return {
        "degenerate": False,
        "n_pairs": len(proc_vals),
        "pc3_procrustes_r2_mean": round(float(np.mean(proc_vals)), 4),
        "pc3_procrustes_r2_min": round(float(np.min(proc_vals)), 4),
        "pc3_procrustes_r2_max": round(float(np.max(proc_vals)), 4),
        "full_d_cka_mean": round(float(np.mean(cka_vals)), 4),
        "full_d_cka_min": round(float(np.min(cka_vals)), 4),
        "full_d_cka_max": round(float(np.max(cka_vals)), 4),
    }, per_q_rounded


def analyze_bos_sink_confound(
    scores3: np.ndarray,
    para_scores3: np.ndarray,
    tok_len_mean_180: np.ndarray,
    para_tok_len_mean_24: np.ndarray,
    bos_ratios_180x5: np.ndarray,
) -> dict[str, Any]:
    """Direct quantitative test of 1/T BOS-sink dilution on PC1."""
    inv_len = 1.0 / np.maximum(1.0, tok_len_mean_180)
    r_inv = pearson_1d(scores3[:, 0], inv_len)
    r_len = pearson_1d(scores3[:, 0], tok_len_mean_180)
    id_to_idx = {p[0]: i for i, p in enumerate(PERSONAS)}
    pair_indices = [id_to_idx[pid] for pid, _ in PARAPHRASES_24]
    Z_orig = scores3[pair_indices]

    shifts_sd: list[float] = []
    for k in range(3):
        sd_k = float(np.std(scores3[:, k]))
        shift = (float(np.mean(para_scores3[:, k])) - float(np.mean(Z_orig[:, k]))) / max(1e-12, sd_k)
        shifts_sd.append(round(shift, 4))

    return {
        "mean_bare_tokens": round(float(np.mean(tok_len_mean_180)), 2),
        "mean_para_tokens": round(float(np.mean(para_tok_len_mean_24)), 2),
        "delta_tokens_para_minus_bare": round(float(np.mean(para_tok_len_mean_24) - np.mean(tok_len_mean_180)), 2),
        "corr_pc1_inv_len": round(r_inv, 4),
        "abs_corr_pc1_inv_len": round(abs(r_inv), 4),
        "r2_pc1_inv_len": round(r_inv * r_inv, 4),
        "corr_pc1_len": round(r_len, 4),
        "para_pc1_shift_sd": shifts_sd[0],
        "para_pc2_shift_sd": shifts_sd[1],
        "para_pc3_shift_sd": shifts_sd[2],
        "abs_para_pc1_shift_sd": round(abs(shifts_sd[0]), 4),
        "bos_token_norm_ratio_mean": round(float(np.mean(bos_ratios_180x5)), 3),
        "bos_token_norm_ratio_p95": round(float(np.percentile(bos_ratios_180x5, 95)), 3),
    }


def _classify_pair_relation(ma: str, mb: str, topo_map: dict[str, str]) -> str:
    ta, tb = topo_map.get(ma, "unknown"), topo_map.get(mb, "unknown")
    if ta == tb == "hybrid_gdn_softmax":
        return "within_hybrid_gdn_scale"
    if ta == tb == "pure_softmax":
        return "within_pure_softmax_scale_or_family"
    return "cross_attention_family_hybrid_vs_softmax"


def main() -> int:
    ap = argparse.ArgumentParser(description="Study 1389 scaling evaluation of @Sauers_ 3-PC persona geometry.")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--ref-1385-json", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--skip-full-shard-hash", action="store_true", help="Hash config+tokenizer only (debug only).")
    ap.add_argument(
        "--model-spec",
        action="append",
        required=True,
        help="Repeatable model spec: key=path:dtype:batch_size",
    )
    args = ap.parse_args()

    para_check = verify_paraphrase_zero_lexical_overlap()
    tags = np.array([[p[4], p[5], p[6]] for p in PERSONAS], dtype=np.float64)
    rng = np.random.default_rng(SEED)

    # Read Study 1385 reference JSON strictly read-only and verify 180-persona order alignment
    ref_raw_bytes = args.ref_1385_json.read_bytes()
    ref_1385_sha256 = hashlib.sha256(ref_raw_bytes).hexdigest()
    ref_1385 = json.loads(ref_raw_bytes.decode("utf-8"))
    ref_ids = [p["id"] for p in ref_1385["design"]["personas"]]
    if ref_ids != [p[0] for p in PERSONAS]:
        raise RuntimeError("Persona ID order mismatch vs Study 1385 reference JSON!")

    model_specs: list[tuple[str, Path, str, int]] = []
    for raw_spec in args.model_spec:
        k, rest = raw_spec.split("=", 1)
        p_str, dt, bs_str = rest.rsplit(":", 2)
        model_specs.append((k, Path(p_str), dt, int(bs_str)))

    gpu_name = torch.cuda.get_device_name(0)
    vram_mib = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))

    extracted: dict[str, dict[str, Any]] = {}
    for mkey, mpath, mdtype, mbs in model_specs:
        extracted[mkey] = extract_model_residuals(
            mkey,
            mpath,
            mdtype,
            min(args.batch_size, mbs),
            full_shard_hash=not args.skip_full_shard_hash,
        )

    models_out: dict[str, Any] = {}
    cross_cache: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {sk: {} for sk in F3_SITES}
    topo_family_map: dict[str, str] = {
        "qwen35_0.8b": "hybrid_gdn_softmax",
        "qwen35_4b": "hybrid_gdn_softmax",
        "llama3_3b_deephermes": "pure_softmax",
        "qwen25_7b_instruct": "pure_softmax",
    }

    for mkey, ed in extracted.items():
        topo_family_map[mkey] = ed["topology"]["attention_family"]
        tok_len_mean_180 = ed["main_tok_lens"].mean(axis=1).astype(np.float64)
        para_tok_len_mean_24 = ed["para_tok_lens"].mean(axis=1).astype(np.float64)

        sites_out: dict[str, Any] = {}
        for site_key in SITE_KEYS_PRIMARY:
            arr = ed["main_by_site"][site_key]
            X_mean = arr.mean(axis=1)
            para_mean = ed["para_by_site"][site_key].mean(axis=1)
            pca = fit_pca(X_mean)
            evr = pca["evr"]
            top10 = [round(float(evr[i]) * 100.0, 3) if i < len(evr) else 0.0 for i in range(10)]
            top3_sum = round(float(sum(evr[:3])) * 100.0, 3) if not pca["degenerate"] else 0.0
            top10_sum = round(float(sum(evr[:10])) * 100.0, 3) if not pca["degenerate"] else 0.0

            tag_align = analyze_tag_alignment(pca["scores3"], tags, rng)
            pa_geom = analyze_plain_assistant(pca["scores3"], X_mean) if not pca["degenerate"] else {"degenerate": True}
            f1_para, Z_para_proj = analyze_paraphrase_control(pca, para_mean, rng)
            f2_prompt, per_q_scores3 = analyze_prompt_invariance(arr)

            lk = site_key.split("_", 1)[0]
            bos_diag = (
                analyze_bos_sink_confound(
                    pca["scores3"],
                    Z_para_proj,
                    tok_len_mean_180,
                    para_tok_len_mean_24,
                    ed["main_bos_ratios"][lk],
                )
                if not pca["degenerate"]
                else {"degenerate": True}
            )

            site_record: dict[str, Any] = {
                "degenerate": pca["degenerate"],
                "pc1_var_pct": top10[0],
                "pc2_var_pct": top10[1],
                "pc3_var_pct": top10[2],
                "top3_cum_var_pct": top3_sum,
                "top10_cum_var_pct": top10_sum,
                "top10_var_pct": top10,
                "singular_values": [round(float(x), 5) for x in pca["singular_values"]],
                "participation_ratio": round(pca["participation_ratio"], 2),
                "n_pcs_50pct": pca["n_pcs_50pct"],
                "n_pcs_80pct": pca["n_pcs_80pct"],
                "tag_alignment": tag_align,
                "plain_assistant_geometry": pa_geom,
                "f1_paraphrase_control": f1_para,
                "f2_prompt_invariance": f2_prompt,
                "bos_sink_diagnostic": bos_diag,
            }

            if not pca["degenerate"]:
                site_record["scores3_180"] = [[round(float(x), 5) for x in row] for row in pca["scores3"]]
                site_record["para_scores3_24"] = [[round(float(x), 5) for x in row] for row in Z_para_proj]
                if site_key in F3_SITES:
                    site_record["per_prompt_scores3_5x180"] = per_q_scores3

            sites_out[site_key] = site_record
            if site_key in cross_cache and not pca["degenerate"]:
                cross_cache[site_key][mkey] = (pca["scores3"], X_mean)

        models_out[mkey] = {
            "arch": ed["arch"],
            "loader_class": ed["loader_class"],
            "missing_keys_count": ed["missing_keys_count"],
            "topology": ed["topology"],
            "num_layers": ed["num_layers"],
            "hidden_size": ed["hidden_size"],
            "layers_extracted": ed["layers_extracted"],
            "dtype": ed["dtype"],
            "config_sha256": ed["config_sha256"],
            "tokenizer_sha256": ed["tokenizer_sha256"],
            "full_shard_sha256_verified": ed["full_shard_sha256_verified"],
            "weight_file_count": ed["weight_file_count"],
            "shard_count": ed["shard_count"],
            "total_weight_bytes": ed["total_weight_bytes"],
            "weight_files_sha256": ed["weight_files_sha256"],
            "weights_unchanged_pre_post": ed["weights_unchanged_pre_post"],
            "peak_gpu_allocated_mib": ed["peak_gpu_allocated_mib"],
            "peak_host_rss_mib": ed["peak_host_rss_mib"],
            "load_s": ed["load_s"],
            "total_s": ed["total_s"],
            "token_len_mean_180": [round(float(x), 4) for x in tok_len_mean_180],
            "para_token_len_mean_24": [round(float(x), 4) for x in para_tok_len_mean_24],
            "sites": sites_out,
        }

    # Build self-contained Study 1385 reference snapshot (for isolated relocated verification!)
    ref_1385_models_embed: dict[str, Any] = {}
    ref_mkeys = list(ref_1385["models"].keys())
    for rk in ref_mkeys:
        rm = ref_1385["models"][rk]
        rsites: dict[str, Any] = {}
        for sk in F3_SITES:
            st = rm["sites"][sk]
            rsites[sk] = {
                "pc1_var_pct": st["pc1_var_pct"],
                "pc2_var_pct": st["pc2_var_pct"],
                "pc3_var_pct": st["pc3_var_pct"],
                "top3_cum_var_pct": st["top3_cum_var_pct"],
                "participation_ratio": st["participation_ratio"],
                "n_pcs_50pct": st["n_pcs_50pct"],
                "n_pcs_80pct": st["n_pcs_80pct"],
                "mean_subspace_r2_cv5": st["tag_alignment"]["mean_subspace_r2_cv5"],
                "f1_procrustes_r2": st["f1_paraphrase_control"]["procrustes_r2"],
                "f1_top1_hits": st["f1_paraphrase_control"]["top1_hits"],
                "f1_top5_hits": st["f1_paraphrase_control"]["top5_hits"],
                "f2_procrustes_r2_mean": st["f2_prompt_invariance"]["pc3_procrustes_r2_mean"],
                "pa_ratio_af": st["plain_assistant_geometry"]["ratio_dist_analytic_over_fiction"],
                "pa_rank_res": st["plain_assistant_geometry"]["rank_researcher_among_179_pc3"],
                "scores3_180": st["scores3_180"],
            }
        ref_1385_models_embed[rk] = {
            "arch": rm["arch"],
            "attention_family": topo_family_map[rk],
            "num_layers": rm["num_layers"],
            "hidden_size": rm["hidden_size"],
            "config_sha256": rm["config_sha256"],
            "sites": rsites,
        }

    # F3a: Pairwise alignment among Study 1389 models (with full-D CKA)
    mkeys = [m[0] for m in model_specs]
    f3_within: dict[str, list[dict[str, Any]]] = {}
    for sk in F3_SITES:
        pairs_out: list[dict[str, Any]] = []
        for i in range(len(mkeys)):
            for j in range(i + 1, len(mkeys)):
                ma, mb = mkeys[i], mkeys[j]
                Za, Xa = cross_cache[sk][ma]
                Zb, Xb = cross_cache[sk][mb]
                pr2, _ = procrustes_r2(Za, Zb)
                cka3 = linear_cka(Za, Zb)
                ckaf = linear_cka(Xa, Xb)
                ge = 0
                for _ in range(N_PERM):
                    r2p, _ = procrustes_r2(Za, Zb[rng.permutation(len(PERSONAS))])
                    if r2p >= pr2 - 1e-12:
                        ge += 1
                pairs_out.append(
                    {
                        "model_a": ma,
                        "model_b": mb,
                        "relation": _classify_pair_relation(ma, mb, topo_family_map),
                        "pc3_procrustes_r2": round(pr2, 4),
                        "pc3_cka": round(cka3, 4),
                        "full_d_cka": round(ckaf, 4),
                        "perm_p_procrustes": round((1 + ge) / (1 + N_PERM), 6),
                    }
                )
        f3_within[sk] = pairs_out

    # F3b: Cross-scale & cross-family alignment of Study 1389 models vs Study 1385 saved 0.8B/3B/4B/7B models
    f3_vs_1385: dict[str, list[dict[str, Any]]] = {}
    for sk in F3_SITES:
        pairs_out = []
        for ma in mkeys:
            Za, _ = cross_cache[sk][ma]
            for rb in ref_mkeys:
                Zb = np.asarray(ref_1385_models_embed[rb]["sites"][sk]["scores3_180"], dtype=np.float64)
                pr2, _ = procrustes_r2(Za, Zb)
                cka3 = linear_cka(Za, Zb)
                ge = 0
                for _ in range(N_PERM):
                    r2p, _ = procrustes_r2(Za, Zb[rng.permutation(len(PERSONAS))])
                    if r2p >= pr2 - 1e-12:
                        ge += 1
                pairs_out.append(
                    {
                        "model_1389": ma,
                        "model_1385": rb,
                        "relation": _classify_pair_relation(ma, rb, topo_family_map),
                        "pc3_procrustes_r2": round(pr2, 4),
                        "pc3_cka": round(cka3, 4),
                        "perm_p_procrustes": round((1 + ge) / (1 + N_PERM), 6),
                    }
                )
        f3_vs_1385[sk] = pairs_out

    result: dict[str, Any] = {
        "schema_version": 1,
        "study_id": "sauers_3pc_scale_27b_35b_1389",
        "audit_status": "PENDING_DISJOINT_AUDIT",
        "certifies_zero_unknowns": False,
        "new_seals_created": 0,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "n_perm": N_PERM,
        "attribution": "@Sauers_ / SauersML (Dec 6 2026): Top 3 residual-stream PCs of system-prompted personas",
        "hardware": {
            "gpu_name": gpu_name,
            "vram_total_mib": vram_mib,
            "torch_version": torch.__version__,
            "offline_zero_downloads": True,
        },
        "design": {
            "n_personas": len(PERSONAS),
            "n_named_anchors": sum(1 for p in PERSONAS if p[3]),
            "n_neutral_prompts": len(NEUTRAL_PROMPTS),
            "n_paraphrase_pairs": len(PARAPHRASES_24),
            "paraphrase_lexical_audit": para_check,
            "neutral_prompts": NEUTRAL_PROMPTS,
            "personas": [
                {
                    "id": p[0],
                    "name": p[1],
                    "system_prompt": p[2],
                    "is_anchor": p[3],
                    "warm_antag": p[4],
                    "fiction_analytic": p[5],
                    "everyday_solemn": p[6],
                }
                for p in PERSONAS
            ],
            "paraphrases_24": [{"id": pid, "system_prompt": psys} for pid, psys in PARAPHRASES_24],
        },
        "models": models_out,
        "reference_1385": {
            "source_json_sha256": ref_1385_sha256,
            "models": ref_1385_models_embed,
        },
        "f3_within_1389": f3_within,
        "f3_vs_1385_models": f3_vs_1385,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    log(f"DONE_1389: Wrote {args.out_json} ({args.out_json.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
