"""
Module 1 & 2: Data Processing, Document Building, and Preprocessing
World Cup Information Retrieval System
"""

import pandas as pd
import re
import ast
import json
from pathlib import Path

STOP_WORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during',
    'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
    'this', 'that', 'these', 'those', 'it', 'its', 'as', 'if', 'then',
    'than', 'so', 'yet', 'both', 'each', 'few', 'more', 'most', 'other',
    'some', 'such', 'no', 'not', 'only', 'own', 'same', 'vs', 'v'
}


def clean_special_chars(text: str) -> str:
    """Remove HTML entities and special characters."""
    if not isinstance(text, str):
        return ''
    text = text.replace('&rsquor;', "'")
    text = text.replace('&amp;', '&')
    text = text.replace('&lt;', '<')
    text = text.replace('&gt;', '>')
    text = text.replace('&nbsp;', ' ')
    text = re.sub(r'&[a-zA-Z]+;', '', text)
    text = re.sub(r'&#\d+;', '', text)
    return text


def normalize_name(name: str) -> str:
    """Normalize player/team names: lowercase, remove accents approximation."""
    if not isinstance(name, str):
        return ''
    name = clean_special_chars(name)
    replacements = {
        'á': 'a', 'à': 'a', 'ä': 'a', 'â': 'a', 'ã': 'a',
        'é': 'e', 'è': 'e', 'ë': 'e', 'ê': 'e',
        'í': 'i', 'ì': 'i', 'ï': 'i', 'î': 'i',
        'ó': 'o', 'ò': 'o', 'ö': 'o', 'ô': 'o', 'õ': 'o',
        'ú': 'u', 'ù': 'u', 'ü': 'u', 'û': 'u',
        'ñ': 'n', 'ç': 'c', 'ý': 'y', 'ß': 'ss',
        'ž': 'z', 'š': 's', 'č': 'c', 'ř': 'r', 'ě': 'e',
        'ő': 'o', 'ű': 'u', 'ł': 'l', 'ń': 'n',
        'Á': 'a', 'À': 'a', 'Ä': 'a', 'Â': 'a',
        'É': 'e', 'È': 'e', 'Ë': 'e', 'Ê': 'e',
        'Í': 'i', 'Ì': 'i', 'Ï': 'i',
        'Ó': 'o', 'Ò': 'o', 'Ö': 'o', 'Ô': 'o',
        'Ú': 'u', 'Ù': 'u', 'Ü': 'u',
        'Ñ': 'n', 'Ç': 'c',
        'Ž': 'z', 'Š': 's', 'Č': 'c',
    }
    for src, dst in replacements.items():
        name = name.replace(src, dst)
    return name


def preprocess_text(text: str, remove_stops: bool = True) -> list:
    """
    Full preprocessing pipeline:
    1. Lowercase
    2. Remove special chars
    3. Normalize names
    4. Tokenize
    5. Remove punctuation tokens
    6. Remove stop words
    Returns list of tokens.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    text = clean_special_chars(text)
    text = normalize_name(text)
    text = text.lower()

    text = re.sub(r'\b\d+\+\d+\b', '', text)   
    text = re.sub(r"'", ' ', text)               

    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)

    if remove_stops:
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

    return tokens


def parse_list_field(raw) -> list:
    """Safely parse a stringified list field."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        result = ast.literal_eval(raw)
        if isinstance(result, list):
            return result
    except Exception:
        pass
    return [x.strip() for x in re.split(r'[,·|]', raw) if x.strip()]


def extract_player_name_from_event(event_str: str) -> str:
    """Extract player name from event strings like '36&rsquor;|2:0|Ángel Di María|Assist:|...'"""
    event_str = clean_special_chars(event_str)
    parts = event_str.split('|')
    if len(parts) >= 3:
        return parts[2].strip()
    return event_str.strip()


def extract_scorers(raw_goal_long) -> list:
    """Extract scorer names from goal_long field."""
    events = parse_list_field(raw_goal_long)
    scorers = []
    for ev in events:
        name = extract_player_name_from_event(str(ev))
        if name:
            scorers.append(name)
    return scorers


def extract_card_players(raw_card_long) -> list:
    """Extract player names from yellow/red card fields."""
    events = parse_list_field(raw_card_long)
    players = []
    for ev in events:
        ev = clean_special_chars(str(ev))
        parts = ev.split('|')
        if len(parts) >= 3:
            players.append(parts[2].strip())
        else:
            p = ev.split('·')[0].strip()
            if p:
                players.append(p)
    return players


def extract_substitutes(raw_sub_long) -> list:
    """Extract substitute player names."""
    events = parse_list_field(raw_sub_long)
    players = []
    for ev in events:
        ev = clean_special_chars(str(ev))
        parts = ev.split('|')
        if len(parts) >= 3:
            name_part = parts[2]
            name = re.split(r'\bfor\b', name_part, flags=re.IGNORECASE)[0].strip()
            players.append(name)
    return players


def build_document(row: pd.Series, doc_id: int) -> dict:
    """
    Build a structured document from a match row.
    Returns a dict with both raw text and structured metadata.
    """
    home = str(row.get('home_team', ''))
    away = str(row.get('away_team', ''))
    stage = str(row.get('Round', row.get('stage', '')))
    venue = str(row.get('Venue', row.get('stadium', '')))
    score = str(row.get('Score', ''))
    date = str(row.get('Date', ''))
    year = str(row.get('Year', ''))
    referee = str(row.get('Referee', ''))
    notes = str(row.get('Notes', ''))
    home_manager = str(row.get('home_manager', ''))
    away_manager = str(row.get('away_manager', ''))
    home_captain = str(row.get('home_captain', ''))
    away_captain = str(row.get('away_captain', ''))

    home_scorers = extract_scorers(row.get('home_goal_long', ''))
    away_scorers = extract_scorers(row.get('away_goal_long', ''))
    all_scorers = home_scorers + away_scorers

    home_ycards = extract_card_players(row.get('home_yellow_card_long', ''))
    away_ycards = extract_card_players(row.get('away_yellow_card_long', ''))

    home_rcards = parse_list_field(row.get('home_red_card', ''))
    away_rcards = parse_list_field(row.get('away_red_card', ''))

    home_subs = extract_substitutes(row.get('home_substitute_in_long', ''))
    away_subs = extract_substitutes(row.get('away_substitute_in_long', ''))

    home_pen_goals = str(row.get('home_penalty_goal', ''))
    away_pen_goals = str(row.get('away_penalty_goal', ''))
    home_pen_miss = str(row.get('home_penalty_miss_long', ''))
    away_pen_miss = str(row.get('away_penalty_miss_long', ''))

    pen_shootout_home = parse_list_field(row.get('home_penalty_shootout_goal_long', ''))
    pen_shootout_away = parse_list_field(row.get('away_penalty_shootout_goal_long', ''))

    has_extra_time = any(kw in notes.lower() for kw in ['extra time', 'aet'])
    has_penalties = any(kw in notes.lower() for kw in ['penalty', 'penalties', 'penalty kicks'])
    has_own_goal = (
        isinstance(row.get('home_own_goal'), str) and row.get('home_own_goal', '').strip() not in ['', 'nan'] or
        isinstance(row.get('away_own_goal'), str) and row.get('away_own_goal', '').strip() not in ['', 'nan']
    )

    parts = []
    parts.append(f"{home} vs {away}")
    parts.append(f"stage {stage}")
    parts.append(f"round {stage}")
    parts.append(f"year {year}")
    if venue:
        parts.append(f"venue {venue} stadium")
    if score:
        parts.append(f"score {score}")
    if referee:
        parts.append(f"referee {referee}")
    if home_manager:
        parts.append(f"manager {home_manager}")
    if away_manager:
        parts.append(f"manager {away_manager}")
    if home_captain:
        parts.append(f"captain {home_captain}")
    if away_captain:
        parts.append(f"captain {away_captain}")

    if all_scorers:
        parts.append("goals by " + ' '.join(all_scorers))
        for s in all_scorers:
            parts.append(f"goal {s} scored")

    if home_ycards or away_ycards:
        card_players = home_ycards + away_ycards
        parts.append("yellow cards " + ' '.join(card_players))

    if home_rcards or away_rcards:
        parts.append(f"red card {home} {away}")

    if home_subs or away_subs:
        all_subs = home_subs + away_subs
        parts.append("substitutions " + ' '.join(all_subs))

    if home_pen_goals and home_pen_goals not in ['', 'nan']:
        parts.append(f"penalty goal {home} {home_pen_goals}")
    if away_pen_goals and away_pen_goals not in ['', 'nan']:
        parts.append(f"penalty goal {away} {away_pen_goals}")

    if home_pen_miss and home_pen_miss not in ['', 'nan']:
        parts.append(f"penalty miss {home}")
    if away_pen_miss and away_pen_miss not in ['', 'nan']:
        parts.append(f"penalty miss {away}")

    if pen_shootout_home or pen_shootout_away:
        parts.append("penalty shootout")
        parts.append(f"penalty kicks {home} {away}")

    if has_extra_time:
        parts.append("extra time aet goal")
    if has_penalties:
        parts.append("penalties penalty shootout")
    if has_own_goal:
        parts.append("own goal")
    if notes:
        parts.append(notes)

    try:
        hs = int(row.get('home_score', 0) or 0)
        as_ = int(row.get('away_score', 0) or 0)
        if hs > as_:
            parts.append(f"{home} won victory win")
        elif as_ > hs:
            parts.append(f"{away} won victory win")
        else:
            parts.append("draw")
        if hs == 0 and as_ == 0:
            parts.append("0-0 goalless")
    except Exception:
        pass

    raw_text = ' '.join(parts)

    return {
        'doc_id': doc_id,
        'home_team': home,
        'away_team': away,
        'stage': stage,
        'venue': venue,
        'score': score,
        'date': date,
        'year': year,
        'referee': referee,
        'home_scorers': home_scorers,
        'away_scorers': away_scorers,
        'yellow_cards': home_ycards + away_ycards,
        'substitutes': home_subs + away_subs,
        'has_extra_time': has_extra_time,
        'has_penalties': has_penalties,
        'has_own_goal': has_own_goal,
        'notes': notes,
        'raw_text': raw_text,
    }


def load_and_build_documents(csv_path: str) -> list:
    """Load CSV and build all documents."""
    df = pd.read_csv(csv_path)
    print(f"[DocumentBuilder] Loaded {len(df)} rows from CSV.")
    documents = []
    for idx, row in df.iterrows():
        doc = build_document(row, doc_id=idx)
        documents.append(doc)
    print(f"[DocumentBuilder] Built {len(documents)} documents.")
    return documents


if __name__ == '__main__':
    docs = load_and_build_documents('/mnt/user-data/uploads/matches_1930_2022.csv')
    print("\nSample document text:")
    print(docs[0]['raw_text'][:500])
    print("\nSample tokens:")
    print(preprocess_text(docs[0]['raw_text'])[:30])
