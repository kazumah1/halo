"""Fixed short-answer regression probes outside the SQL task. Tool calls are simulated as argument text."""

import json

_SYSTEM = "Return only the requested answer, without explanation, surrounding quotes or Markdown."
_INSTRUCTIONS = (
    ("slug", "Convert 'North Pier Map' to lowercase and replace spaces with hyphens.", "north-pier-map"),
    ("initials", "Give the uppercase initials of River City Orchestra without dots or spaces.", "RCO"),
    (
        "filter",
        "From lime fig pear peach plum, list only four-letter words in input order separated by /.",
        "lime/pear/plum",
    ),
    (
        "dedup",
        "Remove repeat colors from red blue blue green red. Keep first occurrences, one per line.",
        "red\nblue\ngreen",
    ),
    ("extract", "Copy only the text between the brackets in 'Ref 37 [GL-004] batch 8', omitting brackets.", "GL-004"),
    ("sort", "Put oak, ash, elm in alphabetical order. Join with commas and no spaces.", "ash,elm,oak"),
    (
        "rename",
        "In 'Draft a draft', replace just the lowercase word draft with plan. Keep the casing elsewhere.",
        "Draft a plan",
    ),
    ("date", "Write 7 March 2025 in YYYY-MM-DD format.", "2025-03-07"),
    ("swap", "Reformat 'Grove, Maya' as given name then surname with one space.", "Maya Grove"),
    ("reverse", "Reverse the word order in 'one small step', keeping single spaces.", "step small one"),
    ("mask", "Replace all but the final two characters of ticket AZ-916 with one * per hidden character.", "****16"),
    (
        "codes",
        "For labels K8, T3 and C12, pad each numeric part to three digits. Keep order and join with +.",
        "K008+T003+C012",
    ),
)
_MATH = (
    ("stock", "A shop has 7 packs of 24 pens and sells 39 pens. How many remain? Use digits only.", "129"),
    ("discount", "A 60 dollar lamp is 15% off. Give the sale price in whole dollars, digits only.", "51"),
    ("fraction", "What is 2/3 minus 1/4? Give a reduced fraction in a/b form.", "5/12"),
    ("ratio", "Red and blue tiles are in a 3 to 5 ratio. Of 72 tiles, how many are blue? Use digits only.", "45"),
    ("equation", "Solve 4x + 9 = -15. Give only the signed integer value of x.", "-6"),
    ("median", "Give the median of 16, 8, 11, 4, 23, 6 as a decimal with one fractional digit.", "9.5"),
    (
        "time",
        "A train leaves at 22:47 and travels for 98 minutes. Give arrival time on the same clock as HH:MM (24-hour).",
        "00:25",
    ),
    ("area", "A right triangle has legs 12 and 9 cm. Give its area in square cm, digits only.", "54"),
    (
        "probability",
        "A fair coin is flipped three times. Give the probability of exactly two heads as a reduced fraction a/b.",
        "3/8",
    ),
    ("speed", "A cyclist covers 45 km in 90 minutes. Give average speed in km/h, digits only.", "30"),
    ("capacity", "Each box holds up to 8 mugs. How many boxes at minimum hold 73 mugs? Use digits only.", "10"),
    ("growth", "Attendance rose from 80 to 100. Give the percent increase as digits followed by %.", "25%"),
)
_KNOWLEDGE = (
    ("capital", "What is the capital of Canada? Give the city name only.", "Ottawa"),
    ("planet", "Which planet in our solar system is largest by diameter? Give its English name.", "Jupiter"),
    ("symbol", "Give the case-sensitive chemical symbol for gold.", "Au"),
    ("author", "Who wrote Pride and Prejudice? Give first and last name.", "Jane Austen"),
    ("music", "How many strings does a standard violin have? Use digits only.", "4"),
    ("language", "What is the official language of Brazil? Give its English name.", "Portuguese"),
    ("history", "In what year did the Berlin Wall fall? Use four digits.", "1989"),
    ("art", "Who painted Guernica? Give the surname only.", "Picasso"),
    ("geometry", "Give the common English name for a polygon with eight sides, in lowercase.", "octagon"),
    ("computing", "In HTML, what word does the M stand for? Use lowercase.", "markup"),
    ("chess", "Which chess piece moves in an L shape? Give the singular English name in lowercase.", "knight"),
    ("unit", "Give the case-sensitive SI unit symbol for electric current.", "A"),
)
_TOOLS = (
    ("timer", "timer(seconds: int). Start a timer for two and a half minutes.", '{"seconds":150}'),
    (
        "route",
        "route(origin: str, destination: str). Find a route to Lyon from Paris.",
        '{"origin":"Paris","destination":"Lyon"}',
    ),
    ("crop", "crop(width: int, height: int). Crop to 480 pixels tall and 640 wide.", '{"width":640,"height":480}'),
    (
        "print",
        "print_pages(pages: list[int], copies: int). Print pages 3 through 5 inclusive twice, in order.",
        '{"pages":[3,4,5],"copies":2}',
    ),
    (
        "search",
        "search(query: str, limit: int, archived: bool). Search for 'blue moon'. Exclude archived items and show at most 6.",
        '{"query":"blue moon","limit":6,"archived":false}',
    ),
    (
        "sort",
        "sort_files(field: 'size' or 'date', descending: bool). Show the largest files first.",
        '{"field":"size","descending":true}',
    ),
    (
        "alarm",
        "alarm(time: str in HH:MM, repeat: bool). Set a one-time alarm for 7:05 PM, using 24-hour time.",
        '{"time":"19:05","repeat":false}',
    ),
    (
        "format",
        "export_chart(format: 'png' or 'svg', scale: int). Export a double-size PNG.",
        '{"format":"png","scale":2}',
    ),
    ("seat", "seat(row: str, number: int). Reserve seat C09. Use only the letter for row.", '{"row":"C","number":9}'),
    (
        "subtitle",
        "subtitle(language: 'fr', 'it' or 'es', enabled: bool). Turn on Spanish captions.",
        '{"language":"es","enabled":true}',
    ),
    (
        "queue",
        "queue(tracks: list[str]). Play 'Echo' then 'Lake' then 'Echo' again.",
        '{"tracks":["Echo","Lake","Echo"]}',
    ),
    (
        "convert",
        "convert(amount: int, source: str, target: str). Convert 8 km to m. Use the unit symbols as written.",
        '{"amount":8,"source":"km","target":"m"}',
    ),
)


def cases():
    """Return fresh chat messages and separate local answer keys in fixed order."""
    groups = (
        ("instruction_following", _INSTRUCTIONS),
        ("math", _MATH),
        ("general_knowledge", _KNOWLEDGE),
        ("tool_arguments", _TOOLS),
    )
    result = []
    for category, items in groups:
        for name, prompt, target in items:
            if category == "tool_arguments":
                prompt += " Return only a JSON object with exactly the listed arguments and types."
            result.append(
                {
                    "id": f"{category}-{name}",
                    "category": category,
                    "messages": [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": prompt}],
                    "target": target,
                }
            )
    return result


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate argument")
    return result


def grade(case, text):
    """Match trimmed text exactly. For JSON, ignore key order and formatting but preserve types and list order."""
    if not isinstance(text, str):
        return False
    if case["category"] != "tool_arguments":
        return text.strip() == case["target"]
    try:
        actual = json.loads(text, object_pairs_hook=_unique_object)
        # Python equality alone conflates booleans, integers and floats.
        return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
            json.loads(case["target"]), sort_keys=True
        )
    except (ValueError, RecursionError):
        return False
